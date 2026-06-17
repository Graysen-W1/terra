"""Document extraction for Terra ingestion (WS4).

Turns raw document bytes (PDF, plain text, Markdown, HTML, DOCX) into plain
text plus light metadata, so the ingestion pipeline can capture an indexable
Markdown note alongside the preserved original binary.

Design notes
------------
* This module is the *foundation* of the ingestion extraction layer: it owns
  the shared result type (:class:`ExtractedContent`), the error hierarchy, the
  MIME-type detection helper, and the extractor registry. ``images.py`` and
  ``pipeline.py`` build on these primitives — keeping a single source of truth
  for extraction concepts (DRY).
* Extractors are *pluggable*. Each is a small callable registered against one
  or more MIME types. Heavy/optional parsers (``pypdf``) are imported lazily so
  the core stays lean (Terra bundles only an embedder, not parsing stacks) and
  a missing optional dependency raises a precise, actionable error rather than
  failing obscurely at import time.
* No silent failures: unsupported inputs raise :class:`UnsupportedSourceError`, and
  missing optional dependencies raise :class:`ExtractorUnavailableError` with an
  install hint.
"""

from __future__ import annotations

import importlib
import mimetypes
from html.parser import HTMLParser
from types import ModuleType
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field

__all__ = [
    "ExtractedContent",
    "ExtractorError",
    "ExtractorUnavailableError",
    "UnsupportedSourceError",
    "Extractor",
    "detect_mime_type",
    "load_optional_module",
    "register_extractor",
    "get_document_extractor",
    "extract_document",
    "supported_document_mime_types",
]


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
class ExtractorError(Exception):
    """Base class for all extraction errors."""


class ExtractorUnavailableError(ExtractorError):
    """An extractor exists but its optional dependency is not installed.

    Raised instead of a bare ``ImportError`` so callers (and the API layer) can
    surface a precise, actionable message including how to enable the feature.
    """


class UnsupportedSourceError(ExtractorError):
    """No extractor is registered for the given MIME type / file kind."""


def load_optional_module(
    module_name: str, *, feature: str, package: str, install: str | None = None
) -> ModuleType:
    """Lazily import an optional extraction backend, with an actionable error.

    Importing via :func:`importlib.import_module` (rather than a top-level
    ``import``) keeps optional parsers out of the import path so the core stays
    lean, and centralises the "missing dependency" message (DRY) into a single
    :class:`ExtractorUnavailableError` with an install hint.
    """
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:  # pragma: no cover - exercised only without the dep
        hint = install or f"pip install {package}"
        raise ExtractorUnavailableError(
            f"{feature} requires '{package}'. Install it with `{hint}` "
            "(or the 'terra[ingest]' extra)."
        ) from exc


# --------------------------------------------------------------------------- #
# Result model
# --------------------------------------------------------------------------- #
class ExtractedContent(BaseModel):
    """The output of extracting text from a single source binary.

    This is an *intermediate* ingestion type, not a stored Note. The pipeline
    maps it into a Note draft and hands that to the WS1 write API; WS1 owns the
    canonical Note frontmatter (id, timestamps, content_hash).
    """

    text: str = Field(description="Extracted plain-text / Markdown body.")
    mime_type: str = Field(description="Detected MIME type of the source.")
    source_name: str = Field(description="Original file name of the source.")
    extractor: str = Field(description="Name of the extractor that produced this.")
    title: str | None = Field(
        default=None, description="Document title if one could be derived."
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Extractor-specific metadata (page_count, lang, dimensions, ...).",
    )

    @property
    def is_empty(self) -> bool:
        """True when no meaningful text was extracted (e.g. an image with no OCR)."""
        return not self.text.strip()


@runtime_checkable
class Extractor(Protocol):
    """Callable that turns source bytes into :class:`ExtractedContent`.

    Implementations must be pure with respect to storage: they never touch the
    markdown / relational / vector tiers — that is exclusively WS1's job.
    """

    def __call__(
        self, data: bytes, *, filename: str, mime_type: str
    ) -> ExtractedContent: ...


# --------------------------------------------------------------------------- #
# MIME-type detection
# --------------------------------------------------------------------------- #
# A small, explicit extension map covers the formats we care about. We keep it
# alongside (not instead of) the stdlib ``mimetypes`` table so behaviour is
# deterministic across machines whose system MIME databases differ.
_EXTENSION_MIME: dict[str, str] = {
    ".txt": "text/plain",
    ".text": "text/plain",
    ".log": "text/plain",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".mdown": "text/markdown",
    ".html": "text/html",
    ".htm": "text/html",
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".webp": "image/webp",
}

# Magic-byte signatures for the binary formats, used as a fallback when the
# filename has no (or a misleading) extension.
_MAGIC_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"%PDF-", "application/pdf"),
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
    (b"BM", "image/bmp"),
    (b"RIFF", "image/webp"),  # WEBP is RIFF-based; refined below.
    # DOCX (and any OOXML) is a ZIP container.
    (b"PK\x03\x04", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
)


def detect_mime_type(filename: str, data: bytes | None = None) -> str:
    """Best-effort MIME-type detection from the file name, then magic bytes.

    The filename extension is authoritative when recognised (an ``.md`` file is
    Markdown even if its bytes look like plain text). When the extension is
    unknown we fall back to magic-byte sniffing, then to the stdlib guess, and
    finally to ``application/octet-stream``.
    """
    lowered = filename.lower()
    for ext, mime in _EXTENSION_MIME.items():
        if lowered.endswith(ext):
            return mime

    if data:
        for signature, mime in _MAGIC_SIGNATURES:
            if data.startswith(signature):
                # Disambiguate RIFF: only "WEBP" RIFF chunks are images.
                if signature == b"RIFF" and data[8:12] != b"WEBP":
                    continue
                return mime

    guessed, _ = mimetypes.guess_type(filename)
    return guessed or "application/octet-stream"


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
_REGISTRY: dict[str, Extractor] = {}


def register_extractor(mime_types: str | list[str], extractor: Extractor) -> None:
    """Register *extractor* for one or more MIME types (idempotent overwrite)."""
    if isinstance(mime_types, str):
        mime_types = [mime_types]
    for mime in mime_types:
        _REGISTRY[mime] = extractor


def get_document_extractor(mime_type: str) -> Extractor:
    """Return the document extractor for *mime_type* or raise UnsupportedSourceError."""
    try:
        return _REGISTRY[mime_type]
    except KeyError:
        raise UnsupportedSourceError(
            f"No document extractor registered for MIME type {mime_type!r}. "
            f"Supported: {sorted(_REGISTRY)}"
        ) from None


def supported_document_mime_types() -> list[str]:
    """Sorted list of MIME types this module can extract."""
    return sorted(_REGISTRY)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _decode_text(data: bytes) -> str:
    """Decode bytes as UTF-8, falling back to latin-1 (never raises)."""
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        # latin-1 maps every byte to a code point, so it cannot fail. We prefer
        # readable text over a hard error for stray non-UTF-8 documents.
        return data.decode("latin-1")


# --------------------------------------------------------------------------- #
# Built-in extractors
# --------------------------------------------------------------------------- #
def extract_plain_text(
    data: bytes, *, filename: str, mime_type: str
) -> ExtractedContent:
    """Extract plain text / Markdown — the body is the decoded content verbatim."""
    text = _decode_text(data)
    title = None
    # For Markdown, derive a title from the first ATX H1 if present.
    if mime_type == "text/markdown":
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("# "):
                title = stripped[2:].strip()
                break
    return ExtractedContent(
        text=text,
        mime_type=mime_type,
        source_name=filename,
        extractor="plain_text",
        title=title,
    )


class _HTMLTextExtractor(HTMLParser):
    """Collect visible text and the ``<title>`` from an HTML document.

    Uses only the standard library so HTML ingestion needs no extra dependency.
    Script/style content is skipped so it does not pollute the indexable text.
    """

    _SKIP_TAGS = {"script", "style", "head", "noscript"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._chunks: list[str] = []
        self._skip_depth = 0
        self._in_title = False
        self.title: str | None = None

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag in self._SKIP_TAGS:
            self._skip_depth += 1
        if tag == "title":
            self._in_title = True

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP_TAGS and self._skip_depth:
            self._skip_depth -= 1
        if tag == "title":
            self._in_title = False
        # Treat block-level boundaries as line breaks for readability.
        if tag in {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6"}:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title and not self.title:
            text = data.strip()
            if text:
                self.title = text
        if self._skip_depth == 0:
            self._chunks.append(data)

    def get_text(self) -> str:
        raw = "".join(self._chunks)
        # Collapse runs of blank lines and trailing whitespace per line.
        lines = [line.strip() for line in raw.splitlines()]
        out: list[str] = []
        blank = False
        for line in lines:
            if line:
                out.append(line)
                blank = False
            elif not blank:
                out.append("")
                blank = True
        return "\n".join(out).strip()


def extract_html(data: bytes, *, filename: str, mime_type: str) -> ExtractedContent:
    """Strip HTML to readable text using the stdlib parser (no dependency)."""
    parser = _HTMLTextExtractor()
    parser.feed(_decode_text(data))
    parser.close()
    return ExtractedContent(
        text=parser.get_text(),
        mime_type=mime_type,
        source_name=filename,
        extractor="html",
        title=parser.title,
    )


def extract_docx(data: bytes, *, filename: str, mime_type: str) -> ExtractedContent:
    """Extract text from a Word ``.docx`` via python-docx (optional dependency)."""
    import io

    docx = load_optional_module(
        "docx", feature="DOCX ingestion", package="python-docx"
    )
    document = docx.Document(io.BytesIO(data))
    paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
    # Capture table cell text too, row by row, so tabular content is indexable.
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                paragraphs.append(" | ".join(cells))

    core = document.core_properties
    title = core.title or (paragraphs[0] if paragraphs else None)
    return ExtractedContent(
        text="\n\n".join(paragraphs),
        mime_type=mime_type,
        source_name=filename,
        extractor="docx",
        title=title,
        metadata={"paragraph_count": len(paragraphs)},
    )


def extract_pdf(data: bytes, *, filename: str, mime_type: str) -> ExtractedContent:
    """Extract text from a PDF via PyMuPDF (optional, lazily imported).

    PyMuPDF (``pymupdf`` / legacy import name ``fitz``) is the chosen PDF
    backend. This extracts the *text layer* only — scanned / image-only PDFs
    yield little or no text and are flagged via ``metadata['needs_ocr']`` so the
    pipeline can route them to OCR (see ``images.py``).
    """
    # PyMuPDF imports as ``pymupdf`` (modern) or ``fitz`` (legacy); try both.
    try:
        fitz = load_optional_module(
            "pymupdf", feature="PDF ingestion", package="PyMuPDF"
        )
    except ExtractorUnavailableError:
        fitz = load_optional_module(
            "fitz", feature="PDF ingestion", package="PyMuPDF"
        )

    pages: list[str] = []
    title: str | None = None
    with fitz.open(stream=data, filetype="pdf") as doc:
        page_count = doc.page_count
        for page in doc:
            pages.append((page.get_text() or "").strip())
        meta_title = (doc.metadata or {}).get("title") or None
        if meta_title:
            title = meta_title

    text = "\n\n".join(p for p in pages if p)
    metadata: dict[str, Any] = {
        "page_count": page_count,
        # A PDF with pages but no extractable text layer is almost certainly a
        # scan; surface that so the pipeline can decide whether to OCR it.
        "needs_ocr": page_count > 0 and not text.strip(),
    }
    return ExtractedContent(
        text=text,
        mime_type=mime_type,
        source_name=filename,
        extractor="pdf",
        title=title,
        metadata=metadata,
    )


def extract_document(
    data: bytes, filename: str, mime_type: str | None = None
) -> ExtractedContent:
    """Detect the MIME type (if needed) and dispatch to the right extractor.

    Raises :class:`UnsupportedSourceError` for unknown types and
    :class:`ExtractorUnavailableError` when an optional parser is not installed.
    """
    resolved = mime_type or detect_mime_type(filename, data)
    extractor = get_document_extractor(resolved)
    return extractor(data, filename=filename, mime_type=resolved)


# Register built-ins. Image MIME types are handled by ``images.py``, which
# registers itself on import; routing between the two lives in ``pipeline.py``.
register_extractor(["text/plain"], extract_plain_text)
register_extractor(["text/markdown"], extract_plain_text)
register_extractor(["text/html"], extract_html)
register_extractor(
    ["application/vnd.openxmlformats-officedocument.wordprocessingml.document"],
    extract_docx,
)
register_extractor(["application/pdf"], extract_pdf)
