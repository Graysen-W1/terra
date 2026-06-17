"""Ingestion pipeline for Terra (WS4).

Orchestrates: **parse/OCR a source binary -> preserve the original -> create a
Markdown note** that captures the extracted text and links back to the preserved
binary -> **enqueue (re-)indexing via the WS1 write API**.

Consistency boundary
--------------------
This module NEVER writes the markdown / relational / vector stores directly.
Every store mutation goes through an injected :class:`IngestWriter` — the narrow
contract WS1 (the write path) / WS6 (the SDK) implement. WS1 owns the hard parts
(single-writer locking, the atomic temp-file + rename markdown write, the
consistency-ledger transaction, and enqueuing re-index). The pipeline only:

1. extracts text (``documents.py`` / ``images.py``),
2. hands the original bytes to ``writer.store_binary`` so the binary is
   preserved verbatim (stored alongside the chat's notes, never replaced), and
3. hands a :class:`NoteDraft` to ``writer.write_note``.

Types are the Phase-0 core models (:class:`terra.core.models.Note`,
:class:`~terra.core.models.SourceRef`, :class:`~terra.core.models.NoteType`) so
ingestion produces exactly the note shape the rest of Terra consumes. Decoupling
via the :class:`IngestWriter` Protocol means WS4 is built and tested against a
fake writer and wired to the real write API with a one-line adapter — no rework.
"""

from __future__ import annotations

import hashlib
import os
import posixpath
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from terra.core.models import CONTENT_HASH_PREFIX, Note, NoteType, SourceKind, SourceRef

from .documents import (
    ExtractedContent,
    ExtractorUnavailableError,
    detect_mime_type,
    extract_document,
)
from .images import extract_image, is_image_mime_type, ocr_available

__all__ = [
    "BinaryRef",
    "NoteDraft",
    "IngestResult",
    "IngestWriter",
    "IngestError",
    "EmptyExtractionError",
    "IngestPipeline",
    "binary_content_hash",
    "safe_filename",
]


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
class IngestError(Exception):
    """Base class for ingestion-pipeline errors."""


class EmptyExtractionError(IngestError):
    """Extraction produced no text and the caller did not allow empty notes.

    Raised explicitly (rather than silently writing an empty note) so a failed
    OCR / scanned-PDF is surfaced. Pass ``allow_empty_text=True`` to instead
    preserve the binary and write a stub note for later reprocessing.
    """


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def safe_filename(name: str) -> str:
    """Reduce a caller-supplied name to a safe basename (defence-in-depth).

    A hostile filename (``../../etc/passwd``, ``a/b.txt``, an absolute path, or a
    NUL byte) must not be able to escape the chat's asset directory or smuggle
    path components into the note's link / ``source_refs``. We strip directory
    components and control characters here, at the ingestion seam, in addition to
    the authoritative sanitisation the writer (WS9 ``store_binary``) performs.
    Pure-dot names that resolve to a directory fall back to a fixed name.
    """
    # Normalise Windows separators, then take the POSIX basename to drop any
    # directory components (handles ``..`` traversal and absolute paths).
    candidate = posixpath.basename(name.replace("\\", "/"))
    candidate = candidate.replace("\x00", "").strip()
    if candidate in ("", ".", ".."):
        return "ingested-file"
    return candidate


def binary_content_hash(data: bytes) -> str:
    """SHA-256 of raw bytes in Terra's self-describing ``sha256:<hex>`` form.

    Mirrors :func:`terra.core.models.compute_content_hash` (which hashes a UTF-8
    *string* body) but for arbitrary binary content, so a preserved original's
    hash uses the same convention recorded in the consistency ledger.
    """
    return f"{CONTENT_HASH_PREFIX}{hashlib.sha256(data).hexdigest()}"


# --------------------------------------------------------------------------- #
# Data contracts for the WS1 seam
# --------------------------------------------------------------------------- #
class BinaryRef(BaseModel):
    """Reference to a preserved original binary, returned by the writer.

    ``link`` is the value the note body / ``source_refs`` use to point at the
    binary — a path relative to the note, suitable for an inline Markdown link.
    There is no core model for preserved assets, so this type lives here.
    """

    path: str = Field(description="Stored path of the preserved binary.")
    link: str = Field(description="Note-relative link target for the binary.")
    sha256: str = Field(description="'sha256:<hex>' of the original bytes (provenance).")
    size_bytes: int = Field(description="Byte size of the original binary.")
    content_type: str = Field(description="Detected MIME type of the binary.")


class NoteDraft(BaseModel):
    """The note ingestion asks the writer to create.

    A *request* object distinct from the persisted :class:`~terra.core.models.Note`:
    it carries the semantic fields ingestion knows about and lets the writer (WS1)
    generate the canonical frontmatter (``id``, ``created``, ``updated``,
    ``content_hash``). Field names mirror the SDK/write-path ``write_note`` params
    so an adapter is trivial.
    """

    note_type: NoteType = Field(
        default=NoteType.document, description="Note type for ingested content."
    )
    body: str = Field(description="Markdown body of the note.")
    title: str | None = Field(default=None, description="Human-readable title.")
    tags: list[str] = Field(default_factory=list)
    links: list[str] = Field(
        default_factory=list, description="Outbound [[note-id]] links."
    )
    source_refs: list[SourceRef] = Field(
        default_factory=list, description="Provenance pointers (binary path + hash)."
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Extra extractor metadata for the note."
    )


class IngestResult(BaseModel):
    """Outcome of ingesting one source."""

    note: Note
    binary: BinaryRef
    extractor: str = Field(description="Name of the extractor that ran.")
    text_chars: int = Field(description="Number of characters of extracted text.")
    ocr_performed: bool = Field(
        default=False, description="Whether OCR was run on the source."
    )


# --------------------------------------------------------------------------- #
# The WS1 seam
# --------------------------------------------------------------------------- #
@runtime_checkable
class IngestWriter(Protocol):
    """The subset of the WS1 write API the ingestion pipeline depends on.

    WS1 (the write path) and WS6 (the SDK) implement this; the pipeline holds
    only this narrow contract, so it is decoupled from the concrete store.
    """

    def store_binary(
        self,
        *,
        case: str,
        project: str,
        chat: str,
        filename: str,
        data: bytes,
        content_type: str,
    ) -> BinaryRef:
        """Persist *data* verbatim alongside the chat's notes; never overwrite.

        Returns a :class:`BinaryRef` whose ``link`` the note body will reference.
        """
        ...

    def write_note(
        self,
        *,
        case: str,
        project: str,
        chat: str,
        draft: NoteDraft,
    ) -> Note:
        """Atomically write the note, update the ledger, and enqueue re-index.

        Returns the persisted :class:`~terra.core.models.Note` (with canonical
        id, timestamps, and content_hash).
        """
        ...


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def _render_note_body(
    extracted: ExtractedContent, binary: BinaryRef, *, empty: bool
) -> str:
    """Build the Markdown body: a heading, a provenance line, then the text.

    The binary is referenced by a relative link so the note remains a legible,
    self-describing record that points at the preserved original.
    """
    heading = extracted.title or extracted.source_name
    lines = [
        f"# {heading}",
        "",
        (
            f"> Ingested from `{extracted.source_name}` "
            f"({binary.content_type}). Original preserved at "
            f"[{extracted.source_name}]({binary.link})."
        ),
        "",
    ]
    if empty:
        lines.append(
            "_No text could be extracted from this source. The original binary "
            "is preserved above and can be reprocessed once OCR/parsing is "
            "available._"
        )
    else:
        lines.append(extracted.text.strip())
    return "\n".join(lines).rstrip() + "\n"


class IngestPipeline:
    """Ingest documents/images into Terra via the WS1 write API.

    Example
    -------
    >>> pipeline = IngestPipeline(writer)               # writer implements IngestWriter
    >>> result = pipeline.ingest(
    ...     "/path/to/contract.pdf",
    ...     case="acme", project="merger", chat="due-diligence",
    ...     tags=["contract"],
    ... )
    >>> result.note.type
    <NoteType.document: 'document'>
    """

    def __init__(
        self,
        writer: IngestWriter,
        *,
        default_note_type: NoteType = NoteType.document,
        ocr_lang: str | None = None,
        allow_empty_text: bool = False,
    ) -> None:
        self.writer = writer
        self.default_note_type = default_note_type
        self.ocr_lang = ocr_lang
        self.allow_empty_text = allow_empty_text

    def ingest(
        self,
        source: str | os.PathLike[str] | bytes,
        *,
        case: str,
        project: str,
        chat: str,
        filename: str | None = None,
        note_type: NoteType | None = None,
        tags: list[str] | None = None,
        links: list[str] | None = None,
    ) -> IngestResult:
        """Ingest a single source (path or raw bytes) into a chat.

        Parameters
        ----------
        source:
            A filesystem path, or raw ``bytes`` (then ``filename`` is required).
        case / project / chat:
            The Terra hierarchy location for the resulting note + binary.
        filename:
            Original name; required when ``source`` is bytes, otherwise derived.
        note_type / tags / links:
            Optional note attributes passed through to the draft.

        Raises
        ------
        EmptyExtractionError:
            When no text is extracted and ``allow_empty_text`` is False.
        ExtractorUnavailableError:
            When the required parser/OCR backend is not installed (unless
            ``allow_empty_text`` lets the binary be preserved with a stub note).
        """
        data, raw_name = self._read_source(source, filename)
        # Sanitise the name before it reaches the writer, the note body link, or
        # source_refs — never trust a caller-supplied filename (path traversal).
        resolved_name = safe_filename(raw_name)
        content_type = detect_mime_type(resolved_name, data)

        # 1) Preserve the original binary verbatim through the WS1 write API.
        binary = self.writer.store_binary(
            case=case,
            project=project,
            chat=chat,
            filename=resolved_name,
            data=data,
            content_type=content_type,
        )
        # Defensive provenance check: the writer must preserve bytes unchanged.
        expected_hash = binary_content_hash(data)
        if binary.sha256 != expected_hash:
            raise IngestError(
                "Binary preservation integrity check failed: writer returned "
                f"sha256={binary.sha256!r}, expected {expected_hash!r}."
            )

        # 2) Extract text (OCR for images, parsers for documents).
        extracted, ocr_performed = self._extract(data, resolved_name, content_type)

        empty = extracted.is_empty
        if empty and not self.allow_empty_text:
            raise EmptyExtractionError(
                f"No text extracted from {resolved_name!r} "
                f"(extractor={extracted.extractor}). Pass allow_empty_text=True "
                "to preserve the binary with a stub note."
            )

        # 3) Build the note draft and write it (WS1 owns the actual mutation +
        #    ledger update + re-index enqueue). source_refs pins the preserved
        #    original's path + hash so retrieval is always traceable to it.
        draft = NoteDraft(
            note_type=note_type or self.default_note_type,
            title=extracted.title or resolved_name,
            body=_render_note_body(extracted, binary, empty=empty),
            tags=list(tags or []),
            links=list(links or []),
            source_refs=[
                SourceRef(
                    path=binary.link,
                    kind=SourceKind.file,
                    content_hash=binary.sha256,
                )
            ],
            metadata={**extracted.metadata, "extractor": extracted.extractor},
        )
        note = self.writer.write_note(
            case=case, project=project, chat=chat, draft=draft
        )

        return IngestResult(
            note=note,
            binary=binary,
            extractor=extracted.extractor,
            text_chars=len(extracted.text),
            ocr_performed=ocr_performed,
        )

    # ----------------------------------------------------------------- #
    # Internals
    # ----------------------------------------------------------------- #
    @staticmethod
    def _read_source(
        source: str | os.PathLike[str] | bytes, filename: str | None
    ) -> tuple[bytes, str]:
        if isinstance(source, bytes):
            if not filename:
                raise IngestError("filename is required when ingesting raw bytes.")
            return source, filename
        path = Path(source)
        if not path.is_file():
            raise IngestError(f"Source file not found: {path}")
        return path.read_bytes(), filename or path.name

    def _extract(
        self, data: bytes, filename: str, content_type: str
    ) -> tuple[ExtractedContent, bool]:
        """Route to the right extractor; return (content, ocr_performed)."""
        try:
            if is_image_mime_type(content_type):
                run_ocr = ocr_available()
                content = extract_image(
                    data,
                    filename=filename,
                    mime_type=content_type,
                    lang=self.ocr_lang,
                    ocr=run_ocr,
                )
                return content, run_ocr
            return extract_document(data, filename, content_type), False
        except ExtractorUnavailableError:
            # Optional backend missing. Either degrade to a binary-only stub
            # (caller opted in) or re-raise so the failure is explicit.
            if not self.allow_empty_text:
                raise
            return (
                ExtractedContent(
                    text="",
                    mime_type=content_type,
                    source_name=filename,
                    extractor="unavailable",
                    metadata={"extraction_skipped": True},
                ),
                False,
            )
