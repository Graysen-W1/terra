"""Tests for Terra ingestion (WS4).

Covers the storage-agnostic extraction layer (documents + images) and the
:class:`IngestPipeline` end-to-end against a fake :class:`IngestWriter` so the
pipeline is fully exercised before the real WS1 write API lands.

Optional backends (PyMuPDF for PDF, Tesseract for OCR) are skipped when absent
rather than failing — the graceful-degradation paths are tested directly.
"""

from __future__ import annotations

import io

import pytest

from terra.core.models import Note, NoteType
from terra.ingest import (
    BinaryRef,
    EmptyExtractionError,
    ExtractedContent,
    IngestError,
    IngestPipeline,
    IngestWriter,
    NoteDraft,
    binary_content_hash,
    detect_mime_type,
    extract_document,
    extract_image,
    ocr_available,
    safe_filename,
)
from terra.ingest.documents import UnsupportedSourceError, extract_html, extract_plain_text


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #
class FakeWriter:
    """In-memory/tmp-dir implementation of the WS1 :class:`IngestWriter` seam."""

    def __init__(self, root):
        self.root = root
        self.binaries: list[BinaryRef] = []
        self.notes: list[tuple[NoteDraft, Note]] = []

    def store_binary(self, *, case, project, chat, filename, data, content_type):
        dest = self.root / case / project / chat / "assets" / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)  # preserve verbatim, never replace
        ref = BinaryRef(
            path=str(dest),
            link=f"assets/{filename}",
            sha256=binary_content_hash(data),
            size_bytes=len(data),
            content_type=content_type,
        )
        self.binaries.append(ref)
        return ref

    def write_note(self, *, case, project, chat, draft):
        # Mimic the WS1 write path: build the canonical Note (id/timestamps/hash)
        # and persist its markdown body.
        note = Note.create(
            body=draft.body,
            type=draft.note_type,
            tags=draft.tags,
            links=draft.links,
            source_refs=draft.source_refs,
            title=draft.title,
        )
        path = self.root / case / project / chat / "memory" / f"{note.id}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(draft.body, encoding="utf-8")
        self.notes.append((draft, note))
        return note


class TamperingWriter(FakeWriter):
    """Returns a wrong sha256 to exercise the integrity guard."""

    def store_binary(self, **kwargs):
        ref = super().store_binary(**kwargs)
        return ref.model_copy(update={"sha256": "0" * 64})


def test_fake_writer_satisfies_protocol(tmp_path):
    # runtime_checkable Protocol: FakeWriter is a valid IngestWriter.
    assert isinstance(FakeWriter(tmp_path), IngestWriter)


# --------------------------------------------------------------------------- #
# MIME detection
# --------------------------------------------------------------------------- #
def test_detect_mime_by_extension():
    assert detect_mime_type("notes.md") == "text/markdown"
    assert detect_mime_type("a.txt") == "text/plain"
    assert detect_mime_type("page.HTML") == "text/html"  # case-insensitive
    assert detect_mime_type("doc.pdf") == "application/pdf"
    assert detect_mime_type("pic.PNG") == "image/png"


def test_detect_mime_by_magic_bytes_when_no_extension():
    assert detect_mime_type("blob", b"%PDF-1.7 ...") == "application/pdf"
    assert detect_mime_type("blob", b"\x89PNG\r\n\x1a\n") == "image/png"
    assert detect_mime_type("blob", b"\xff\xd8\xff\xe0") == "image/jpeg"


def test_detect_mime_webp_disambiguation():
    # RIFF header but not a WEBP payload -> not classified as image.
    assert detect_mime_type("blob", b"RIFF....AVI ") != "image/webp"
    assert detect_mime_type("blob", b"RIFF\x00\x00\x00\x00WEBP") == "image/webp"


def test_detect_mime_unknown_falls_back_to_octet_stream():
    assert detect_mime_type("mystery.xyzzy", b"\x00\x01") == "application/octet-stream"


# --------------------------------------------------------------------------- #
# Plain text / markdown
# --------------------------------------------------------------------------- #
def test_extract_plain_text():
    content = extract_plain_text(
        b"hello\nworld", filename="a.txt", mime_type="text/plain"
    )
    assert content.text == "hello\nworld"
    assert content.extractor == "plain_text"
    assert content.title is None


def test_extract_markdown_title_from_h1():
    content = extract_plain_text(
        b"# My Title\n\nbody text", filename="a.md", mime_type="text/markdown"
    )
    assert content.title == "My Title"


def test_decode_falls_back_to_latin1():
    # 0xff is invalid UTF-8 but valid latin-1; must not raise.
    content = extract_plain_text(b"caf\xe9", filename="a.txt", mime_type="text/plain")
    assert "caf" in content.text


# --------------------------------------------------------------------------- #
# HTML
# --------------------------------------------------------------------------- #
def test_extract_html_strips_tags_and_gets_title():
    html = (
        b"<html><head><title>Doc Title</title>"
        b"<style>.x{color:red}</style></head>"
        b"<body><h1>Heading</h1><p>First para.</p>"
        b"<script>evil()</script><p>Second para.</p></body></html>"
    )
    content = extract_html(html, filename="p.html", mime_type="text/html")
    assert content.title == "Doc Title"
    assert "First para." in content.text
    assert "Second para." in content.text
    assert "evil()" not in content.text  # script content skipped
    assert "color:red" not in content.text  # style content skipped


# --------------------------------------------------------------------------- #
# DOCX (python-docx is available in the project deps)
# --------------------------------------------------------------------------- #
def _make_docx(paragraphs):
    docx = pytest.importorskip("docx")
    document = docx.Document()
    for para in paragraphs:
        document.add_paragraph(para)
    buf = io.BytesIO()
    document.save(buf)
    return buf.getvalue()


def test_extract_docx():
    data = _make_docx(["First paragraph.", "Second paragraph."])
    content = extract_document(data, "report.docx")
    assert content.extractor == "docx"
    assert "First paragraph." in content.text
    assert "Second paragraph." in content.text


# --------------------------------------------------------------------------- #
# PDF (PyMuPDF optional)
# --------------------------------------------------------------------------- #
def test_extract_pdf_with_pymupdf():
    fitz = None
    try:
        import pymupdf as fitz  # type: ignore
    except ImportError:
        try:
            import fitz  # type: ignore
        except ImportError:
            pytest.skip("PyMuPDF not installed")

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Terra ingestion PDF test.")
    data = doc.tobytes()
    doc.close()

    content = extract_document(data, "sample.pdf")
    assert content.extractor == "pdf"
    assert "Terra ingestion" in content.text
    assert content.metadata["page_count"] == 1
    assert content.metadata["needs_ocr"] is False


# --------------------------------------------------------------------------- #
# Images
# --------------------------------------------------------------------------- #
def _make_png(size=(12, 8), color=(255, 255, 255)):
    pil_image = pytest.importorskip("PIL.Image", reason="Pillow required")
    img = pil_image.new("RGB", size, color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_extract_image_metadata_without_ocr():
    data = _make_png(size=(20, 10))
    content = extract_image(
        data, filename="pic.png", mime_type="image/png", ocr=False
    )
    assert content.extractor == "image_ocr"
    assert content.metadata["width"] == 20
    assert content.metadata["height"] == 10
    assert content.metadata["format"] == "PNG"
    assert content.metadata["ocr_engine"] is None
    assert content.is_empty  # no OCR -> no text


@pytest.mark.skipif(not ocr_available(), reason="Tesseract OCR not available")
def test_extract_image_with_ocr_runs_engine():
    data = _make_png()
    content = extract_image(data, filename="pic.png", mime_type="image/png", ocr=True)
    assert content.metadata["ocr_engine"] == "tesseract"
    # A blank image yields empty/whitespace text; the engine still ran.
    assert isinstance(content.text, str)


# --------------------------------------------------------------------------- #
# Unsupported source
# --------------------------------------------------------------------------- #
def test_unsupported_source_raises():
    with pytest.raises(UnsupportedSourceError):
        extract_document(b"\x00\x01", "mystery.xyzzy")


# --------------------------------------------------------------------------- #
# Pipeline end-to-end
# --------------------------------------------------------------------------- #
def test_pipeline_ingests_text_file(tmp_path):
    writer = FakeWriter(tmp_path)
    pipeline = IngestPipeline(writer)
    src = tmp_path / "memo.md"
    src.write_text("# Memo\n\nImportant content here.", encoding="utf-8")

    result = pipeline.ingest(
        src, case="acme", project="merger", chat="dd", tags=["memo"]
    )

    # Binary preserved verbatim.
    assert len(writer.binaries) == 1
    preserved = tmp_path / "acme" / "merger" / "dd" / "assets" / "memo.md"
    assert preserved.read_text(encoding="utf-8") == src.read_text(encoding="utf-8")

    # Note created with provenance + a link to the binary + the extracted text.
    draft, note = writer.notes[0]
    assert draft.note_type == NoteType.document
    assert draft.tags == ["memo"]
    assert "Important content here." in draft.body
    assert "assets/memo.md" in draft.body  # link to preserved binary
    assert len(draft.source_refs) == 1
    ref = draft.source_refs[0]
    assert ref.path == "assets/memo.md"
    assert ref.content_hash == binary_content_hash(src.read_bytes())

    assert result.text_chars > 0
    assert result.note.type == NoteType.document
    assert result.note is note
    # content_hash covers the body only and uses the 'sha256:' convention.
    assert result.note.content_hash.startswith("sha256:")


def test_safe_filename_strips_path_traversal():
    assert safe_filename("../../etc/passwd") == "passwd"
    assert safe_filename("a/b/c.txt") == "c.txt"
    assert safe_filename("/abs/path/x.png") == "x.png"
    assert safe_filename("C:\\Windows\\evil.docx") == "evil.docx"
    assert safe_filename("..") == "ingested-file"
    assert safe_filename("   ") == "ingested-file"
    assert safe_filename("ok\x00.txt") == "ok.txt"


def test_pipeline_sanitizes_hostile_filename(tmp_path):
    writer = FakeWriter(tmp_path)
    pipeline = IngestPipeline(writer)
    # A hostile filename must not smuggle path components into the binary link,
    # the note body, or the provenance source_ref.
    result = pipeline.ingest(
        b"# hi\n\nbody",
        case="c",
        project="p",
        chat="ch",
        filename="../../secret/notes.md",
    )
    draft, _ = writer.notes[0]
    assert result.binary.link == "assets/notes.md"
    assert draft.source_refs[0].path == "assets/notes.md"
    assert "../" not in draft.body


def test_pipeline_ingest_bytes_requires_filename(tmp_path):
    pipeline = IngestPipeline(FakeWriter(tmp_path))
    with pytest.raises(IngestError):
        pipeline.ingest(b"data", case="c", project="p", chat="ch")


def test_pipeline_missing_file_raises(tmp_path):
    pipeline = IngestPipeline(FakeWriter(tmp_path))
    with pytest.raises(IngestError):
        pipeline.ingest(tmp_path / "nope.txt", case="c", project="p", chat="ch")


def test_pipeline_empty_extraction_raises_by_default(tmp_path):
    writer = FakeWriter(tmp_path)
    pipeline = IngestPipeline(writer)
    # An image with OCR disabled yields no text.
    data = _make_png()
    with pytest.raises(EmptyExtractionError):
        pipeline.ingest(
            data, case="c", project="p", chat="ch", filename="blank.png"
        )
    # But the binary was still preserved before extraction failed.
    assert len(writer.binaries) == 1
    assert len(writer.notes) == 0


def test_pipeline_allow_empty_text_writes_stub(tmp_path):
    writer = FakeWriter(tmp_path)
    pipeline = IngestPipeline(writer, allow_empty_text=True)
    data = _make_png()
    result = pipeline.ingest(
        data, case="c", project="p", chat="ch", filename="blank.png"
    )
    draft, _ = writer.notes[0]
    assert "No text could be extracted" in draft.body
    assert "assets/blank.png" in draft.body  # binary still linked
    assert result.text_chars == 0


def test_pipeline_integrity_guard_on_tampered_binary(tmp_path):
    pipeline = IngestPipeline(TamperingWriter(tmp_path))
    src = tmp_path / "a.txt"
    src.write_text("content", encoding="utf-8")
    with pytest.raises(IngestError, match="integrity check failed"):
        pipeline.ingest(src, case="c", project="p", chat="ch")


def test_extracted_content_is_empty_flag():
    assert ExtractedContent(
        text="   \n ", mime_type="text/plain", source_name="a", extractor="x"
    ).is_empty
    assert not ExtractedContent(
        text="hi", mime_type="text/plain", source_name="a", extractor="x"
    ).is_empty
