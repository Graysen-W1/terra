# Ingestion (WS4) — documents & images → Markdown notes

Terra's **ingestion layer** turns an external file (a PDF, Word document, image,
HTML page, or plain-text/Markdown file) into a Terra memory: it **extracts the
text**, **preserves the original binary** untouched, and **creates a Markdown
note** that captures the extracted text and links back to the preserved
original. The note is then indexed like any other memory, so the document
becomes searchable — while the original bytes remain on disk, auditable, exactly
as supplied.

This page explains how it works, how to use it, and how it plugs into the rest of
Terra. It assumes no prior knowledge of the codebase.

---

## Why ingestion exists

An agent's memory in Terra is a tree of small, cross-linked Markdown notes
(`cases/<case>/projects/<project>/chats/<chat>/`). But the real world arrives as
PDFs, scans, and Word files. Ingestion is the bridge: it makes those artifacts
**indexable** (their text enters the hybrid-retrieval path) **without losing the
source** (the original is preserved and referenced for provenance/audit — the
heart of Terra's "auditability is the moat" principle).

Two rules shape the whole design:

1. **Markdown is the source of truth.** Extracted text lives in a Markdown note;
   the vector index is derived from it. The note always links to the preserved
   original so any retrieval is traceable back to the exact bytes it came from.
2. **Ingestion never writes the stores directly.** Every mutation (the note, the
   ledger row, the re-index job) goes through the **WS1 write API**. Ingestion
   only *extracts* and *hands off*.

---

## The three modules

| Module | Responsibility |
|--------|----------------|
| `terra/ingest/documents.py` | Text extraction for documents (plain text, Markdown, HTML, PDF, DOCX) + shared extraction primitives (the `ExtractedContent` result, the error hierarchy, MIME detection, the extractor registry). |
| `terra/ingest/images.py` | OCR for images (PNG/JPEG/GIF/BMP/TIFF/WEBP) via Tesseract, plus image metadata via Pillow. |
| `terra/ingest/pipeline.py` | Orchestration: extract → preserve binary → build a note draft → write via the WS1 `IngestWriter`. |

Everything is re-exported from `terra.ingest` for convenience.

---

## Quick start

```python
from terra.ingest import IngestPipeline

# `writer` implements the IngestWriter protocol (provided by WS1 / the SDK).
pipeline = IngestPipeline(writer)

result = pipeline.ingest(
    "/path/to/contract.pdf",
    case="acme",
    project="merger",
    chat="due-diligence",
    tags=["contract"],
)

print(result.note.id)        # the created note's id (UUIDv7)
print(result.note.type)      # NoteType.document
print(result.text_chars)     # how much text was extracted
print(result.binary.link)    # note-relative link to the preserved original
```

You can also ingest raw bytes (e.g. an HTTP upload) by passing `bytes` plus a
`filename`:

```python
result = pipeline.ingest(
    upload_bytes,
    filename="scan.png",
    case="acme", project="merger", chat="due-diligence",
)
```

---

## How a single ingest works (step by step)

`IngestPipeline.ingest()` runs these steps in order:

1. **Read the source.** Accepts a filesystem path or raw `bytes` (then
   `filename` is required). A missing file raises `IngestError`.
2. **Detect the MIME type.** By file extension first (authoritative — an `.md`
   file is Markdown), then by magic bytes (so a PDF with no extension is still
   recognised), then the stdlib guess, finally `application/octet-stream`.
3. **Preserve the original binary.** The bytes are handed to
   `writer.store_binary(...)`, which stores them *alongside* the chat's notes and
   **never overwrites** an existing file. It returns a `BinaryRef` (path, a
   note-relative `link`, the `sha256` of the bytes, size, content type).
4. **Integrity check.** The pipeline recomputes the SHA-256 of the bytes it sent
   and asserts the writer reported the same hash — a defensive guard that the
   original was preserved verbatim. A mismatch raises `IngestError`.
5. **Extract the text.**
   - Images → `extract_image` (OCR with Tesseract, if available).
   - Everything else → `extract_document` (dispatched by MIME type to the right
     parser).
6. **Guard empty results.** If nothing was extracted (e.g. a scanned image with
   no OCR engine installed) and `allow_empty_text` is `False` (the default), an
   `EmptyExtractionError` is raised — **no silent empty notes**. The binary has
   already been preserved at this point.
7. **Build the note draft.** A `NoteDraft` is assembled with:
   - `note_type = NoteType.document` (overridable),
   - a Markdown `body`: a heading, a provenance line linking to the preserved
     original, then the extracted text,
   - `source_refs`: a `SourceRef(path=<binary link>, kind=file,
     content_hash=<sha256 of original>)` — this is the audit pointer back to the
     exact source bytes,
   - the extractor's metadata (page count, image dimensions, OCR engine, …).
8. **Write the note.** `writer.write_note(...)` performs the actual durable
   write (atomic Markdown file write + consistency-ledger transaction + enqueue
   re-index) and returns the canonical `Note`.
9. **Return an `IngestResult`** (`note`, `binary`, `extractor`, `text_chars`,
   `ocr_performed`).

### What a generated note looks like

```markdown
# Acme Merger Term Sheet

> Ingested from `term-sheet.pdf` (application/pdf). Original preserved at
> [term-sheet.pdf](assets/term-sheet.pdf).

<the extracted text of the document…>
```

The frontmatter (id, timestamps, `content_hash`, `tags`, `links`, `source_refs`)
is generated by the WS1 write path from the `NoteDraft`; ingestion supplies the
body and the semantic fields.

---

## The WS1 seam: `IngestWriter`

Ingestion depends on a **narrow protocol**, not a concrete store, so it is fully
decoupled from whether Terra is running the embedded (desktop) or
Postgres+Qdrant (server) backends:

```python
class IngestWriter(Protocol):
    def store_binary(self, *, case, project, chat, filename, data, content_type) -> BinaryRef: ...
    def write_note(self, *, case, project, chat, draft: NoteDraft) -> Note: ...
```

WS1 (the write path) and WS6 (the SDK) implement this. The protocol is
`runtime_checkable`, so a fake implementation is trivial to build for testing
(see `tests/test_ingest.py::FakeWriter`). Wiring ingestion to the real write API
is a one-line adapter — there is no rework in the pipeline.

> **Why `store_binary` goes through the writer too.** Preserved binaries live in
> the same tenant-scoped chat location as the notes, and "never overwrite" is a
> correctness property. Routing them through the writer keeps placement, scoping,
> and the no-direct-store-writes rule consistent in one place.

---

## Supported formats & backends

| Kind | Formats | Backend | Required? |
|------|---------|---------|-----------|
| Plain text / Markdown | `.txt`, `.md`, … | stdlib | always available |
| HTML | `.html`, `.htm` | stdlib `html.parser` | always available |
| Word | `.docx` | `python-docx` | optional (`terra[ingest]`) |
| PDF (text layer) | `.pdf` | `PyMuPDF` (`pymupdf`/`fitz`) | optional (`terra[ingest]`) |
| Images (OCR) | `.png` `.jpg` `.gif` `.bmp` `.tiff` `.webp` | `pytesseract` + Tesseract engine, `Pillow` | optional (`terra[ingest]`) |

Install the optional backends with the **ingest extra**:

```bash
pip install "terra[ingest]"
# Plus the Tesseract engine for OCR (not a Python package):
#   macOS:         brew install tesseract
#   Debian/Ubuntu: apt-get install tesseract-ocr
```

### Graceful degradation

Optional backends are imported lazily through a single helper
(`load_optional_module`). If a backend is missing, you get a precise,
actionable error (`ExtractorUnavailableError`) with an install hint — never an
obscure `ImportError` deep in a call stack, and never a silent failure.

For images and scanned PDFs, the pipeline checks `ocr_available()` (both the
`pytesseract` package **and** the Tesseract binary must be present). If OCR is
unavailable you can still preserve the original and record it for later by
passing `allow_empty_text=True` — a stub note is written that links to the
binary and is reprocessable once OCR is installed.

> **Scanned PDFs.** `extract_pdf` extracts the embedded text layer only. A PDF
> with pages but no extractable text is flagged via `metadata["needs_ocr"] =
> True`, so a future enhancement can rasterise its pages and route them through
> the image OCR path. (Page-rasterisation OCR is not part of v0.)

---

## Configuration (`IngestPipeline` options)

| Option | Default | Meaning |
|--------|---------|---------|
| `default_note_type` | `NoteType.document` | Note type for ingested content. |
| `ocr_lang` | `None` | Tesseract language code, e.g. `"eng"`, `"eng+fra"`. |
| `allow_empty_text` | `False` | When `True`, preserve the binary and write a stub note instead of raising on empty extraction / missing backend. |

Per-call overrides on `ingest()`: `filename`, `note_type`, `tags`, `links`.

---

## Errors

All ingestion errors are explicit (no silent failures):

| Error | When |
|-------|------|
| `IngestError` | Base class; also raised for a missing source file, bytes without a filename, or a failed binary-integrity check. |
| `EmptyExtractionError` | No text extracted and `allow_empty_text` is `False`. |
| `ExtractorUnavailableError` | A required optional backend (PyMuPDF / python-docx / pytesseract / Pillow / Tesseract engine) is not installed. |
| `UnsupportedSourceError` | No extractor is registered for the detected MIME type. |

`ExtractorUnavailableError` and `UnsupportedSourceError` derive from
`ExtractorError`; `EmptyExtractionError` derives from `IngestError`.

---

## Extending: adding a new document type

The extractor registry is open. To support a new format, write an extractor with
the `Extractor` signature and register it:

```python
from terra.ingest.documents import ExtractedContent, register_extractor

def extract_rtf(data: bytes, *, filename: str, mime_type: str) -> ExtractedContent:
    text = ...  # parse however you like
    return ExtractedContent(
        text=text, mime_type=mime_type, source_name=filename, extractor="rtf",
    )

register_extractor("application/rtf", extract_rtf)
```

Add the MIME type to `detect_mime_type`'s extension/magic tables if it needs
detection from the filename or bytes. Keep heavy parsers behind
`load_optional_module` so the core stays lean.

---

## Testing

`tests/test_ingest.py` covers MIME detection (extension, magic bytes, WEBP
disambiguation), every extractor (text/Markdown/HTML/DOCX/PDF/image), and the
pipeline end-to-end against a `FakeWriter` (binary preserved, note created with a
provenance `source_ref`, empty-extraction guard, the binary-integrity guard, and
the `allow_empty_text` stub path). Tests for optional backends skip cleanly when
the backend isn't installed, so the suite is green on a minimal environment and
fully exercised on one with the `ingest` extra (plus Tesseract) installed.

```bash
pip install "terra[ingest,dev]"
pytest tests/test_ingest.py
```
