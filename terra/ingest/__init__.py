"""Terra ingestion (WS4): documents & images -> Markdown notes.

Public surface
--------------
Extraction (pure, storage-agnostic):
    :func:`extract_document`, :func:`extract_image`, :class:`ExtractedContent`,
    plus the extractor registry helpers.

Orchestration (writes via the WS1 write API only):
    :class:`IngestPipeline`, the :class:`IngestWriter` protocol it depends on,
    and the data contracts (:class:`NoteDraft`, :class:`BinaryRef`,
    :class:`NoteRef`, :class:`SourceRef`, :class:`IngestResult`).

The ingestion layer never mutates the markdown / relational / vector stores
directly — it hands drafts and binaries to an :class:`IngestWriter` (WS1).
"""

from __future__ import annotations

from .documents import (
    ExtractedContent,
    Extractor,
    ExtractorError,
    ExtractorUnavailableError,
    UnsupportedSourceError,
    detect_mime_type,
    extract_document,
    get_document_extractor,
    register_extractor,
    supported_document_mime_types,
)
from .images import (
    IMAGE_MIME_TYPES,
    extract_image,
    is_image_mime_type,
    ocr_available,
)
from .pipeline import (
    BinaryRef,
    EmptyExtractionError,
    IngestError,
    IngestPipeline,
    IngestResult,
    IngestWriter,
    NoteDraft,
    binary_content_hash,
    safe_filename,
)

__all__ = [
    # extraction
    "ExtractedContent",
    "Extractor",
    "ExtractorError",
    "ExtractorUnavailableError",
    "UnsupportedSourceError",
    "detect_mime_type",
    "extract_document",
    "get_document_extractor",
    "register_extractor",
    "supported_document_mime_types",
    # images
    "IMAGE_MIME_TYPES",
    "extract_image",
    "is_image_mime_type",
    "ocr_available",
    # pipeline
    "BinaryRef",
    "EmptyExtractionError",
    "IngestError",
    "IngestPipeline",
    "IngestResult",
    "IngestWriter",
    "NoteDraft",
    "binary_content_hash",
    "safe_filename",
]
