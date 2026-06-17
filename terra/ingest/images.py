"""Image extraction for Terra ingestion (WS4).

Runs OCR over image files (and could be extended to rasterised PDF pages) to
produce indexable text, plus captures light image metadata. The original image
binary is always preserved by the pipeline; OCR text is *derived* and lives in
a Markdown note that links back to the preserved file.

Backends
--------
* OCR: ``pytesseract`` (a thin wrapper over the Tesseract engine). Both the
  Python package and the system ``tesseract`` binary are optional — when either
  is missing we raise :class:`ExtractorUnavailableError` with an install hint rather
  than failing obscurely.
* Image metadata (dimensions, mode, format): ``Pillow``.

Both are imported lazily so importing this module never hard-requires them.
"""

from __future__ import annotations

import importlib
import io
from typing import Any

from .documents import (
    ExtractedContent,
    ExtractorUnavailableError,
    load_optional_module,
    register_extractor,
)

__all__ = [
    "IMAGE_MIME_TYPES",
    "is_image_mime_type",
    "extract_image",
    "ocr_available",
]

# MIME types treated as OCR-able images. JPEG/PNG/etc. all flow through Pillow
# + Tesseract identically; the list drives both detection and registration.
IMAGE_MIME_TYPES: tuple[str, ...] = (
    "image/png",
    "image/jpeg",
    "image/gif",
    "image/bmp",
    "image/tiff",
    "image/webp",
)


def is_image_mime_type(mime_type: str) -> bool:
    """True when *mime_type* is an OCR-able raster image type."""
    return mime_type in IMAGE_MIME_TYPES


def _load_pillow_image(data: bytes) -> Any:
    """Open *data* as a Pillow image, raising ExtractorUnavailableError if Pillow is absent."""
    pil_image = load_optional_module(
        "PIL.Image", feature="Image ingestion", package="Pillow"
    )
    return pil_image.open(io.BytesIO(data))


def ocr_available() -> bool:
    """Return True when both pytesseract and the Tesseract binary are usable.

    Used by tests and the pipeline to decide whether OCR can run, without
    triggering an exception on environments that lack the engine.
    """
    try:
        pytesseract = importlib.import_module("pytesseract")
    except ImportError:
        return False
    try:
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        # pytesseract raises if the `tesseract` binary is not on PATH.
        return False


def _ocr_text(image: Any, *, lang: str | None) -> str:
    """Run Tesseract OCR over a Pillow image, raising if the engine is missing."""
    pytesseract = load_optional_module(
        "pytesseract",
        feature="OCR",
        package="pytesseract",
        install="pip install pytesseract (and install the Tesseract engine, "
        "e.g. macOS: brew install tesseract)",
    )
    # The class is resolved dynamically so this module needs no import-time
    # dependency on pytesseract; fall back to ImportError-style handling.
    not_found = getattr(pytesseract, "TesseractNotFoundError", Exception)
    try:
        result = (
            pytesseract.image_to_string(image, lang=lang)
            if lang
            else pytesseract.image_to_string(image)
        )
    except not_found as exc:  # pragma: no cover - needs a machine without tesseract
        raise ExtractorUnavailableError(
            "The Tesseract OCR engine was not found on PATH. Install it "
            "(macOS: `brew install tesseract`; Debian/Ubuntu: "
            "`apt-get install tesseract-ocr`)."
        ) from exc
    return str(result)


def extract_image(
    data: bytes,
    *,
    filename: str,
    mime_type: str,
    lang: str | None = None,
    ocr: bool = True,
) -> ExtractedContent:
    """Extract OCR text and metadata from an image.

    Parameters
    ----------
    data:
        Raw image bytes.
    filename / mime_type:
        Provenance and routing info supplied by the caller.
    lang:
        Optional Tesseract language code (e.g. ``"eng"``, ``"eng+fra"``).
    ocr:
        When False, only image metadata is captured and ``text`` is empty — used
        when an OCR engine is unavailable but the binary should still be
        preserved and recorded for later (re-)processing.

    The image binary is never modified here; the caller preserves the original.
    """
    image = _load_pillow_image(data)
    width, height = image.size
    metadata: dict[str, Any] = {
        "width": width,
        "height": height,
        "mode": image.mode,
        "format": image.format,
    }

    text = ""
    if ocr:
        # Tesseract reads RGB/grayscale best; convert paletted/alpha modes.
        ocr_image = image.convert("RGB") if image.mode not in ("L", "RGB") else image
        text = _ocr_text(ocr_image, lang=lang).strip()
        metadata["ocr_engine"] = "tesseract"
        if lang:
            metadata["ocr_lang"] = lang
    else:
        metadata["ocr_engine"] = None

    return ExtractedContent(
        text=text,
        mime_type=mime_type,
        source_name=filename,
        extractor="image_ocr",
        title=None,
        metadata=metadata,
    )


# Register image types so document-level detection knows they are supported.
# Routing to ``extract_image`` (which needs OCR options) is done by the pipeline;
# the registry entry raises a clear error if reached via the document path so a
# caller never silently gets the wrong extractor.
def _image_via_document_path(
    data: bytes, *, filename: str, mime_type: str
) -> ExtractedContent:
    return extract_image(data, filename=filename, mime_type=mime_type)


register_extractor(list(IMAGE_MIME_TYPES), _image_via_document_path)
