"""The OCR layer.

Two engines sit behind one interface (:class:`~meddoc.ocr.base.OcrEngine`),
so the rest of the pipeline never needs to know which one ran:

* :class:`~meddoc.ocr.tesseract.TesseractEngine` -- classical, fast, CPU-only.
* :class:`~meddoc.ocr.easyocr_engine.EasyOcrEngine` -- neural, slower, more
  robust to noisy or unusual input.

:class:`~meddoc.ocr.pdf.HybridOcrEngine` picks the cheap exact path for
born-digital PDFs and falls back to a real OCR engine for scans.
"""

from meddoc.ocr.base import BoundingBox, OcrEngine, OcrResult, OcrWord
from meddoc.ocr.pdf import HybridOcrEngine, PdfTextResult, extract_pdf_text
from meddoc.ocr.preprocess import (
    CONFIG_BINARIZE,
    CONFIG_FULL,
    CONFIG_GRAY,
    CONFIG_RAW,
    PreprocessConfig,
    preprocess,
)
from meddoc.ocr.tesseract import TesseractEngine

__all__ = [
    "CONFIG_BINARIZE",
    "CONFIG_FULL",
    "CONFIG_GRAY",
    "CONFIG_RAW",
    "BoundingBox",
    "HybridOcrEngine",
    "OcrEngine",
    "OcrResult",
    "OcrWord",
    "PdfTextResult",
    "PreprocessConfig",
    "TesseractEngine",
    "extract_pdf_text",
    "preprocess",
]
