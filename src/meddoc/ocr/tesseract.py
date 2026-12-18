"""Tesseract OCR engine (via pytesseract).

Tesseract is the classic open-source OCR engine: a C++ binary driven from
Python. It is fast, CPU-only, and very good at clean printed text, which is
exactly what lab reports and claim forms are.

Getting the data we need
-------------------------
``image_to_string`` gives only text. We need boxes and confidence too, so we
call ``image_to_data`` instead, which returns one row per word with:

    level, page_num, block_num, par_num, line_num, word_num,
    left, top, width, height, conf, text

``conf`` is -1 for non-word rows (block/paragraph/line separators), and 0-100
for actual words. We filter to level 5 (word) rows and convert confidence
from 0-100 to 0-1.

Page segmentation modes
-----------------------
Tesseract's PSM decides how it thinks about the page layout:

    PSM 6  "a single uniform block of text"  <- best for lab reports
    PSM 3  "fully automatic page segmentation" <- good default, sees columns
    PSM 11 "sparse text"                     <- good for forms with whitespace

Lab reports are a single block of text, so PSM 6 is the default here.
"""

from __future__ import annotations

import shutil
from typing import Any

import numpy as np
from PIL import Image

from meddoc.ocr.base import BoundingBox, OcrEngine, OcrWord

# Tesseract page segmentation modes worth knowing.
PSM_SINGLE_BLOCK = 6
PSM_FULLY_AUTOMATIC = 3
PSM_SPARSE_TEXT = 11
PSM_OSD = 0


class TesseractEngine(OcrEngine):
    """Tesseract through pytesseract."""

    name = "tesseract"

    def __init__(
        self,
        lang: str = "eng",
        psm: int = PSM_SINGLE_BLOCK,
        oem: int = 3,
        dpi: int = 150,
        min_word_confidence: float = 0.0,
    ) -> None:
        """
        Args:
            lang: Tesseract language pack (``eng``, ``ara``, ``eng+ara``).
            psm: Page segmentation mode.
            oem: OCR engine mode (3 = default, LSTM only).
            dpi: DPI hint passed to Tesseract for better layout analysis.
            min_word_confidence: drop words below this confidence. 0 keeps all.
        """
        super().__init__(lang=lang)
        self.psm = psm
        self.oem = oem
        self.dpi = dpi
        self.min_word_confidence = min_word_confidence
        self._tesseract_available = shutil.which("tesseract") is not None

    def available(self) -> bool:
        """True if the Tesseract binary is installed and on PATH."""
        return self._tesseract_available

    @property
    def config(self) -> str:
        """The Tesseract command-line config string."""
        return f"--oem {self.oem} --psm {self.psm} --dpi {self.dpi}"

    def _recognize(self, image: Image.Image) -> tuple[str, list[OcrWord]]:
        import pytesseract
        from pytesseract import Output

        data: list[dict[str, Any]] = pytesseract.image_to_data(
            image, lang=self.lang, config=self.config, output_type=Output.DICT
        )

        words: list[OcrWord] = []
        for index, raw_text in enumerate(data["text"]):
            text = (raw_text or "").strip()
            if not text:
                continue

            # level 5 = word. Lower levels are block/paragraph/line headers.
            if data["level"][index] != 5:
                continue

            conf_raw = data["conf"][index]
            try:
                confidence = float(conf_raw) / 100.0
            except (TypeError, ValueError):
                confidence = 0.0
            if confidence < 0.0:
                continue
            if confidence < self.min_word_confidence:
                continue

            box = BoundingBox(
                left=int(data["left"][index]),
                top=int(data["top"][index]),
                width=int(data["width"][index]),
                height=int(data["height"][index]),
            )
            words.append(OcrWord(text=text, box=box, confidence=confidence))

        text = pytesseract.image_to_string(image, lang=self.lang, config=self.config)
        return text, words


def _numpy_to_pil(array: np.ndarray) -> Image.Image:
    """Convert a grayscale numpy array to a PIL image."""
    return Image.fromarray(array).convert("RGB")
