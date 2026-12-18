"""EasyOCR engine.

EasyOCR is a neural OCR engine (CRAFT for detection, a recogniser for
transcription). Compared with Tesseract it is:

* **Slower** -- a deep model doing detection plus recognition per word.
* **More robust to noise and unusual fonts** -- it was trained on natural
  images, so degradation hurts it less than a classical engine.
* **Neural, so it wants photographs** -- hard-binarising the page before
  feeding it to EasyOCR usually makes results *worse*.

The model is downloaded on first use (~100MB for the detector and recogniser
combined) and cached in ``~/.EasyOCR/model/``. After that it loads from disk.

EasyOCR's API returns ``[[box, text, confidence], ...]`` where ``box`` is a
list of four ``[x, y]`` corner points, not an axis-aligned rectangle. We
convert to our :class:`BoundingBox` by taking the min/max of the corners.
"""

from __future__ import annotations

import threading
from typing import Any

from PIL import Image

from meddoc.ocr.base import BoundingBox, OcrEngine, OcrWord

# The reader is expensive to build (loads neural nets), so we cache one
# instance per (language, gpu) pair rather than per call.
_READER_CACHE: dict[tuple[str, bool], Any] = {}
_READER_LOCK = threading.Lock()


class EasyOcrEngine(OcrEngine):
    """EasyOCR behind the common OCR interface."""

    name = "easyocr"

    def __init__(
        self,
        lang: str = "en",
        gpu: bool = False,
        detail: int = 1,
        min_word_confidence: float = 0.0,
    ) -> None:
        """
        Args:
            lang: EasyOCR language code (``en``, ``ar``, ``en`` for English).
            gpu: Use CUDA if available. We default to False: this project
                targets CPU-only machines and the accuracy difference is nil.
            detail: 1 = return boxes + confidence, 0 = text only.
            min_word_confidence: drop words below this confidence.
        """
        super().__init__(lang=lang)
        self.gpu = gpu
        self.detail = detail
        self.min_word_confidence = min_word_confidence
        self._reader: Any = None

    def available(self) -> bool:
        """True if the easyocr package is importable."""
        try:
            import easyocr  # noqa: F401
        except ImportError:
            return False
        return True

    @property
    def reader(self) -> Any:
        """The (cached) EasyOCR reader. Building it downloads the models."""
        if self._reader is None:
            import easyocr

            key = (self.lang, self.gpu)
            with _READER_LOCK:
                if key not in _READER_CACHE:
                    _READER_CACHE[key] = easyocr.Reader(
                        [self.lang], gpu=self.gpu, verbose=False
                    )
                self._reader = _READER_CACHE[key]
        return self._reader

    def _recognize(self, image: Image.Image) -> tuple[str, list[OcrWord]]:
        import numpy as np

        array = np.array(image.convert("RGB"))
        result = self.reader.readtext(array, detail=self.detail)

        if self.detail == 0:
            # readtext with detail=0 returns a list of plain strings.
            return "\n".join(str(line) for line in result), []

        words: list[OcrWord] = []
        lines: list[str] = []
        for entry in result:
            box_points, text, confidence = entry[0], entry[1], entry[2]
            cleaned = str(text).strip()
            if not cleaned:
                continue
            try:
                conf = float(confidence)
            except (TypeError, ValueError):
                conf = 0.0
            if conf < self.min_word_confidence:
                continue

            # EasyOCR's detection granularity is a *text region* -- usually
            # a whole line, not a word. We split each region into words so
            # the artifact matches every other engine's contract, and we
            # interpolate each word's box across the region's width.
            region_box = _box_from_corners(box_points)
            region_words = cleaned.split()
            for word_text, word_box in _split_region_words(
                region_words, region_box
            ):
                words.append(OcrWord(text=word_text, box=word_box, confidence=conf))
            lines.append(cleaned)

        # Keep the engine's own line grouping: joining every word with a
        # newline would turn a page into one word per line and wreck CER.
        return "\n".join(lines), words


def _box_from_corners(points: list[list[float]]) -> BoundingBox:
    """Convert EasyOCR's 4-point polygon to an axis-aligned box."""
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    left = int(round(min(xs)))
    top = int(round(min(ys)))
    right = int(round(max(xs)))
    bottom = int(round(max(ys)))
    return BoundingBox(left=left, top=top, width=max(0, right - left), height=max(0, bottom - top))


def _split_region_words(
    word_texts: list[str], region: BoundingBox
) -> list[tuple[str, BoundingBox]]:
    """Split a detected region into per-word boxes.

    EasyOCR reports one box per text region (usually a line). We need
    per-word boxes to satisfy the common OCR contract, and to let the UI
    highlight a single field later.

    We do not know where each word starts, so we *interpolate*: divide the
    region's width by the number of characters and hand each word a slice
    proportional to its length. That is approximate, but it is monotone,
    keeps words left-to-right, and is accurate enough to point at a field.
    """
    if not word_texts:
        return []

    total_chars = sum(len(w) for w in word_texts) or 1
    cursor = region.left
    out: list[tuple[str, BoundingBox]] = []
    for word_text in word_texts:
        share = int(round(region.width * (len(word_text) / total_chars)))
        width = max(1, share)
        out.append(
            (
                word_text,
                BoundingBox(
                    left=cursor,
                    top=region.top,
                    width=min(width, max(1, region.left + region.width - cursor)),
                    height=region.height,
                ),
            )
        )
        cursor += width
    return out
