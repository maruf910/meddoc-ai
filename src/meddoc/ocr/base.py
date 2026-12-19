"""The common OCR interface.

Every OCR engine in this project returns the *same* artifact shape. That is
what makes the M2 comparison fair: if Tesseract returned only text and
EasyOCR returned text + boxes, you would be comparing two different things.

The artifact is:

    OcrResult
      .text           the full page text, in reading order
      .words          list[OcrWord] with text, box, and confidence
      .mean_confidence
      .engine         which engine produced it
      .latency_ms
      .page_size      (width, height) of the image it came from

Why boxes and confidence matter downstream:

* **Boxes** let a later stage crop a region of the page (e.g. "just the
  RESULTS table") instead of re-parsing the whole text. They also let the
  Streamlit UI highlight where a field was found on the scan.
* **Confidence** is the cheapest available proxy for "did the OCR get this
  right?". Low-confidence words are where downstream extraction errors come
  from, so M8's error categories will use it.

An engine that cannot produce boxes or confidence must still return the shape
-- with empty lists -- rather than a different type. The pipeline should not
care which engine ran.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image


@dataclass(frozen=True)
class BoundingBox:
    """A rectangle in pixel coordinates of the source image."""

    left: int
    top: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height

    def as_tuple(self) -> tuple[int, int, int, int]:
        """(left, top, right, bottom)."""
        return (self.left, self.top, self.right, self.bottom)

    def area(self) -> int:
        return self.width * self.height


@dataclass(frozen=True)
class OcrWord:
    """One recognised word with its position and confidence."""

    text: str
    box: BoundingBox
    confidence: float  # 0.0 - 1.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "box": self.box.as_tuple(),
            "confidence": round(self.confidence, 4),
        }


@dataclass
class OcrResult:
    """The output of one OCR pass over one page."""

    text: str
    words: list[OcrWord] = field(default_factory=list)
    engine: str = "unknown"
    latency_ms: float = 0.0
    page_size: tuple[int, int] = (0, 0)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def mean_confidence(self) -> float:
        """Average word confidence, or 0.0 if there were no words."""
        if not self.words:
            return 0.0
        return sum(w.confidence for w in self.words) / len(self.words)

    @property
    def low_confidence_words(self) -> list[OcrWord]:
        """Words the engine was unsure about -- the likely error sources."""
        return [w for w in self.words if w.confidence < 0.6]

    def lines(self) -> list[str]:
        """Reconstruct lines by grouping words that share a text row.

        OCR engines return words in a flat list. To rebuild lines we bucket
        words by their vertical centre and sort each bucket horizontally.

        The tolerance matters: a slightly rotated page shifts the vertical
        centre of words on the same line by a few pixels, so a tight
        tolerance splits one line into two. We therefore use a generous
        tolerance relative to the median word height.

        Note that this is a *reconstruction* and is not always as good as
        the engine's own ``text``. On a two-column form, words from the
        left and right column share a vertical band and get merged into one
        line. So downstream code should read :attr:`text` for content and
        use :meth:`lines` only when it needs the line structure explicitly.
        """
        if not self.words:
            return [line for line in self.text.splitlines() if line.strip()]

        # Estimate the row height from the median word height.
        heights = sorted(w.box.height for w in self.words)
        median_height = heights[len(heights) // 2] or 1
        # Generous: half a line of vertical slack absorbs page skew.
        tolerance = max(6, int(median_height * 0.75))

        buckets: dict[int, list[OcrWord]] = {}
        for word in self.words:
            centre = word.box.top + word.box.height // 2
            key = next((k for k in buckets if abs(k - centre) <= tolerance), centre)
            buckets.setdefault(key, []).append(word)

        result: list[str] = []
        for key in sorted(buckets):
            row = sorted(buckets[key], key=lambda w: w.box.left)
            result.append(" ".join(w.text for w in row))
        return result

    def as_dict(self) -> dict[str, Any]:
        return {
            "engine": self.engine,
            "text": self.text,
            "mean_confidence": round(self.mean_confidence, 4),
            "word_count": len(self.words),
            "page_size": list(self.page_size),
            "latency_ms": self.latency_ms,
            "words": [w.as_dict() for w in self.words],
            **({"meta": self.meta} if self.meta else {}),
        }


def reconstruct_reading_order(words: list[OcrWord]) -> list[str]:
    """Rebuild lines from words, sorted into reading order.

    An OCR engine hands back a flat list of recognised text regions in
    whatever order its detector produced. That order is often *not* the
    order a human reads the page.

    EasyOCR is the case in point. On a lab report with a two-column
    footer, it returns the footer blocks interleaved with the body, so
    the page text reads backwards in places. The characters are all
    correct -- only the order is wrong -- and the damage is severe:
    measured on the M2 benchmark, EasyOCR's CER was 0.286 as reported
    but **0.050 when the words were compared order-insensitively**.
    So roughly 83% of its "error" was reading order, not recognition.

    We can fix it because we have the geometry. The algorithm is the
    standard one:

    1. Group words into **rows** by their vertical centre, with a
       tolerance proportional to the median word height (page skew
       shifts a row's centre by a few pixels).
    2. Within a row, sort by ``left``.
    3. Rows are ordered by their vertical position.

    The result is a plain top-to-bottom, left-to-right reading of the
    page, which is what both the ground truth and a human reader
    expect.

    A limitation worth stating: this is a *global* sort, so a genuine
    two-column layout (two side-by-side blocks of prose) will be
    interleaved line by line rather than read column by column. For the
    forms in this project that is the right trade -- the layouts are
    label/value and short tables, not newspaper columns -- and the
    alternative (column detection) is a much larger piece of work for
    no measurable gain here.
    """
    if not words:
        return []

    heights = sorted(w.box.height for w in words)
    median_height = heights[len(heights) // 2] or 1
    tolerance = max(6, int(median_height * 0.75))

    buckets: dict[int, list[OcrWord]] = {}
    for word in words:
        centre = word.box.top + word.box.height // 2
        # Find an existing bucket within tolerance; otherwise start one.
        key = next((k for k in buckets if abs(k - centre) <= tolerance), centre)
        buckets.setdefault(key, []).append(word)

    lines: list[str] = []
    for key in sorted(buckets):
        row = sorted(buckets[key], key=lambda w: w.box.left)
        lines.append(" ".join(w.text for w in row))
    return lines


class OcrEngine(ABC):
    """Base class for every OCR engine.

    Subclasses implement :meth:`_recognize`. The public :meth:`recognize`
    wraps it with timing so every engine reports latency the same way.
    """

    name: str = "base"

    def __init__(self, lang: str = "en") -> None:
        self.lang = lang

    @abstractmethod
    def _recognize(self, image: Image.Image) -> tuple[str, list[OcrWord]]:
        """Return (text, words) for the given image."""

    def recognize(self, image: Image.Image) -> OcrResult:
        """Run OCR on an image and return the standard artifact."""
        started = time.perf_counter()
        text, words = self._recognize(image)
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        return OcrResult(
            text=text,
            words=words,
            engine=self.name,
            latency_ms=latency_ms,
            page_size=image.size,
        )

    def recognize_file(self, path: Path | str) -> OcrResult:
        """Convenience wrapper: open an image file and OCR it."""
        with Image.open(path) as image:
            return self.recognize(image.convert("RGB"))
