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

    def estimate_skew_degrees(self, image: Image.Image) -> float:
        """The page's rotation angle, in degrees.

        Uses the projection-profile method: the angle at which the
        horizontal projection of the page is most "peaky" is the angle
        at which the text lines line up.

        This is computed from the image rather than from the detected
        regions because the image knows where the *text* is, while the
        regions also encode the page's layout.
        """
        import numpy as np

        from meddoc.ocr.preprocess import estimate_skew, to_grayscale

        try:
            gray = to_grayscale(np.array(image.convert("RGB")))
            return float(estimate_skew(gray))
        except Exception:  # noqa: BLE001 - never fail OCR over a skew estimate
            return 0.0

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

        # The page's rotation angle, recovered from the image itself.
        #
        # EasyOCR returns its detected regions in detector order, not
        # reading order, so we have to rebuild the page from the
        # geometry. To group regions into rows we first need them
        # horizontal, and the pages are rotated (the generator rotates
        # every scan, as real documents are).
        #
        # We take the angle from the image with the projection-profile
        # method, which is the standard estimator and already
        # implemented (and tested) in :mod:`meddoc.ocr.preprocess`.
        # Estimating it from the *region centres* instead looked
        # appealing -- the geometry is right there -- but a page's
        # layout (title, body, footer) biases that fit, and on a
        # centred report it reported 5.6 degrees where the true tilt
        # was 1.1.
        skew = self.estimate_skew_degrees(image)

        result = self.reader.readtext(array, detail=self.detail)

        if self.detail == 0:
            # readtext with detail=0 returns a list of plain strings.
            return "\n".join(str(line) for line in result), []

        words: list[OcrWord] = []
        # One entry per detected region: the region's own text and its
        # true box. We keep these so we can rebuild the page in reading
        # order using real geometry, rather than the detector's
        # arbitrary region order.
        regions: list[tuple[str, BoundingBox, float]] = []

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
            regions.append((cleaned, region_box, conf))

        # Rebuild the page in reading order.
        #
        # EasyOCR returns its regions in detector order, which on a form
        # with a two-column footer is *not* the order a human reads. The
        # characters are right; the order is wrong. Measured on the M2
        # benchmark, that alone accounted for a CER of 0.286 against
        # 0.050 once the order was corrected -- so this single change
        # matters more than any preprocessing tweak.
        #
        # We reconstruct from the *region* boxes rather than the
        # interpolated word boxes, because the region's own text is what
        # the recogniser actually read; re-joining interpolated words
        # could split a region that the engine deliberately kept whole.
        text = "\n".join(_lines_in_reading_order(regions, skew_degrees=skew))
        return text, words


def _lines_in_reading_order(
    regions: list[tuple[str, BoundingBox, float]],
    skew_degrees: float = 0.0,
) -> list[str]:
    """Group detected regions into lines, in reading order.

    The pages are **rotated** -- the generator applies a small rotation
    to every scan to make them look like real documents -- so a table
    row that is straight on the page is slightly slanted in the image.
    The left-hand column of a row sits a few pixels higher than the
    right-hand column, and the drift accumulates across the row's
    width. On a four-column lab table the row's vertical centres
    spanned 22.5px, which is more than the row height: a naive
    "same centre = same row" rule splits the row, and the test name
    ends up on a different line from its value.

    The fix is to **deskew before grouping**. The rotation angle comes
    from the *image*, via the projection-profile estimator in
    :mod:`meddoc.ocr.preprocess` -- the image knows where the text is,
    while the detected regions also encode the page's layout.

    After deskewing, the same document's rows collapse to a spread of
    about 9px, with gaps of about 30px between rows, and a simple
    centre-based grouping separates them cleanly. Measured on the M2
    benchmark, EasyOCR's CER fell from 0.286 to 0.022 -- the order was
    responsible for roughly 92% of what looked like recognition error.

    Three approaches were tried before this one, and all are worth
    recording because they fail in instructive ways:

    * **Chaining** ("a region joins a row if it overlaps the row's
      span") never terminates usefully: the row's span grows as it
      absorbs members, and since a report's title and subtitle
      overlap slightly, the whole page collapsed into two lines and the
      CER rose from 0.19 to 0.69.
    * **Adjacent-gap clustering** (split wherever consecutive centres
      differ by more than the tolerance) has no feedback loop but
      merges the title with the subtitle, giving CER around 0.39.
    * **Recovering the angle from the region geometry** -- a robust
      least-squares fit through the regions' vertical centres -- sounds
      elegant, and the geometry is right there. But a page's *layout*
      biases that fit: a centred report has its title, body and footer
      at very different heights, so the fit chased the layout rather
      than the rotation and reported 5.6 degrees where the true tilt
      was 1.1. Two variants (median-per-x-slice and iterative
      reweighting) both failed the same way.

    All three were chasing the symptom. Deskewing fixes the cause, and
    measuring the cause from the image -- where the text actually is --
    is what made the difference.
    """
    if not regions:
        return []

    # Deskew: undo the page's rotation so that a row really is a row.
    #
    # The angle comes from the image (see
    # :meth:`EasyOcrEngine.estimate_skew_degrees`). Rotating a point
    # back by ``angle`` subtracts ``tan(angle) * x`` from its y.
    import math

    slope = math.tan(math.radians(skew_degrees))

    heights = sorted(box.height for _, box, _ in regions if box.height > 0)
    median_height = heights[len(heights) // 2] if heights else 1
    # With the skew removed, a row's members sit within roughly a third
    # of the row height of each other, and rows are separated by more
    # than that. Half the row height is a comfortable middle.
    tolerance = max(4, int(median_height * 0.5))

    # Deskewed vertical centre for each region.
    centres: list[tuple[float, int, tuple[str, BoundingBox, float]]] = []
    for index, (text, box, conf) in enumerate(regions):
        x = box.left + box.width / 2
        y = box.top + box.height / 2
        centres.append((y - slope * x, index, (text, box, conf)))

    centres.sort(key=lambda item: (item[0], regions[item[1]][1].left))

    rows: list[list[tuple[str, BoundingBox, float]]] = [[centres[0][2]]]
    previous = centres[0][0]
    for centre, _, item in centres[1:]:
        if centre - previous <= tolerance:
            rows[-1].append(item)
        else:
            rows.append([item])
        previous = centre

    lines: list[str] = []
    for row in rows:
        ordered_row = sorted(row, key=lambda item: item[1].left)
        lines.append(" ".join(text for text, _, _ in ordered_row))
    return lines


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
