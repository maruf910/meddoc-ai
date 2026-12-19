"""Tests for the OCR layer (M2).

These tests do not require the OCR binaries to be installed: they test the
*shape* of the contract, the box maths, and the line reconstruction. The
engine-specific tests skip themselves when the dependency is missing.
"""

from __future__ import annotations

from PIL import Image

from meddoc.ocr.base import BoundingBox, OcrEngine, OcrResult, OcrWord
from meddoc.ocr.pdf import MIN_TEXT_LAYER_WORDS, extract_pdf_text
from meddoc.ocr.preprocess import (
    CONFIG_BINARIZE,
    CONFIG_FULL,
    CONFIG_GRAY,
    CONFIG_RAW,
    PreprocessConfig,
    adaptive_binarize,
    denoise,
    estimate_skew,
    preprocess,
    to_grayscale,
    upscale_to_min_height,
)

# --------------------------------------------------------------------------
# BoundingBox / OcrWord
# --------------------------------------------------------------------------


def test_bounding_box_edges_and_area() -> None:
    box = BoundingBox(left=10, top=20, width=30, height=40)
    assert box.right == 40
    assert box.bottom == 60
    assert box.area() == 1200
    assert box.as_tuple() == (10, 20, 40, 60)


def test_ocr_word_as_dict_rounds_confidence() -> None:
    word = OcrWord(text="Glucose", box=BoundingBox(1, 2, 3, 4), confidence=0.987654)
    payload = word.as_dict()
    assert payload["text"] == "Glucose"
    assert payload["box"] == (1, 2, 4, 6)
    assert payload["confidence"] == 0.9877


# --------------------------------------------------------------------------
# OcrResult
# --------------------------------------------------------------------------


def test_mean_confidence_is_zero_without_words() -> None:
    assert OcrResult(text="hello").mean_confidence == 0.0


def test_mean_confidence_averages_words() -> None:
    words = [
        OcrWord("a", BoundingBox(0, 0, 10, 10), 1.0),
        OcrWord("b", BoundingBox(0, 0, 10, 10), 0.5),
    ]
    assert OcrResult(text="a b", words=words).mean_confidence == 0.75


def test_low_confidence_words_threshold() -> None:
    words = [
        OcrWord("good", BoundingBox(0, 0, 10, 10), 0.95),
        OcrWord("maybe", BoundingBox(0, 0, 10, 10), 0.40),
        OcrWord("iffy", BoundingBox(0, 0, 10, 10), 0.59),
    ]
    result = OcrResult(text="good maybe iffy", words=words)
    assert [w.text for w in result.low_confidence_words] == ["maybe", "iffy"]


def test_lines_falls_back_to_text_when_no_words() -> None:
    result = OcrResult(text="line one\n\nline two")
    assert result.lines() == ["line one", "line two"]


def test_lines_groups_words_on_the_same_row() -> None:
    words = [
        OcrWord("Hello", BoundingBox(left=0, top=100, width=50, height=20), 0.9),
        OcrWord("World", BoundingBox(left=60, top=102, width=50, height=20), 0.9),
        OcrWord("Next", BoundingBox(left=0, top=140, width=50, height=20), 0.9),
    ]
    lines = OcrResult(text="", words=words).lines()
    assert lines == ["Hello World", "Next"]


def test_lines_absorbs_small_skew_within_a_row() -> None:
    """A 3px offset on a 20px-tall row is still one line."""
    words = [
        OcrWord("Emirates", BoundingBox(left=0, top=100, width=80, height=24), 0.95),
        OcrWord("General", BoundingBox(left=90, top=104, width=70, height=24), 0.95),
        OcrWord("Hospital", BoundingBox(left=170, top=107, width=80, height=24), 0.95),
    ]
    lines = OcrResult(text="", words=words).lines()
    assert lines == ["Emirates General Hospital"]


def test_lines_sorts_words_left_to_right() -> None:
    words = [
        OcrWord("second", BoundingBox(left=100, top=0, width=50, height=20), 0.9),
        OcrWord("first", BoundingBox(left=10, top=0, width=50, height=20), 0.9),
    ]
    assert OcrResult(text="", words=words).lines() == ["first second"]


def test_as_dict_includes_meta_only_when_present() -> None:
    plain = OcrResult(text="x").as_dict()
    assert "meta" not in plain
    with_meta = OcrResult(text="x", meta={"born_digital": True}).as_dict()
    assert with_meta["meta"] == {"born_digital": True}


# --------------------------------------------------------------------------
# OcrEngine base class
# --------------------------------------------------------------------------


class _FakeEngine(OcrEngine):
    name = "fake"

    def _recognize(self, image: Image.Image) -> tuple[str, list[OcrWord]]:
        return (
            "hello world",
            [OcrWord("hello", BoundingBox(0, 0, 10, 10), 0.8)],
        )


def test_recognize_wraps_timing_and_page_size() -> None:
    engine = _FakeEngine()
    image = Image.new("RGB", (640, 480), "white")
    result = engine.recognize(image)
    assert isinstance(result, OcrResult)
    assert result.engine == "fake"
    assert result.page_size == (640, 480)
    assert result.latency_ms >= 0.0
    assert result.text == "hello world"


def test_recognize_file_reads_an_image(tmp_path) -> None:
    path = tmp_path / "page.png"
    Image.new("RGB", (100, 50), "white").save(path)
    result = _FakeEngine().recognize_file(path)
    assert result.page_size == (100, 50)


# --------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------


def test_to_grayscale_returns_2d_array() -> None:
    gray = to_grayscale(Image.new("RGB", (20, 10), "white"))
    assert gray.ndim == 2
    assert gray.shape == (10, 20)


def test_preprocess_config_identity_flags() -> None:
    assert CONFIG_RAW.is_identity
    assert not CONFIG_GRAY.is_identity
    assert not CONFIG_FULL.is_identity
    assert not CONFIG_BINARIZE.is_identity


def test_preprocess_returns_rgb_image() -> None:
    image = Image.new("RGB", (60, 40), "white")
    out = preprocess(image, CONFIG_GRAY)
    assert isinstance(out, Image.Image)
    assert out.mode == "RGB"
    assert out.size == (60, 40)


def test_preprocess_raw_keeps_size() -> None:
    image = Image.new("RGB", (60, 40), "white")
    out = preprocess(image, CONFIG_RAW)
    assert out.size == (60, 40)


def test_deskew_on_blank_image_is_near_zero() -> None:
    import numpy as np

    blank = np.full((200, 200), 255, dtype="uint8")
    assert abs(estimate_skew(blank)) < 1.0


def test_deskew_corrects_a_rotated_text_line() -> None:
    """Rotate a synthetic page by 4 degrees; deskew should recover ~-4."""
    import numpy as np

    image = Image.new("RGB", (600, 200), "white")
    pixels = np.array(image)
    # A black horizontal band with gaps -> looks like a row of text.
    for x in range(50, 550, 30):
        pixels[95:105, x : x + 18] = 0
    rotated = Image.fromarray(pixels).rotate(4.0, fillcolor="white", expand=False)
    angle = estimate_skew(to_grayscale(rotated))
    assert abs(angle + 4.0) < 1.5, f"expected ~-4 deg, got {angle}"


def test_denoise_keeps_shape() -> None:
    import numpy as np

    noisy = np.full((40, 40), 255, dtype="uint8")
    noisy[10, 10] = 0
    out = denoise(noisy)
    assert out.shape == noisy.shape


def test_adaptive_binarize_outputs_binary_pixels() -> None:
    import numpy as np

    gray = np.full((80, 80), 200, dtype="uint8")
    gray[20:30, 20:30] = 20
    out = adaptive_binarize(gray)
    assert set(np.unique(out).tolist()).issubset({0, 255})


def test_upscale_to_min_height_is_a_noop_when_large_enough() -> None:
    import numpy as np

    gray = np.zeros((100, 100), dtype="uint8")
    assert upscale_to_min_height(gray, 50).shape == gray.shape


def test_upscale_to_min_height_scales_up() -> None:
    import numpy as np

    gray = np.zeros((100, 100), dtype="uint8")
    out = upscale_to_min_height(gray, 200)
    assert out.shape[0] == 200


# --------------------------------------------------------------------------
# PDF text layer
# --------------------------------------------------------------------------


def test_min_text_layer_words_is_sane() -> None:
    assert MIN_TEXT_LAYER_WORDS > 0


def test_extract_pdf_text_on_a_scanned_pdf_finds_no_text_layer(tmp_path) -> None:
    """A PDF that is just an image yields (almost) no text."""
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    image_path = tmp_path / "scan.png"
    Image.new("RGB", (600, 800), "white").save(image_path)

    pdf_path = tmp_path / "scan.pdf"
    pdf = canvas.Canvas(str(pdf_path), pagesize=letter)
    pdf.drawImage(str(image_path), 50, 50, width=500, height=700)
    pdf.showPage()
    pdf.save()

    result = extract_pdf_text(pdf_path)
    assert result.is_born_digital is False
    assert result.page_count == 1


def test_extract_pdf_text_on_a_born_digital_pdf(tmp_path) -> None:
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    pdf_path = tmp_path / "text.pdf"
    pdf = canvas.Canvas(str(pdf_path), pagesize=letter)
    pdf.setFont("Helvetica", 12)
    pdf.drawString(72, 700, "Patient Name MRN123456 Result Glucose 83 mg/dL")
    pdf.drawString(72, 680, "Haemoglobin 14.2 g/dL Sodium 139 mmol/L")
    pdf.drawString(72, 660, "Report Date 2026-04-25 Ordering Provider Sunrise Clinic")
    pdf.showPage()
    pdf.save()

    result = extract_pdf_text(pdf_path)
    assert result.is_born_digital is True
    assert "MRN123456" in result.text
    assert len(result.words) > 0
    assert all(w.confidence == 1.0 for w in result.words)


# --------------------------------------------------------------------------
# Engine availability (skipped when the dependency is absent)
# --------------------------------------------------------------------------


def test_tesseract_engine_reports_availability() -> None:
    from meddoc.ocr.tesseract import TesseractEngine

    engine = TesseractEngine()
    assert isinstance(engine.available(), bool)
    assert "psm 6" in engine.config


def test_easyocr_engine_reports_availability() -> None:
    from meddoc.ocr.easyocr_engine import EasyOcrEngine

    assert isinstance(EasyOcrEngine().available(), bool)


def test_easyocr_box_from_corners() -> None:
    from meddoc.ocr.easyocr_engine import _box_from_corners

    box = _box_from_corners([[10, 20], [110, 25], [108, 60], [8, 55]])
    assert box.left == 8
    assert box.top == 20
    assert box.right == 110
    assert box.bottom == 60


def test_easyocr_splits_a_region_into_words() -> None:
    """A detected *region* is a line; we must emit per-word boxes."""
    from meddoc.ocr.easyocr_engine import _split_region_words

    region = BoundingBox(left=100, top=50, width=200, height=20)
    words = _split_region_words(["Glucose", "83", "mg/dL"], region)

    assert [w for w, _ in words] == ["Glucose", "83", "mg/dL"]
    # Boxes must be left-to-right and non-overlapping-ish.
    assert words[0][1].left == 100
    assert words[1][1].left > words[0][1].left
    assert words[2][1].left > words[1][1].left
    # All boxes stay inside the region.
    for _, box in words:
        assert box.left >= region.left
        assert box.right <= region.right + 1
        assert box.top == region.top
        assert box.height == region.height


def test_easyocr_split_region_handles_empty() -> None:
    from meddoc.ocr.easyocr_engine import _split_region_words

    assert _split_region_words([], BoundingBox(0, 0, 10, 10)) == []


def test_easyocr_split_region_single_word_fills_width() -> None:
    from meddoc.ocr.easyocr_engine import _split_region_words

    region = BoundingBox(left=10, top=0, width=80, height=12)
    words = _split_region_words(["Total"], region)
    assert len(words) == 1
    assert words[0][1].left == 10
    assert words[0][1].width == 80


# --------------------------------------------------------------------------
# Reading order
#
# The regression this guards against is subtle and expensive to find: on a
# *rotated* page, a table row's members drift apart vertically by more than
# a row height, so a naive "same centre = same row" rule splits the row and
# the reading order scrambles. The fix is to deskew before grouping.
# --------------------------------------------------------------------------


def _region(text: str, left: int, top: int, width: int = 100, height: int = 20):
    from meddoc.ocr.base import BoundingBox

    return (text, BoundingBox(left=left, top=top, width=width, height=height), 0.9)


def test_reading_order_groups_a_row_when_the_page_is_not_rotated() -> None:
    from meddoc.ocr.easyocr_engine import _lines_in_reading_order

    regions = [
        _region("Test Name", 100, 100),
        _region("Result", 300, 100),
        _region("Test Name", 100, 140),
        _region("Result", 300, 140),
    ]

    lines = _lines_in_reading_order(regions, skew_degrees=0.0)

    assert lines == ["Test Name Result", "Test Name Result"]


def test_reading_order_splits_a_row_that_the_page_rotation_pulled_apart() -> None:
    """The bug this fixes: a rotated row looks like two rows.

    Without deskewing, the two members of a row are 30px apart vertically
    while the row height is only 20px, so the group breaks.
    """
    from meddoc.ocr.easyocr_engine import _lines_in_reading_order

    # A 3-degree tilt over 400px of width lifts the right-hand column
    # by ~21px relative to the left -- more than a row height.
    regions = [
        _region("Glucose", 100, 100),
        _region("5.4 mmol/L", 500, 121),
        _region("Creatinine", 100, 140),
        _region("88 umol/L", 500, 161),
    ]

    # Without the skew angle the row is split.
    unsplit = _lines_in_reading_order(regions, skew_degrees=0.0)
    assert len(unsplit) == 4

    # With it, the row is restored.
    split = _lines_in_reading_order(regions, skew_degrees=3.0)
    assert split == ["Glucose 5.4 mmol/L", "Creatinine 88 umol/L"]


def test_reading_order_reads_a_row_left_to_right() -> None:
    from meddoc.ocr.easyocr_engine import _lines_in_reading_order

    regions = [
        _region("value", 300, 100),
        _region("label", 100, 100),
    ]

    assert _lines_in_reading_order(regions) == ["label value"]


def test_reading_order_handles_an_empty_page() -> None:
    from meddoc.ocr.easyocr_engine import _lines_in_reading_order

    assert _lines_in_reading_order([]) == []


# --------------------------------------------------------------------------
# Benchmark harness
# --------------------------------------------------------------------------


def test_benchmark_table_renders_rows() -> None:
    from meddoc.ocr.benchmark import BenchmarkReport

    report = BenchmarkReport(
        rows=[
            {
                "engine": "tesseract",
                "variant": "raw",
                "docs": 2,
                "cer": 0.1,
                "wer": 0.2,
                "p50_ms": 100.0,
                "p95_ms": 200.0,
                "mean_conf": 0.9,
            }
        ]
    )
    table = report.to_table()
    assert "tesseract" in table
    assert "0.1000" in table


def test_benchmark_variant_result_aggregates() -> None:
    from meddoc.ocr.benchmark import VariantResult

    row = VariantResult(engine="fake", variant="raw")
    for _ in range(2):
        row.add(
            OcrResult(
                text="abc",
                words=[OcrWord("abc", BoundingBox(0, 0, 3, 3), 0.5)],
                latency_ms=10.0,
            ),
            reference="abc",
        )
    payload = row.as_row()
    assert payload["docs"] == 2
    assert payload["cer"] == 0.0
    assert payload["p50_ms"] == 10.0
    assert payload["mean_conf"] == 0.5


def test_benchmark_report_roundtrips_to_json(tmp_path) -> None:
    from meddoc.ocr.benchmark import BenchmarkReport

    report = BenchmarkReport(rows=[{"engine": "x", "variant": "raw", "docs": 1}])
    path = report.to_json(tmp_path / "out.json")
    assert path.exists()


def test_preprocess_config_defaults() -> None:
    config = PreprocessConfig()
    assert config.grayscale is True
    assert config.adaptive_threshold is None
    assert config.min_height == 0


def test_engine_text_keeps_line_structure_not_one_word_per_line() -> None:
    """Regression guard.

    EasyOCR returns one box per *line*. An early version joined every
    word with a newline, turning a page into one word per line and
    inflating CER from 0.02 to 0.15. Every engine must keep the engine's
    natural line structure in ``text``.
    """

    class _LineEngine(OcrEngine):
        name = "liney"

        def _recognize(self, image: Image.Image) -> tuple[str, list[OcrWord]]:
            words = [
                OcrWord(text="Glucose", box=BoundingBox(0, 0, 70, 20), confidence=0.9),
                OcrWord(text="83", box=BoundingBox(75, 0, 20, 20), confidence=0.9),
            ]
            return "Glucose 83\nTotal 100", words

    result = _LineEngine().recognize(Image.new("RGB", (10, 10), "white"))
    assert result.text.splitlines() == ["Glucose 83", "Total 100"]
    assert len(result.text.splitlines()) == 2
