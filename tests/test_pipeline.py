"""Tests for the M7 pipeline and the codebook ICD coder.

The pipeline's contract is about *degradation*: a stage that fails
must not stop the claim. So most of these tests break one stage on
purpose and check that a decision still comes out.

The codebook tests pin the Policy Section 6 behaviour: code the
documented diagnosis text against the description that best matches
it -- including when OCR has damaged the text.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from meddoc.icd.codebook import CodebookIcdClassifier, _normalise, _similarity
from meddoc.ocr.base import BoundingBox, OcrEngine, OcrResult, OcrWord
from meddoc.pipeline import ClaimsPipeline, PipelineConfig, RegexExtractorAdapter

# --- helpers -----------------------------------------------------------------


class FixedOcr(OcrEngine):
    """An OCR engine that returns canned text -- no image reading, no tesseract."""

    name = "fixed"

    def __init__(self, text: str, confidence: float = 0.95) -> None:
        super().__init__()
        self._text = text
        self._confidence = confidence

    def _recognize(self, image: Image.Image) -> tuple[str, list[OcrWord]]:
        word = OcrWord(
            text=self._text.splitlines()[0] if self._text else "",
            box=BoundingBox(0, 0, 10, 10),
            confidence=self._confidence,
        )
        return self._text, [word]


class PairOcr(OcrEngine):
    """Canned OCR text per document, keyed by the image's width.

    The pipeline OCRs the lab and the claim separately. A test needs
    each to come back with its own text, so the two test images get
    different widths and the engine picks the text from the width.
    """

    name = "pair"

    def __init__(self, by_width: dict[int, str], confidence: float = 0.95) -> None:
        super().__init__()
        self._by_width = by_width
        self._confidence = confidence

    def _recognize(self, image: Image.Image) -> tuple[str, list[OcrWord]]:
        text = self._by_width[image.width]
        word = OcrWord(
            text=text.splitlines()[0] if text else "",
            box=BoundingBox(0, 0, 10, 10),
            confidence=self._confidence,
        )
        return text, [word]


LAB_TEXT = """\
Patient: Jean Warren
MRN: MRN478998
Report Date: 2026-04-25
Ordering Provider: Sunrise Family Clinic
RESULTS
Random Glucose: 83 mg/dL   Flag: N
ESR: 33 mm/hr   Flag: H
"""

CLAIM_TEXT = """\
Claim ID: C-0001
Claim Date: 2026-04-25
Member Name: Jean Warren
Member ID: MEM480047
Provider: Sunrise Family Clinic
DIAGNOSIS
Type 2 diabetes mellitus
BILLED ITEMS
Item Code Description Amount (AED)
LAB-FPG Fasting Glucose 100.00
LAB-HBA1C HbA1c 200.00
Total Claim Amount (AED): 300.00
"""


def _write_png(path: Path, width: int = 8) -> Path:
    Image.new("RGB", (width, 8), "white").save(path)
    return path


@pytest.fixture
def claim_pair(tmp_path: Path) -> tuple[Path, Path]:
    """A lab image and a claim image with distinct widths.

    The width lets :class:`PairOcr` tell the two documents apart, so
    the lab gets the lab text and the claim gets the claim text.
    """
    return _write_png(tmp_path / "lab.png", 8), _write_png(tmp_path / "claim.png", 16)


def _pair_ocr() -> PairOcr:
    return PairOcr({8: LAB_TEXT, 16: CLAIM_TEXT})


# --- pipeline plumbing -------------------------------------------------------


def test_a_clean_pair_is_processed_end_to_end(claim_pair: tuple[Path, Path]) -> None:
    lab_png, claim_png = claim_pair
    pipeline = ClaimsPipeline(
        PipelineConfig(use_icd=False, use_policy=False),
        ocr_engine=_pair_ocr(),
    )
    result = pipeline.run_claim(lab_png, claim_png, claim_id="C-0001")
    assert result.claim_id == "C-0001"
    assert result.decision.decision in {"APPROVE", "REVIEW", "REJECT"}
    assert result.claim is not None
    assert result.claim.claim_id == "C-0001"
    assert result.lab is not None
    assert result.lab.patient == "Jean Warren"
    # Every stage ran and produced a timing.
    assert result.decision.timing.ocr_ms >= 0.0
    assert result.decision.timing.total_ms >= 0.0


def test_extraction_error_is_a_warning_not_an_exception(claim_pair) -> None:
    lab_png, claim_png = claim_pair

    class FailingExtractor:
        name = "failing"

        def extract_lab(self, ocr: OcrResult, image=None):
            from meddoc.extract.schemas import ExtractedLab

            return ExtractedLab(extractor="failing"), "lab boom"

        def extract_claim(self, ocr: OcrResult, image=None):
            from meddoc.extract.schemas import ExtractedClaim

            return ExtractedClaim(extractor="failing"), "claim boom"

    pipeline = ClaimsPipeline(
        PipelineConfig(use_icd=False, use_policy=False),
        ocr_engine=_pair_ocr(),
        extractor=FailingExtractor(),
    )
    result = pipeline.run_claim(lab_png, claim_png)
    assert any("lab extraction: lab boom" in w for w in result.warnings)
    assert any("claim extraction: claim boom" in w for w in result.warnings)
    assert result.decision.decision == "REVIEW"


def test_a_crashing_claim_does_not_take_the_batch_down(claim_pair) -> None:
    lab_png, claim_png = claim_pair

    class ExplodingPipeline(ClaimsPipeline):
        def run_claim(self, *args, **kwargs):  # type: ignore[override]
            raise RuntimeError("boom")

    pipeline = ExplodingPipeline(
        PipelineConfig(use_icd=False, use_policy=False),
        ocr_engine=_pair_ocr(),
    )
    results = pipeline.run_batch([(lab_png, claim_png, "C-0404")])
    assert len(results) == 1
    assert results[0].claim_id == "C-0404"
    assert results[0].decision.decision == "REVIEW"
    assert "pipeline_error" in results[0].warnings[0]


def test_the_pipeline_result_serialises(claim_pair) -> None:
    lab_png, claim_png = claim_pair
    pipeline = ClaimsPipeline(
        PipelineConfig(use_icd=False, use_policy=False),
        ocr_engine=_pair_ocr(),
    )
    result = pipeline.run_claim(lab_png, claim_png)
    payload = result.to_dict()
    assert payload["claim_id"] == "C-0001"
    assert "decision" in payload
    assert "lab" in payload and "claim" in payload


def test_the_regex_extractor_adapter_matches_the_protocol() -> None:
    adapter = RegexExtractorAdapter()
    assert adapter.name == "regex"
    lab, err = adapter.extract_lab(OcrResult(text=LAB_TEXT))
    claim, err2 = adapter.extract_claim(OcrResult(text=CLAIM_TEXT))
    assert err is None and err2 is None
    assert claim.claim_id == "C-0001"
    assert lab.patient == "Jean Warren"


# --- the codebook ICD coder (Policy Section 6) -------------------------------


def test_the_codebook_resolves_an_exact_claim_phrase() -> None:
    classifier = CodebookIcdClassifier()
    prediction = classifier.predict("Essential hypertension")
    assert prediction.code == "I10"
    assert prediction.confidence == 1.0
    assert prediction.classifier == "codebook"


def test_the_codebook_resolves_a_short_alias_inside_a_longer_phrase() -> None:
    classifier = CodebookIcdClassifier()
    prediction = classifier.predict("T2DM, known case")
    assert prediction.code == "E11"
    assert prediction.confidence > 0.9


def test_the_codebook_tolerates_an_ocr_damaged_diagnosis() -> None:
    """One wrong letter must still code to the right diagnosis."""
    classifier = CodebookIcdClassifier()
    prediction = classifier.predict("fron deficiency anaemia")
    assert prediction.code == "D50"
    assert prediction.is_confident()


def test_the_codebook_is_not_confident_on_an_unfamiliar_phrase() -> None:
    classifier = CodebookIcdClassifier()
    prediction = classifier.predict("Unknown nonsense phrase")
    assert not prediction.is_confident()


def test_normalise_drops_parentheticals_and_punctuation() -> None:
    assert _normalise("Essential (primary) hypertension") == "essential hypertension"
    assert _normalise("H. Pylori") == "h pylori"
    assert _normalise(None) == ""


def test_similarity_prefers_a_longer_alias() -> None:
    """A longer alias that is contained in the text outranks a shorter one."""
    long = _similarity("iron deficiency anaemia", "iron deficiency anaemia low hb")
    short = _similarity("anaemia", "iron deficiency anaemia low hb")
    assert long > short
