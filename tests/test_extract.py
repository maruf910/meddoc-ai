"""Tests for the extraction layer (M3).

The regex tests are the important ones: every one of them encodes a bug
that was found by running the extractor against *real OCR output* rather
than clean text. They are regression guards.
"""

from __future__ import annotations

import pytest

from meddoc.extract.evaluate import (
    ExtractorScorecard,
    _norm_date,
    _norm_number,
    score_extraction,
)
from meddoc.extract.regex_extractor import (
    _BILLED_LINE,
    extract_claim,
    extract_claim_id,
    extract_lab,
)
from meddoc.extract.schemas import (
    ExtractedBilledItem,
    ExtractedClaim,
    ExtractedLabResult,
)
from meddoc.ocr.base import OcrResult

# --------------------------------------------------------------------------
# Regex extraction -- clean text
# --------------------------------------------------------------------------


LAB_TEXT = """\
Emirates General Diagnostics Laboratory
Department of Pathology & Clinical Chemistry
Patient: Jean Warren
MRN: MRN478998
Report Date: 2026-04-25
Ordering Provider: Sunrise Family Clinic
RESULTS
Random Glucose: 83 mg/dL   Flag: N
ESR: 33 mm/hr   Flag: H
Urinalysis: Negative   Flag: N
"""

CLAIM_TEXT = """\
Sahala Health Insurance Company
Outpatient Claim Form - Member Copy
Claim ID: C-0001
Claim Date: 2026-04-25
Member Name: Jean Warren
Member ID: MEM480047
Provider: Sunrise Family Clinic
DIAGNOSIS
Urinary tract infection
BILLED ITEMS
Item Code Description Amount (AED)
LAB-CBC Complete Blood Count 832.26
LAB-UA Urinalysis 618.94
Total Claim Amount (AED): 1451.20
"""


def test_extract_lab_header_fields() -> None:
    lab = extract_lab(OcrResult(text=LAB_TEXT))
    assert lab.patient == "Jean Warren"
    assert lab.mrn == "MRN478998"
    assert lab.report_date is not None
    assert lab.report_date.isoformat() == "2026-04-25"
    assert lab.provider == "Sunrise Family Clinic"
    assert lab.missing_fields == []


def test_extract_lab_results() -> None:
    lab = extract_lab(OcrResult(text=LAB_TEXT))
    assert len(lab.results) == 3
    assert lab.results[0].test == "Random Glucose"
    assert lab.results[0].value == "83"
    assert lab.results[0].unit == "mg/dL"
    assert lab.results[0].flag == "N"
    assert lab.results[1].flag == "H"
    assert lab.results[2].value == "Negative"


def test_extract_claim_header_fields() -> None:
    claim = extract_claim(OcrResult(text=CLAIM_TEXT))
    assert claim.claim_id == "C-0001"
    assert claim.patient == "Jean Warren"
    assert claim.member_id == "MEM480047"
    assert claim.provider == "Sunrise Family Clinic"
    assert claim.diagnosis_text == "Urinary tract infection"
    assert claim.claim_date is not None
    assert claim.claim_date.isoformat() == "2026-04-25"


def test_extract_claim_billed_items_and_total() -> None:
    claim = extract_claim(OcrResult(text=CLAIM_TEXT))
    assert len(claim.billed_items) == 2
    assert claim.billed_items[0].code == "LAB-CBC"
    assert claim.billed_items[0].name == "Complete Blood Count"
    assert claim.billed_items[0].amount == pytest.approx(832.26)
    assert claim.billed_items[1].code == "LAB-UA"
    assert claim.total_amount == pytest.approx(1451.20)


def test_extract_claim_id_helper() -> None:
    assert extract_claim_id(OcrResult(text=CLAIM_TEXT)) == "C-0001"
    assert extract_claim_id(OcrResult(text="nothing here")) is None


# --------------------------------------------------------------------------
# Regression: OCR reality
# --------------------------------------------------------------------------


def test_label_without_colon_still_matches() -> None:
    """Tesseract often drops the colon after a label.

    A pattern that requires the colon matches nothing on OCR text, which
    looks perfect in unit tests and fails completely in production.
    """
    text = LAB_TEXT.replace("Patient:", "Patient").replace("MRN:", "MRN")
    lab = extract_lab(OcrResult(text=text))
    assert lab.patient == "Jean Warren"
    assert lab.mrn == "MRN478998"


def test_patient_label_does_not_match_inside_outpatient() -> None:
    """"Outpatient Claim Form - Member Copy" is not a patient name."""
    text = "Outpatient Claim Form - Member Copy\n" + CLAIM_TEXT
    claim = extract_claim(OcrResult(text=text))
    assert claim.patient == "Jean Warren"


def test_merged_two_column_line_does_not_swallow_the_next_label() -> None:
    """OCR merges two columns: "Patient X MRN Y" on one line."""
    text = LAB_TEXT.replace(
        "Patient: Jean Warren\nMRN: MRN478998\n", "Patient Jean Warren MRN MRN478998\n"
    )
    lab = extract_lab(OcrResult(text=text))
    assert lab.patient == "Jean Warren"
    assert lab.mrn == "MRN478998"


def test_member_id_tolerates_ocr_confusing_i_with_one() -> None:
    """OCR reads "Member ID" as "Member 1D"."""
    text = CLAIM_TEXT.replace("Member ID:", "Member 1D:")
    claim = extract_claim(OcrResult(text=text))
    assert claim.member_id == "MEM480047"


def test_member_id_tolerates_a_stray_equals_sign() -> None:
    text = CLAIM_TEXT.replace("Member ID:", "Member ID =")
    claim = extract_claim(OcrResult(text=text))
    assert claim.member_id == "MEM480047"


@pytest.mark.parametrize(
    "line",
    [
        "LAB-PFT | Pulmonary Function Test 778.00 |",
        "LAB-TIBC TIBC 168.49 |",
        "| LAB-CBC Complete Blood Count 575.53 |",
        "LAB-CBC. Complete Blood Count | 832.26",
        "LAB-UA Urinalysis | 618.94",
        "LAB-VITD. Vitamin D 58.44",
    ],
)
def test_billed_line_survives_ocr_column_rules(line: str) -> None:
    """The table's vertical rules come back as "|" all over the line."""
    match = _BILLED_LINE.match(line)
    assert match is not None, f"did not parse: {line!r}"
    assert match.group("code")
    assert match.group("name")
    assert match.group("amount")


def test_two_column_layout_results_parse() -> None:
    """The two-column layout puts the flag in brackets."""
    text = """\
RESULTS
Complete Blood Count                        15.5 g/dL  [N]
Serum Iron                                  103 ug/dL  [H]
"""
    lab = extract_lab(OcrResult(text=text))
    assert len(lab.results) == 2
    assert lab.results[0].value == "15.5"
    assert lab.results[0].flag == "N"
    assert lab.results[1].flag == "H"


def test_table_layout_results_parse() -> None:
    """The table layout has a header row and a reference-range column."""
    text = """\
RESULTS
Test Result Unit Flag Reference Range
Serum Creatinine 0.98 mg/dL N 0.6 - 1.2
Chest X-Ray Negative - N 0 - 0
"""
    lab = extract_lab(OcrResult(text=text))
    assert len(lab.results) == 2
    assert lab.results[0].test == "Serum Creatinine"
    assert lab.results[0].value == "0.98"
    assert lab.results[0].unit == "mg/dL"
    assert lab.results[0].flag == "N"
    # The word-valued row with the bare "-" separator.
    assert lab.results[1].test == "Chest X-Ray"
    assert lab.results[1].value == "Negative"
    assert lab.results[1].flag == "N"


def test_missing_fields_are_reported_not_guessed() -> None:
    """A field that is absent must be None, never a guess."""
    lab = extract_lab(OcrResult(text="Some unrelated text"))
    assert lab.patient is None
    assert lab.mrn is None
    assert lab.results == []
    assert "patient" in lab.missing_fields
    assert "mrn" in lab.missing_fields


# --------------------------------------------------------------------------
# Schemas
# --------------------------------------------------------------------------


def test_flag_is_normalised_to_uppercase() -> None:
    result = ExtractedLabResult(test="ESR", value="33", unit="mm/hr", flag="h")
    assert result.flag == "H"


def test_flag_empty_string_becomes_none() -> None:
    result = ExtractedLabResult(test="ESR", value="33", flag="  ")
    assert result.flag is None


def test_extracted_claim_as_dict_is_json_safe() -> None:
    claim = ExtractedClaim(
        claim_id="C-1",
        billed_items=[ExtractedBilledItem(code="LAB-CBC", name="CBC", amount=1.5)],
    )
    payload = claim.as_dict()
    assert payload["billed_items"][0]["amount"] == 1.5


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------


def test_norm_number_matches_across_representations() -> None:
    assert _norm_number(83) == _norm_number("83") == _norm_number("83.0")
    assert _norm_number("83") != _norm_number("84")
    assert _norm_number(None) is None


def test_norm_date_parses_common_formats() -> None:
    assert _norm_date("2026-04-25") == "2026-04-25"
    assert _norm_date("25/04/2026") == "2026-04-25"
    assert _norm_date(None) is None


def test_score_extraction_counts_a_correct_field() -> None:
    from meddoc.datagen.schemas import DocumentTruth

    truth = DocumentTruth.model_validate(
        {
            "claim_id": "C-0001",
            "lab_report": {
                "doc_id": "L1",
                "patient": "Jean Warren",
                "mrn": "MRN478998",
                "report_date": "2026-04-25",
                "provider": "Sunrise Family Clinic",
            },
            "claim_form": {
                "doc_id": "C1",
                "claim_id": "C-0001",
                "patient": "Jean Warren",
                "member_id": "MEM480047",
                "claim_date": "2026-04-25",
                "provider": "Sunrise Family Clinic",
                "diagnosis_text": "Urinary tract infection",
                "billed_items": [
                    {
                        "code": "LAB-CBC",
                        "name": "Complete Blood Count",
                        "amount": 832.26,
                    },
                    {"code": "LAB-UA", "name": "Urinalysis", "amount": 618.94},
                ],
            },
        }
    )
    card = ExtractorScorecard(name="test")
    lab = extract_lab(OcrResult(text=LAB_TEXT))
    claim = extract_claim(OcrResult(text=CLAIM_TEXT))
    score_extraction(card, lab, claim, truth)
    assert card.micro_f1 > 0.9


def test_macro_f1_ignores_fields_with_no_instances() -> None:
    """A field that never appeared has no defined F1."""
    card = ExtractorScorecard(name="test")
    card.scorecard.add("never.seen", predicted="x", truth="y")
    assert card.macro_f1 == 0.0
    assert card.micro_f1 == 0.0


def test_scorecard_counts_a_false_positive() -> None:
    card = ExtractorScorecard(name="test")
    card.scorecard.add("f", predicted="x", truth=None)
    score = card.scorecard.scores["f"]
    assert score.false_positives == 1
    assert score.false_negatives == 0
    assert score.precision == 0.0


def test_scorecard_counts_a_false_negative() -> None:
    card = ExtractorScorecard(name="test")
    card.scorecard.add("f", predicted=None, truth="x")
    score = card.scorecard.scores["f"]
    assert score.false_negatives == 1
    assert score.recall == 0.0


def test_scorecard_ignores_both_absent() -> None:
    card = ExtractorScorecard(name="test")
    matched = card.scorecard.add("f", predicted=None, truth=None)
    assert matched is True
    score = card.scorecard.scores["f"]
    assert score.true_positives == 0
    assert score.false_positives == 0
    assert score.false_negatives == 0


# --------------------------------------------------------------------------
# Benchmark harness
# --------------------------------------------------------------------------


def test_extraction_benchmark_table_renders() -> None:
    from meddoc.extract.benchmark import BenchmarkReport

    report = BenchmarkReport(
        rows=[
            {
                "extractor": "regex",
                "documents": 5,
                "micro_f1": 0.9,
                "macro_f1": 0.85,
                "avg_latency_ms": 1.2,
                "cost_usd_per_doc": 0.0,
                "errors": 0,
            }
        ]
    )
    table = report.to_table()
    assert "regex" in table
    assert "0.9000" in table


def test_extraction_benchmark_row_shape() -> None:
    from meddoc.extract.benchmark import ExtractionBenchmark

    bench = ExtractionBenchmark(name="regex")
    bench.documents = 2
    bench.scorecard.documents = 2
    bench.scorecard.latency_ms = 20.0
    row = bench.as_row()
    assert row["extractor"] == "regex"
    assert row["documents"] == 2
    assert row["avg_latency_ms"] == pytest.approx(10.0)
