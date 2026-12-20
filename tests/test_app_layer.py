"""Tests for the M8/M9 layer: OCR cache, benchmark scoring, service, API.

None of these touch Tesseract or the network: OCR is a counting stub,
and the scoring tests build pipeline results by hand.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from meddoc.common.llm_client import Usage
from meddoc.datagen.schemas import DocumentTruth
from meddoc.decision.engine import DecisionResult, StageTiming
from meddoc.eval.benchmark import Variant, markdown_table, score_results
from meddoc.ocr.base import BoundingBox, OcrEngine, OcrResult, OcrWord
from meddoc.ocr.cache import CachedOcrEngine
from meddoc.pipeline import PipelineResult

# --- OCR cache ------------------------------------------------------------------


class CountingOcr(OcrEngine):
    name = "counting"

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def _recognize(self, image: Image.Image) -> tuple[str, list[OcrWord]]:
        self.calls += 1
        return f"page {image.width}", [OcrWord("page", BoundingBox(0, 0, 5, 5), 0.9)]


def test_ocr_cache_serves_the_same_page_once(tmp_path: Path) -> None:
    inner = CountingOcr()
    engine = CachedOcrEngine(inner, cache_dir=tmp_path)
    page = Image.new("RGB", (40, 20), "white")

    first = engine.recognize(page)
    second = engine.recognize(page)

    assert inner.calls == 1
    assert (engine.hits, engine.misses) == (1, 1)
    assert second.text == first.text
    # The cached result keeps the latency measured on the real run.
    assert second.latency_ms == first.latency_ms


def test_ocr_cache_key_changes_with_the_pixels(tmp_path: Path) -> None:
    inner = CountingOcr()
    engine = CachedOcrEngine(inner, cache_dir=tmp_path)
    engine.recognize(Image.new("RGB", (40, 20), "white"))
    engine.recognize(Image.new("RGB", (40, 20), "black"))
    assert inner.calls == 2


def test_ocr_cache_survives_a_corrupt_entry(tmp_path: Path) -> None:
    inner = CountingOcr()
    engine = CachedOcrEngine(inner, cache_dir=tmp_path)
    page = Image.new("RGB", (40, 20), "white")
    engine.recognize(page)
    for entry in (tmp_path / "counting").glob("*.pkl"):
        entry.write_bytes(b"not a pickle")
    assert engine.recognize(page).text == "page 40"
    assert inner.calls == 2


# --- LLM cost accounting -----------------------------------------------------------


def test_list_cost_counts_cache_hits_at_their_price() -> None:
    usage = Usage(cost_usd=0.002, saved_usd=0.003)
    assert usage.list_cost_usd == pytest.approx(0.005)


# --- benchmark scoring ---------------------------------------------------------------


def _truth(claim_id: str, expected: str) -> DocumentTruth:
    return DocumentTruth.model_validate(
        {
            "claim_id": claim_id,
            "lab_report": {
                "doc_id": f"lab_{claim_id}",
                "kind": "lab_report",
                "patient": "A",
                "mrn": "MRN1",
                "report_date": "2026-01-01",
                "layout": "plain",
                "provider": "P",
                "results": [],
            },
            "claim_form": {
                "doc_id": f"claim_{claim_id}",
                "kind": "claim_form",
                "claim_id": claim_id,
                "claim_date": "2026-01-01",
                "patient": "A",
                "member_id": "MEM1",
                "provider": "P",
                "diagnosis_text": "x",
                "icd10_code": "E11",
                "billed_items": [],
                "total_amount": 0,
            },
            "expected_decision": expected,
            "expected_icd10": "E11",
        }
    )


def _result(claim_id: str, decision: str, *, cost: float = 0.0) -> PipelineResult:
    timing = StageTiming(ocr_ms=900, total_ms=1000, cost_usd=cost)
    ocr = OcrResult(text="", latency_ms=450)
    return PipelineResult(
        claim_id=claim_id,
        decision=DecisionResult(
            claim_id=claim_id, decision=decision, icd10_code="E11", timing=timing  # type: ignore[arg-type]
        ),
        lab_ocr=ocr,
        claim_ocr=ocr,
    )


def test_score_results_counts_unsafe_approvals_and_cost() -> None:
    truths = {
        "C1": _truth("C1", "APPROVE"),
        "C2": _truth("C2", "REJECT"),
        "C3": _truth("C3", "REVIEW"),
    }
    results = [
        _result("C1", "APPROVE", cost=0.001),
        _result("C2", "APPROVE", cost=0.001),  # should have been rejected: unsafe
        _result("C3", "REVIEW", cost=0.001),
    ]
    report = score_results(Variant("t", "tesseract", "regex"), results, truths)

    assert report.decision_accuracy == pytest.approx(2 / 3, abs=1e-4)
    assert report.unsafe_approvals == 1
    assert report.icd_accuracy == 1.0
    assert report.usd_per_1k == pytest.approx(1.0)
    assert report.confusion["REJECT"]["APPROVE"] == 1
    # latency = 1000 total - 900 wall OCR + 2 x 450 measured OCR = 1000 ms
    assert report.p50_s == pytest.approx(1.0)
    assert [w["claim_id"] for w in report.wrong] == ["C2"]


def test_skipped_rows_still_render_in_the_table() -> None:
    from meddoc.eval.benchmark import VariantReport

    skipped = VariantReport(Variant("Vision Sonnet", "tesseract", "llm-vision"),
                            status="skipped: needs ANTHROPIC_API_KEY in .env")
    table = markdown_table([skipped])
    assert "Vision Sonnet" in table and "skipped" in table


# --- service + API ---------------------------------------------------------------------


def test_service_refuses_llm_extractor_without_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    from meddoc import service

    monkeypatch.setattr(service, "llm_available", lambda: False)
    service.get_pipeline.cache_clear()
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        service.get_pipeline("tesseract", "llm-text")
    with pytest.raises(ValueError):
        service.get_pipeline("nope", "regex")


def test_api_health_and_error_codes(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient

    from meddoc import service
    from meddoc.api.main import app

    monkeypatch.setattr(service, "llm_available", lambda: False)
    client = TestClient(app)

    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert health["llm_available"] is False

    monkeypatch.setattr(service, "list_samples", lambda: [])
    assert client.post("/adjudicate/sample/C-404").status_code == 404
