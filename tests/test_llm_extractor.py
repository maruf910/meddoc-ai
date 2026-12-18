"""Tests for the LLM extractors (M3).

These tests use a **stub client** rather than the real Anthropic API, so
they run offline and deterministically. What they verify is the plumbing:
that the prompt is built, that the response is parsed, that the Pydantic
schema is applied, and that a bad response routes to an error instead of
crashing or silently inventing data.

The stub replaces ``LLMClient.complete_json``, which is the single seam
between the extractors and the model.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from meddoc.common.llm_client import LLMClient
from meddoc.extract.llm_extractor import (
    LabPayload,
    LlmTextExtractor,
    LlmVisionExtractor,
    _clean,
)
from meddoc.ocr.base import OcrResult


class StubClient:
    """A stand-in for :class:`LLMClient` that returns canned JSON."""

    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.calls: list[dict[str, Any]] = []

    def complete_json(self, prompt=None, *, schema=None, messages=None, system=None,
                      images=None, model=None, max_tokens=2048, temperature=0.0,
                      max_validation_retries=1):
        self.calls.append(
            {
                "prompt": prompt,
                "schema": schema,
                "system": system,
                "images": list(images or []),
                "model": model,
            }
        )
        if not self.responses:
            return None, "no canned response left"
        text = self.responses.pop(0)
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            return None, f"parse error: {exc}"
        if schema is not None:
            try:
                return schema.model_validate(parsed), None
            except Exception as exc:  # noqa: BLE001
                return None, f"schema validation failed: {exc}"
        return parsed, None


LAB_JSON = json.dumps(
    {
        "patient": "Jean Warren",
        "mrn": "MRN478998",
        "report_date": "2026-04-25",
        "provider": "Sunrise Family Clinic",
        "results": [
            {"test": "Random Glucose", "value": "83", "unit": "mg/dL", "flag": "N"},
            {"test": "ESR", "value": "33", "unit": "mm/hr", "flag": "H"},
        ],
    }
)

CLAIM_JSON = json.dumps(
    {
        "claim_id": "C-0001",
        "claim_date": "2026-04-25",
        "patient": "Jean Warren",
        "member_id": "MEM480047",
        "provider": "Sunrise Family Clinic",
        "diagnosis_text": "Urinary tract infection",
        "total_amount": 1451.20,
        "billed_items": [
            {"code": "LAB-CBC", "name": "Complete Blood Count", "amount": 832.26},
            {"code": "LAB-UA", "name": "Urinalysis", "amount": 618.94},
        ],
    }
)


def test_text_extractor_parses_a_lab_report() -> None:
    stub = StubClient([LAB_JSON])
    extractor = LlmTextExtractor(client=stub)  # type: ignore[arg-type]
    lab, error = extractor.extract_lab(OcrResult(text="some ocr text"))
    assert error is None
    assert lab.patient == "Jean Warren"
    assert lab.mrn == "MRN478998"
    assert lab.report_date is not None
    assert lab.report_date.isoformat() == "2026-04-25"
    assert len(lab.results) == 2
    assert lab.results[0].value == "83"
    assert lab.results[1].flag == "H"


def test_text_extractor_parses_a_claim_form() -> None:
    stub = StubClient([CLAIM_JSON])
    extractor = LlmTextExtractor(client=stub)  # type: ignore[arg-type]
    claim, error = extractor.extract_claim(OcrResult(text="some ocr text"))
    assert error is None
    assert claim.claim_id == "C-0001"
    assert claim.member_id == "MEM480047"
    assert claim.total_amount == pytest.approx(1451.20)
    assert len(claim.billed_items) == 2
    assert claim.billed_items[0].code == "LAB-CBC"


def test_text_extractor_sends_the_ocr_text_in_the_prompt() -> None:
    stub = StubClient([LAB_JSON])
    extractor = LlmTextExtractor(client=stub)  # type: ignore[arg-type]
    extractor.extract_lab(OcrResult(text="PATIENT: JEAN WARREN"))
    prompt = stub.calls[0]["prompt"]
    assert "PATIENT: JEAN WARREN" in prompt
    assert stub.calls[0]["schema"] is LabPayload


def test_vision_extractor_sends_an_image_block() -> None:
    stub = StubClient([LAB_JSON])
    extractor = LlmVisionExtractor(client=stub)  # type: ignore[arg-type]
    lab, error = extractor.extract_lab(
        OcrResult(text="ignored"), image="data/scans/lab_0001.png"
    )
    assert error is None
    assert lab.patient == "Jean Warren"
    images = stub.calls[0]["images"]
    assert len(images) == 1
    assert images[0]["type"] == "image"
    assert images[0]["source"]["type"] == "base64"
    assert images[0]["source"]["data"]


def test_vision_extractor_without_an_image_is_an_error_not_a_crash() -> None:
    stub = StubClient([])
    extractor = LlmVisionExtractor(client=stub)  # type: ignore[arg-type]
    lab, error = extractor.extract_lab(OcrResult(text="x"), image=None)
    assert error is not None
    assert "image" in error
    assert "*llm_error" in lab.missing_fields


def test_a_malformed_response_becomes_an_error_not_a_crash() -> None:
    stub = StubClient(["not json at all"])
    extractor = LlmTextExtractor(client=stub)  # type: ignore[arg-type]
    lab, error = extractor.extract_lab(OcrResult(text="x"))
    assert error is not None
    assert lab.patient is None
    assert "*llm_error" in lab.missing_fields


def test_a_response_that_fails_validation_becomes_an_error() -> None:
    # `results` must be a list of dicts; a string breaks the schema.
    stub = StubClient([json.dumps({"patient": "X", "results": "not a list"})])
    extractor = LlmTextExtractor(client=stub)  # type: ignore[arg-type]
    lab, error = extractor.extract_lab(OcrResult(text="x"))
    assert error is not None
    assert "schema validation failed" in error


def test_missing_fields_are_reported_by_the_llm_extractor() -> None:
    stub = StubClient([json.dumps({"patient": "Jean Warren", "results": []})])
    extractor = LlmTextExtractor(client=stub)  # type: ignore[arg-type]
    lab, error = extractor.extract_lab(OcrResult(text="x"))
    assert error is None
    assert "mrn" in lab.missing_fields
    assert "results" in lab.missing_fields


def test_null_values_in_the_response_become_none() -> None:
    stub = StubClient([json.dumps({"patient": None, "mrn": None, "results": []})])
    extractor = LlmTextExtractor(client=stub)  # type: ignore[arg-type]
    lab, error = extractor.extract_lab(OcrResult(text="x"))
    assert error is None
    assert lab.patient is None
    assert lab.mrn is None


def test_result_rows_without_a_test_name_are_dropped() -> None:
    stub = StubClient(
        [json.dumps({"patient": "X", "results": [{"value": "83"}, {"test": "ESR"}]})]
    )
    extractor = LlmTextExtractor(client=stub)  # type: ignore[arg-type]
    lab, _ = extractor.extract_lab(OcrResult(text="x"))
    assert len(lab.results) == 1
    assert lab.results[0].test == "ESR"


def test_a_result_row_that_is_not_an_object_is_skipped() -> None:
    stub = StubClient([json.dumps({"patient": "X", "results": ["nope", {"test": "ESR"}]})])
    extractor = LlmTextExtractor(client=stub)  # type: ignore[arg-type]
    lab, _ = extractor.extract_lab(OcrResult(text="x"))
    assert len(lab.results) == 1


def test_billed_items_without_a_code_are_dropped() -> None:
    stub = StubClient([json.dumps({"billed_items": [{"name": "CBC"}, {"code": "LAB-CBC"}]})])
    extractor = LlmTextExtractor(client=stub)  # type: ignore[arg-type]
    claim, _ = extractor.extract_claim(OcrResult(text="x"))
    assert len(claim.billed_items) == 1
    assert claim.billed_items[0].code == "LAB-CBC"


@pytest.mark.parametrize(
    "value,expected",
    [
        (None, None),
        ("", None),
        ("   ", None),
        ("null", None),
        ("N/A", None),
        ("Jean Warren", "Jean Warren"),
        ("  Jean Warren  ", "Jean Warren"),
    ],
)
def test_clean_normalises_optional_strings(value: Any, expected: str | None) -> None:
    assert _clean(value) == expected


def test_llm_client_is_the_only_thing_that_talks_to_anthropic() -> None:
    """Guard against a module reaching for the API outside the client."""
    from pathlib import Path

    import meddoc

    root = Path(meddoc.__file__).parent
    offenders = []
    for path in root.rglob("*.py"):
        if path.name == "llm_client.py":
            continue
        text = path.read_text(encoding="utf-8")
        if "anthropic" in text.lower() and "import anthropic" in text:
            offenders.append(str(path))
    assert not offenders, f"these modules import anthropic directly: {offenders}"


def test_llm_client_can_be_constructed_without_an_api_key() -> None:
    """The client must not blow up at import time without credentials."""
    client = LLMClient(cache_dir=None)
    assert client.model
