"""The extraction output contract.

The extractors (regex, LLM-text, LLM-vision) all return the *same* shapes,
so the evaluation harness can compare them field by field without knowing
which one produced the output.

Two schemas:

* :class:`ExtractedLab` -- the fields we pull off a lab report.
* :class:`ExtractedClaim` -- the fields we pull off a claim form.

Every field is optional (``None`` when absent). That is deliberate. A
medical pipeline must be able to say "I could not read this" instead of
guessing, and a field that is missing from the document is a legitimate
outcome that the extractor must be able to express. It also means the
*evaluator* can distinguish "extractor said not found" from "extractor
never ran".

The ``evidence`` fields carry the box of the word the value came from, so
the UI can highlight *where* on the scan a field was read. This is why the
OCR layer bothers to produce word boxes at all.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from pydantic import BaseModel, Field, field_validator

from meddoc.ocr.base import BoundingBox


class ExtractedLabResult(BaseModel):
    """One test result line."""

    test: str | None = None
    value: str | None = None
    unit: str | None = None
    flag: str | None = None
    box: BoundingBox | None = None

    @field_validator("flag")
    @classmethod
    def _upper_flag(cls, value: str | None) -> str | None:
        """Flags are uppercase in every layout; normalise so comparisons work."""
        if value is None:
            return None
        cleaned = value.strip().upper()
        return cleaned or None


class ExtractedLab(BaseModel):
    """The fields read off a lab report."""

    patient: str | None = None
    mrn: str | None = None
    report_date: date | None = None
    provider: str | None = None
    results: list[ExtractedLabResult] = Field(default_factory=list)
    # Populated by the extractor that produced this, e.g. "regex".
    extractor: str = "unknown"
    # Which fields the extractor could not find. Useful for routing
    # incomplete claims to human review.
    missing_fields: list[str] = Field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class ExtractedBilledItem(BaseModel):
    """One billed line on a claim form."""

    code: str | None = None
    name: str | None = None
    amount: float | None = None
    box: BoundingBox | None = None


class ExtractedClaim(BaseModel):
    """The fields read off a claim form."""

    claim_id: str | None = None
    claim_date: date | None = None
    patient: str | None = None
    member_id: str | None = None
    provider: str | None = None
    diagnosis_text: str | None = None
    icd10_code: str | None = None
    billed_items: list[ExtractedBilledItem] = Field(default_factory=list)
    total_amount: float | None = None
    extractor: str = "unknown"
    missing_fields: list[str] = Field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class ExtractionResult(BaseModel):
    """Both documents plus bookkeeping, as returned by a pipeline stage."""

    claim_id: str | None = None
    lab: ExtractedLab = Field(default_factory=ExtractedLab)
    claim: ExtractedClaim = Field(default_factory=ExtractedClaim)
    extractor: str = "unknown"
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    meta: dict[str, Any] = Field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")
