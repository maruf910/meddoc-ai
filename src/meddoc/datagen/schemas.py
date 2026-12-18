"""Ground-truth schemas for synthetic documents.

These Pydantic models are the *contract* between the generator and everything
downstream. The generator writes them to ``data/truth/<id>.json``; the OCR,
extraction, ICD, RAG, decision and evaluation modules read them as the
reference answer.

Two rules:
  * Everything is synthetic. No real patient data, ever.
  * A field that could not be read from the scan is ``None``, not a guess.
    This mirrors the "use null if missing" rule the LLM extractor follows, so
    the generator and the extractor agree on what "missing" means.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

Flag = Literal["H", "L", "N", "HH", "LL", "CRIT"]
Layout = Literal["plain", "table", "two_column"]
DocumentKind = Literal["lab_report", "claim_form"]


class LabResult(BaseModel):
    """One test result line on a lab report.

    ``value`` is the *display string*, exactly as it appears on the page:
    ``"83"``, ``"13.4"``, ``"Negative"``. Keeping it as text rather than a
    float matters: qualitative tests (urinalysis, chest X-ray) have no
    number on the sheet, so a float-typed truth would record ``0.0`` for a
    page that says "Negative" -- and the ground truth would contradict the
    document it describes.
    """

    test: str
    value: str
    unit: str
    flag: Flag = "N"
    reference_low: float | None = None
    reference_high: float | None = None


class BilledItem(BaseModel):
    """One line item on a claim form."""

    code: str
    name: str
    amount: float


class LabReport(BaseModel):
    """Ground truth for a generated lab report document."""

    doc_id: str
    kind: DocumentKind = "lab_report"
    patient: str
    mrn: str
    report_date: date
    layout: Layout = "plain"
    provider: str
    results: list[LabResult] = Field(default_factory=list)


class ClaimForm(BaseModel):
    """Ground truth for a generated claim form document."""

    doc_id: str
    kind: DocumentKind = "claim_form"
    claim_id: str
    patient: str
    member_id: str
    claim_date: date
    provider: str
    diagnosis_text: str
    icd10_code: str | None = None
    billed_items: list[BilledItem] = Field(default_factory=list)


class DiagnosisNote(BaseModel):
    """A short noisy clinical note used to train the ICD-10 classifiers."""

    note_id: str
    text: str
    icd10_code: str
    icd10_label: str


class Anomaly(BaseModel):
    """A deliberately injected defect, used to drive REVIEW/REJECT cases."""

    kind: Literal[
        "patient_mismatch",
        "date_mismatch",
        "unsupported_test",
        "missing_field",
        "critical_value",
        "coverage_exclusion",
    ]
    detail: str


class DocumentTruth(BaseModel):
    """The full ground truth for one claim: both documents plus defects.

    ``expected_decision`` is what a correct pipeline must produce. It is
    derived from the anomalies, so it is never hand-labelled by hand and never
    inconsistent with the injected defect.
    """

    claim_id: str
    lab_report: LabReport
    claim_form: ClaimForm
    anomalies: list[Anomaly] = Field(default_factory=list)
    expected_decision: Literal["APPROVE", "REJECT", "REVIEW"] = "APPROVE"
    expected_icd10: str | None = None
    expected_coverage: bool = True
    notes: str = ""


class PolicyDocument(BaseModel):
    """One synthetic insurance policy document."""

    doc_id: str
    title: str
    section: str
    body: str
