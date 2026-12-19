"""The batch validator.

Ties the validation layer to the data on disk. This is the piece that
turns "a rule engine that works on a context" into "a system that
adjudicates the dataset".

The important property: :func:`validate_truth_file` runs the rules
against the **ground truth**, not against OCR'd text. That isolates the
ruleset's own accuracy from the extraction accuracy, so a mistake in the
rules is not confused with a mistake in the OCR. It is the same
separation the M3 benchmark drew between extraction and scoring.

For an end-to-end run (scan -> OCR -> extract -> validate), the pipeline
in M7 feeds real extracted objects into the same engine.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from meddoc.common.config import get_settings
from meddoc.datagen.schemas import DocumentTruth
from meddoc.extract.schemas import ExtractedClaim, ExtractedLab
from meddoc.rag.stage import PolicyStage
from meddoc.validate.engine import RuleEngine
from meddoc.validate.schemas import (
    ValidationContext,
    ValidationReport,
)


def context_from_truth(
    truth: DocumentTruth, policy_stage: PolicyStage | None = None
) -> ValidationContext:
    """Build a validation context from a ground-truth document pair.

    We translate the *generator's* truth into the *extractor's* schema.
    The two are deliberately different shapes: truth uses the generator's
    ``BilledItem``/``LabResult`` models, extraction uses
    ``ExtractedBilledItem``/``ExtractedLabResult``. Converting between
    them here -- rather than making one schema do both jobs -- keeps the
    extractor's contract (optional fields, boxes, missing-field tracking)
    free of the generator's assumptions.

    When a ``policy_stage`` is supplied, the coverage map is populated
    too, which is what makes the two coverage rules fire. The ICD code
    comes from the claim itself here, because the ground truth already
    knows the intended diagnosis -- in the real pipeline M5's
    classifier supplies it instead.
    """
    lab = truth.lab_report
    claim = truth.claim_form

    extracted_lab = ExtractedLab(
        patient=lab.patient,
        mrn=lab.mrn,
        report_date=lab.report_date,
        provider=lab.provider,
        extractor="truth",
        results=[
            {
                "test": r.test,
                "value": r.value,
                "unit": r.unit,
                "flag": r.flag,
            }
            for r in lab.results
        ],
    )

    extracted_claim = ExtractedClaim(
        claim_id=claim.claim_id,
        claim_date=claim.claim_date,
        patient=claim.patient,
        member_id=claim.member_id,
        provider=claim.provider,
        diagnosis_text=claim.diagnosis_text,
        icd10_code=claim.icd10_code,
        total_amount=round(sum(i.amount for i in claim.billed_items), 2),
        extractor="truth",
        billed_items=[
            {"code": i.code, "name": i.name, "amount": i.amount}
            for i in claim.billed_items
        ],
    )

    ctx = ValidationContext(
        lab=extracted_lab,
        claim=extracted_claim,
        icd10_code=claim.icd10_code or None,
    )
    if policy_stage is not None:
        policy_stage.annotate(ctx)
    return ctx


def validate_truth_file(
    path: Path,
    engine: RuleEngine | None = None,
    policy_stage: PolicyStage | None = None,
) -> ValidationReport:
    """Adjudicate one claim from its ground-truth file."""
    engine = engine or RuleEngine()
    payload = json.loads(path.read_text(encoding="utf-8"))
    truth = DocumentTruth.model_validate(payload)
    ctx = context_from_truth(truth, policy_stage=policy_stage)
    return engine.validate(ctx)


@dataclass
class ValidationSummary:
    """Aggregate result of a batch validation run."""

    n_claims: int = 0
    decisions: Counter = field(default_factory=Counter)
    rule_hits: Counter = field(default_factory=Counter)
    severity_counts: Counter = field(default_factory=Counter)
    confusion: Counter = field(default_factory=Counter)
    reports: list[ValidationReport] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        total = max(self.n_claims, 1)
        correct = sum(
            count for (expected, actual), count in self.confusion.items() if expected == actual
        )
        return {
            "n_claims": self.n_claims,
            "decisions": dict(self.decisions),
            "rule_hits": dict(self.rule_hits),
            "severity_counts": dict(self.severity_counts),
            "accuracy": round(correct / total, 4),
            "confusion": {
                f"{expected}->{actual}": count
                for (expected, actual), count in sorted(self.confusion.items())
            },
        }


def validate_dataset(
    truth_dir: Path | None = None,
    engine: RuleEngine | None = None,
    limit: int | None = None,
    policy_stage: PolicyStage | None = None,
) -> ValidationSummary:
    """Run the ruleset over every ground-truth claim in the dataset.

    Compares each decision against ``expected_decision`` from the
    generator, giving an accuracy number and a confusion matrix. That
    matrix is the deliverable of M4: it shows *which* decisions we get
    wrong, not just how many.

    Passing a ``policy_stage`` turns on the two coverage rules, which
    is what M6 adds. Without it, they stay dormant and the accuracy
    number reflects the M4 ruleset alone -- which is exactly the
    before/after comparison the milestone is meant to show.
    """
    engine = engine or RuleEngine()
    if truth_dir is None:
        truth_dir = get_settings().truth_dir

    summary = ValidationSummary()
    paths = sorted(truth_dir.glob("*.json"))
    if limit is not None:
        paths = paths[:limit]

    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        truth = DocumentTruth.model_validate(payload)
        report = engine.validate(context_from_truth(truth, policy_stage=policy_stage))

        summary.n_claims += 1
        summary.decisions[report.decision] += 1
        summary.confusion[(truth.expected_decision, report.decision)] += 1
        for finding in report.findings:
            summary.rule_hits[finding.rule_id] += 1
            summary.severity_counts[finding.severity.label] += 1
        summary.reports.append(report)

    return summary


__all__ = [
    "ValidationSummary",
    "context_from_truth",
    "validate_dataset",
    "validate_truth_file",
]
