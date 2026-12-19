"""The decision engine.

This is the layer that turns findings into an outcome a claims
processor can act on, and -- just as importantly -- into an outcome
they can *explain*.

The decision itself is not computed here. The rule engine already
produced it: the worst finding wins, and that aggregation happened in
:func:`meddoc.validate.schemas.decide`. This module's job is
everything around that:

* **Combine the stages.** The pipeline runs OCR, extraction, ICD
  classification, policy lookup and validation; this module decides
  what the *combination* means. In particular it applies the rules
  that only exist at the pipeline level -- the ones that need to see
  two or more stages at once.
* **Route to a human.** When the pipeline is unsure, the decision is
  REVIEW and the reason has to be actionable. "Please review" is not
  a queue item; "please review because the ICD code was ambiguous
  between E11 and I10" is.
* **Assemble the explanation.** The reviewer sees the findings, the
  citations, the OCR confidence and the evidence boxes -- everything
  needed to check the decision without re-running the pipeline.

Why a separate module
---------------------
Because the two decisions are different kinds of thing. The *rule*
engine answers "does this claim violate policy?"; the *decision*
engine answers "what should we do with this claim, and why?" The
second is a business decision, and business decisions carry
escalation thresholds, cost tracking and audit trails -- none of
which belong in a pure ruleset.

Determinism
-----------
The engine holds no mutable state between claims and performs no I/O.
Same inputs, same output, always. That is what makes the M8
evaluation meaningful: a difference in the numbers is a difference in
the pipeline, not a difference in the order things happened to run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from meddoc.validate.schemas import (
    Decision,
    Finding,
    Severity,
    ValidationReport,
)

# --- escalation thresholds ---------------------------------------------------
#
# These are the numbers a business would argue about in a meeting, so
# they live in one place and are named rather than inlined.

# An ICD prediction below this confidence is not safe to act on. The
# code drives the policy lookup, so a wrong code means the wrong
# schedule -- which means a wrong coverage decision, not just a wrong
# label.
ICD_MIN_CONFIDENCE = 0.60

# The gap to the runner-up code must be at least this. Two codes at
# 45%/44% means the model is confident in neither.
ICD_MIN_MARGIN = 0.25

# Below this mean OCR confidence we do not trust the extracted fields
# enough to make a decision on them at all. This is the pipeline's
# "the scan was too bad" detector.
OCR_MIN_CONFIDENCE = 0.55

# If this many fields could not be read, the claim goes to review
# regardless of what the rules found.
MAX_MISSING_FIELDS = 2


@dataclass
class StageTiming:
    """How long each stage took, and what it cost."""

    ocr_ms: float = 0.0
    extract_ms: float = 0.0
    icd_ms: float = 0.0
    policy_ms: float = 0.0
    validate_ms: float = 0.0
    total_ms: float = 0.0
    cost_usd: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ocr_ms": round(self.ocr_ms, 2),
            "extract_ms": round(self.extract_ms, 2),
            "icd_ms": round(self.icd_ms, 2),
            "policy_ms": round(self.policy_ms, 2),
            "validate_ms": round(self.validate_ms, 2),
            "total_ms": round(self.total_ms, 2),
            "cost_usd": round(self.cost_usd, 6),
        }


@dataclass
class DecisionResult:
    """The outcome for one claim, with everything needed to explain it.

    ``decision`` is the final answer. ``findings`` is why. The two are
    kept together in one object so that a decision can never be
    displayed without its reasoning -- the UI and the API both read
    this same structure.
    """

    claim_id: str | None = None
    decision: Decision = "APPROVE"
    findings: list[Finding] = field(default_factory=list)
    # The ICD code the pipeline settled on, and how sure it was.
    icd10_code: str | None = None
    icd10_confidence: float | None = None
    icd10_margin: float | None = None
    icd10_alternatives: list[tuple[str, float]] = field(default_factory=list)
    # Mean OCR confidence across both documents.
    ocr_confidence: float | None = None
    # Which extractor produced the fields.
    extractor: str = "unknown"
    # Everything a human needs to act, in one place.
    reason: str = ""
    citations: list[str] = field(default_factory=list)
    timing: StageTiming = field(default_factory=StageTiming)
    # The raw validation report, kept for the API and the audit trail.
    report: ValidationReport | None = None
    # Stage errors that did not stop the pipeline.
    warnings: list[str] = field(default_factory=list)

    @property
    def severity(self) -> Severity:
        if not self.findings:
            return Severity.INFO
        return max(f.severity for f in self.findings)

    @property
    def needs_review(self) -> bool:
        return self.decision == "REVIEW"

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "decision": self.decision,
            "severity": self.severity.label,
            "reason": self.reason,
            "extractor": self.extractor,
            "icd10_code": self.icd10_code,
            "icd10_confidence": self.icd10_confidence,
            "icd10_margin": self.icd10_margin,
            "icd10_alternatives": [
                (code, round(prob, 4)) for code, prob in self.icd10_alternatives
            ],
            "ocr_confidence": self.ocr_confidence,
            "findings": [f.to_dict() for f in self.findings],
            "citations": self.citations,
            "warnings": self.warnings,
            "timing": self.timing.to_dict(),
        }


class DecisionEngine:
    """Turns a validation report plus stage signals into a decision.

    The rule engine has already decided. This engine can *raise* a
    decision to REVIEW -- it can never lower one. That asymmetry is
    deliberate and is the safety property of the whole system: no
    amount of pipeline metadata can turn a policy rejection into an
    approval.
    """

    def decide(
        self,
        report: ValidationReport,
        *,
        icd10_code: str | None = None,
        icd10_confidence: float | None = None,
        icd10_margin: float | None = None,
        icd10_alternatives: list[tuple[str, float]] | None = None,
        ocr_confidence: float | None = None,
        extractor: str = "unknown",
        timing: StageTiming | None = None,
        warnings: list[str] | None = None,
    ) -> DecisionResult:
        """Produce the final decision and its explanation.

        The escalation ladder, in order:

        1. The rule engine's decision stands.
        2. If the ICD code is missing or not confident, REVIEW.
        3. If the OCR was too poor to trust, REVIEW.
        4. If too many fields were unreadable, REVIEW.

        Each step can only *raise* REVIEW. None of them can rescue a
        REJECT.
        """
        findings = list(report.findings)
        decision = report.decision
        reasons: list[str] = []

        # --- ICD confidence ------------------------------------------------
        # The code selects the policy schedule, so an unconfident code
        # means an unreliable coverage decision downstream. We cannot
        # tell from here whether the coverage answer was right, so we
        # escalate rather than guess.
        if icd10_code is None:
            decision = _raise_to_review(decision)
            reasons.append("No ICD-10 code could be assigned.")
        elif icd10_confidence is not None and icd10_confidence < ICD_MIN_CONFIDENCE:
            decision = _raise_to_review(decision)
            reasons.append(
                f"ICD-10 code {icd10_code} was only {icd10_confidence:.0%} confident, "
                f"below the {ICD_MIN_CONFIDENCE:.0%} threshold."
            )
        elif icd10_margin is not None and icd10_margin < ICD_MIN_MARGIN:
            decision = _raise_to_review(decision)
            alternatives = ", ".join(
                f"{code} ({prob:.0%})" for code, prob in (icd10_alternatives or [])[:2]
            )
            reasons.append(
                f"ICD-10 code {icd10_code} is not clearly ahead of the runner-up"
                + (f" ({alternatives})." if alternatives else ".")
            )

        # --- OCR quality ---------------------------------------------------
        if ocr_confidence is not None and ocr_confidence < OCR_MIN_CONFIDENCE:
            decision = _raise_to_review(decision)
            reasons.append(
                f"Mean OCR confidence was {ocr_confidence:.0%}, below the "
                f"{OCR_MIN_CONFIDENCE:.0%} threshold; the scan was too degraded to trust."
            )

        # --- missing fields ------------------------------------------------
        missing = _count_missing(report)
        if missing > MAX_MISSING_FIELDS:
            decision = _raise_to_review(decision)
            reasons.append(f"{missing} required fields could not be read from the documents.")

        # --- assemble the explanation ---------------------------------------
        if not reasons:
            if decision == "APPROVE":
                reasons.append("No policy violation found.")
            else:
                reasons.append(_summarise_findings(findings))

        citations = _collect_citations(findings)

        return DecisionResult(
            claim_id=report.claim_id,
            decision=decision,
            findings=findings,
            icd10_code=icd10_code,
            icd10_confidence=icd10_confidence,
            icd10_margin=icd10_margin,
            icd10_alternatives=list(icd10_alternatives or []),
            ocr_confidence=ocr_confidence,
            extractor=extractor,
            reason=" ".join(reasons),
            citations=citations,
            timing=timing or StageTiming(),
            report=report,
            warnings=list(warnings or []),
        )


def _raise_to_review(decision: Decision) -> Decision:
    """Escalate to REVIEW, never de-escalate.

    A REJECT is a policy decision. Nothing in this module -- not a
    high OCR confidence, not a confident ICD code -- is allowed to
    turn it into an APPROVE.
    """
    if decision == "REJECT":
        return "REJECT"
    return "REVIEW"


def _count_missing(report: ValidationReport) -> int:
    """How many required fields the rules found missing."""
    for finding in report.findings:
        if finding.rule_id == "required_field":
            return len(report.fired("required_field"))
    return 0


def _summarise_findings(findings: list[Finding]) -> str:
    """One sentence naming the findings that drove the decision."""
    if not findings:
        return "No policy violation found."
    worst = max(f.severity for f in findings)
    drivers = [f for f in findings if f.severity is worst]
    parts = [f.message for f in drivers[:3]]
    if len(drivers) > 3:
        parts.append(f"(and {len(drivers) - 3} more)")
    return " ".join(parts)


def _collect_citations(findings: list[Finding]) -> list[str]:
    """Every policy citation attached to any finding, deduplicated.

    Citations are gathered from the findings rather than re-derived,
    so the explanation can only ever cite what the decision actually
    relied on.
    """
    seen: list[str] = []
    for finding in findings:
        for citation in finding.detail.get("citations", []) or []:
            if citation not in seen:
                seen.append(citation)
    return seen


__all__ = [
    "DecisionEngine",
    "DecisionResult",
    "ICD_MIN_CONFIDENCE",
    "ICD_MIN_MARGIN",
    "MAX_MISSING_FIELDS",
    "OCR_MIN_CONFIDENCE",
    "StageTiming",
]
