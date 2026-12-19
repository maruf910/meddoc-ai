"""Schemas for the validation layer.

The rule engine's output contract: a :class:`Finding` per violated rule,
a :class:`ValidationReport` per claim.

Why findings and not exceptions
-------------------------------
In a claims system, a failed check is **data**, not an error. The pipeline
must be able to adjudicate 10,000 claims in a batch, of which 8% fail a
rule, and still produce a decision for every single one. If a failed rule
raised an exception, the batch job would need a per-item try/except and
the "why was this claim rejected?" question would need a stack trace.

So: every rule returns a :class:`Finding` (or ``None``), the engine
collects them, and the report answers "what is wrong, how bad is it,
and what do we do about it".
"""

from __future__ import annotations

from datetime import date
from enum import IntEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

from meddoc.extract.schemas import ExtractedClaim, ExtractedLab
from meddoc.rag.index import CoverageDecision


class Severity(IntEnum):
    """How bad a finding is.

    Ordered so that ``max()`` over a list of severities gives the most
    severe finding. That is the whole aggregation rule: the worst
    finding decides the claim.

    * ``INFO``  -- noted, does not affect the decision.
    * ``WARN``  -- suspicious but recoverable; a human should look.
    * ``REJECT`` -- the claim violates policy and must not be paid.
    """

    INFO = 10
    WARN = 20
    REJECT = 30

    @property
    def label(self) -> str:
        return self.name


Decision = Literal["APPROVE", "REVIEW", "REJECT"]


class Finding(BaseModel):
    """One violated rule.

    ``rule_id`` is a stable identifier (``patient_name_match``) rather
    than a message, so that the evaluation harness can measure *which
    rules* fire -- not just that "something failed". The ruleset is
    the product here; the messages are only its documentation.
    """

    rule_id: str
    severity: Severity
    message: str
    # Which document the finding is about: "lab", "claim", or "both".
    subject: str = "claim"
    # Structured detail, so the UI can render a diff or a highlight
    # instead of only a sentence.
    detail: dict[str, Any] = Field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "severity": self.severity.label,
            "message": self.message,
            "subject": self.subject,
            "detail": self.detail,
        }


class ValidationContext(BaseModel):
    """Everything the rules get to look at.

    The context is deliberately *flat* and *complete*: a rule must be
    able to answer its question from the context alone, with no I/O and
    no hidden state. That is what makes rules unit-testable in
    isolation and what makes them reusable across the batch pipeline
    and the API.

    ``icd10_code`` and ``coverage_by_item`` are populated by M5 (ICD
    classification) and M6 (policy RAG). They are ``None``/empty here so
    the rules that depend on them can *degrade gracefully*: a rule that
    needs an ICD code simply does not fire until one is supplied, rather
    than failing the whole validation.
    """

    lab: ExtractedLab
    claim: ExtractedClaim
    icd10_code: str | None = None
    icd10_confidence: float | None = None
    # Item code -> the policy's coverage decision for that item.
    #
    # The value is a :class:`CoverageDecision`, which is **tri-state**:
    # "covered", "excluded", or "not_listed". A plain boolean could
    # not express the third case, and the third case is exactly what
    # Policy Section 5 is about -- an item the policy does not name
    # is neither covered nor excluded, and goes to a reviewer rather
    # than being rejected.
    #
    # Each decision carries the policy citation that produced it, so
    # a finding can say *which sentence* rejected the claim.
    coverage_by_item: dict[str, CoverageDecision] = Field(default_factory=dict)
    # Free-form notes from upstream stages.
    notes: list[str] = Field(default_factory=list)


class ValidationReport(BaseModel):
    """The result of running the ruleset over one claim."""

    claim_id: str | None = None
    decision: Decision = "APPROVE"
    findings: list[Finding] = Field(default_factory=list)
    # Per-rule outcome, including rules that passed. Useful for
    # debugging ("did the ICD rule even run?") and for coverage stats.
    rules_evaluated: list[str] = Field(default_factory=list)

    @property
    def severity(self) -> Severity:
        """The most severe finding, or INFO when nothing fired."""
        if not self.findings:
            return Severity.INFO
        return max(f.severity for f in self.findings)

    def fired(self, rule_id: str) -> list[Finding]:
        """All findings for one rule id."""
        return [f for f in self.findings if f.rule_id == rule_id]

    def has_severity(self, severity: Severity) -> bool:
        return any(f.severity is severity for f in self.findings)

    def summary(self) -> str:
        """A one-line human summary, used in logs and the CLI."""
        if not self.findings:
            return f"{self.claim_id or 'claim'}: APPROVE (no findings)"
        parts = [f"{f.rule_id}[{f.severity.label}]" for f in self.findings]
        return f"{self.claim_id or 'claim'}: {self.decision} ({', '.join(parts)})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "decision": self.decision,
            "severity": self.severity.label,
            "findings": [f.to_dict() for f in self.findings],
            "rules_evaluated": self.rules_evaluated,
        }


def decide(findings: list[Finding]) -> Decision:
    """Map findings to a decision.

    The rule is one line: the worst finding wins.

    ``REJECT`` if any finding rejects, ``REVIEW`` if any finding warns,
    otherwise ``APPROVE``.

    This is deliberately *not* a weighted score. A weighted score lets a
    pile of trivial INFO findings outvote one policy exclusion, which is
    exactly the behaviour a claims processor must not have.
    """
    worst = max((f.severity for f in findings), default=Severity.INFO)
    if worst >= Severity.REJECT:
        return "REJECT"
    if worst >= Severity.WARN:
        return "REVIEW"
    return "APPROVE"


__all__ = [
    "Decision",
    "Finding",
    "Severity",
    "ValidationContext",
    "ValidationReport",
    "decide",
    "date",
]
