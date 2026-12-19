"""Tests for the M7 decision engine.

The rule engine has already decided; the decision engine can only
*raise* a decision to REVIEW. That asymmetry is the safety property of
the whole system, so it gets the hardest tests here:

* no stage signal can turn a REJECT into an APPROVE;
* a missing or unconfident ICD code escalates;
* too many unreadable fields escalate;
* the reason string says *why*, not just "please review".
"""

from __future__ import annotations

from meddoc.decision.engine import (
    ICD_MIN_CONFIDENCE,
    ICD_MIN_MARGIN,
    MAX_MISSING_FIELDS,
    OCR_MIN_CONFIDENCE,
    DecisionEngine,
    StageTiming,
)
from meddoc.validate.schemas import Finding, Severity, ValidationReport

# --- helpers -----------------------------------------------------------------


def report(
    decision: str = "APPROVE",
    findings: list[Finding] | None = None,
    claim_id: str | None = "C-0001",
) -> ValidationReport:
    return ValidationReport(claim_id=claim_id, decision=decision, findings=findings or [])


def warn(rule_id: str = "some_rule", message: str = "m") -> Finding:
    return Finding(rule_id=rule_id, severity=Severity.WARN, message=message)


def reject(rule_id: str = "some_rule", message: str = "m") -> Finding:
    return Finding(rule_id=rule_id, severity=Severity.REJECT, message=message)


# --- the escalation ladder ---------------------------------------------------


def test_an_approve_with_a_confident_code_stays_approved() -> None:
    engine = DecisionEngine()
    result = engine.decide(
        report(),
        icd10_code="E11",
        icd10_confidence=0.9,
        icd10_margin=0.6,
        ocr_confidence=0.85,
    )
    assert result.decision == "APPROVE"
    assert result.reason == "No policy violation found."


def test_a_missing_icd_code_escalates_to_review() -> None:
    engine = DecisionEngine()
    result = engine.decide(report(), icd10_code=None)
    assert result.decision == "REVIEW"
    assert "No ICD-10 code could be assigned." in result.reason


def test_an_unconfident_icd_code_escalates_to_review() -> None:
    engine = DecisionEngine()
    result = engine.decide(
        report(),
        icd10_code="E11",
        icd10_confidence=ICD_MIN_CONFIDENCE - 0.10,
        icd10_margin=0.9,
    )
    assert result.decision == "REVIEW"
    assert "confident" in result.reason


def test_a_small_icd_margin_escalates_to_review() -> None:
    """A confident code with a near-tied runner-up is not safe to auto-code."""
    engine = DecisionEngine()
    result = engine.decide(
        report(),
        icd10_code="E11",
        icd10_confidence=0.95,
        icd10_margin=ICD_MIN_MARGIN - 0.10,
        icd10_alternatives=[("I10", 0.80)],
    )
    assert result.decision == "REVIEW"
    assert "runner-up" in result.reason
    assert "I10" in result.reason


def test_low_ocr_confidence_escalates_to_review() -> None:
    engine = DecisionEngine()
    result = engine.decide(
        report(),
        icd10_code="E11",
        icd10_confidence=0.9,
        icd10_margin=0.6,
        ocr_confidence=OCR_MIN_CONFIDENCE - 0.10,
    )
    assert result.decision == "REVIEW"
    assert "OCR confidence" in result.reason


def test_too_many_missing_fields_escalate_to_review() -> None:
    engine = DecisionEngine()
    findings = [
        warn("required_field", f"Required field {i!r} is missing")
        for i in range(MAX_MISSING_FIELDS + 1)
    ]
    result = engine.decide(
        report(decision="REVIEW", findings=findings),
        icd10_code="E11",
        icd10_confidence=0.9,
        icd10_margin=0.6,
    )
    assert result.decision == "REVIEW"
    assert "could not be read" in result.reason


def test_the_escalation_ladder_never_rescues_a_reject() -> None:
    """The safety property: nothing in the engine turns REJECT into APPROVE.

    A high OCR confidence, a confident ICD code and zero missing fields
    are all present -- and the REJECT must still stand.
    """
    engine = DecisionEngine()
    result = engine.decide(
        report(decision="REJECT", findings=[reject("coverage_exclusion")]),
        icd10_code="E11",
        icd10_confidence=0.99,
        icd10_margin=0.9,
        ocr_confidence=0.99,
    )
    assert result.decision == "REJECT"


def test_a_reject_stays_reject_when_the_ladder_also_escalates() -> None:
    engine = DecisionEngine()
    result = engine.decide(
        report(decision="REJECT", findings=[reject("coverage_exclusion")]),
        icd10_code=None,
    )
    assert result.decision == "REJECT"


def test_review_stays_review_when_the_ladder_escalates() -> None:
    engine = DecisionEngine()
    result = engine.decide(
        report(decision="REVIEW", findings=[warn("required_field")]),
        icd10_code=None,
    )
    assert result.decision == "REVIEW"


# --- the explanation ---------------------------------------------------------


def test_the_reason_names_the_worst_findings() -> None:
    engine = DecisionEngine()
    result = engine.decide(
        report(decision="REJECT", findings=[reject("coverage_exclusion", "MRI is excluded")]),
        icd10_code="E11",
        icd10_confidence=0.9,
        icd10_margin=0.6,
    )
    assert "MRI is excluded" in result.reason


def test_citations_are_collected_from_findings() -> None:
    finding = Finding(
        rule_id="coverage_exclusion",
        severity=Severity.REJECT,
        message="m",
        detail={"citations": ["policy_01 / Section 3: ..."]},
    )
    engine = DecisionEngine()
    result = engine.decide(
        report(decision="REJECT", findings=[finding]),
        icd10_code="E11",
        icd10_confidence=0.9,
        icd10_margin=0.6,
    )
    assert result.citations == ["policy_01 / Section 3: ..."]


def test_citations_are_deduplicated() -> None:
    def finding(citation: str) -> Finding:
        return Finding(
            rule_id="coverage_exclusion",
            severity=Severity.REJECT,
            message="m",
            detail={"citations": [citation]},
        )

    engine = DecisionEngine()
    result = engine.decide(
        report(
            decision="REJECT",
            findings=[finding("cite-a"), finding("cite-a"), finding("cite-b")],
        ),
        icd10_code="E11",
        icd10_confidence=0.9,
        icd10_margin=0.6,
    )
    assert result.citations == ["cite-a", "cite-b"]


def test_the_decision_result_carries_the_stage_metadata() -> None:
    timing = StageTiming(ocr_ms=12.0, total_ms=20.0)
    engine = DecisionEngine()
    result = engine.decide(
        report(),
        icd10_code="E11",
        icd10_confidence=0.9,
        icd10_margin=0.6,
        ocr_confidence=0.8,
        extractor="regex",
        timing=timing,
        warnings=["something odd happened"],
    )
    assert result.extractor == "regex"
    assert result.timing.ocr_ms == 12.0
    assert result.warnings == ["something odd happened"]
    assert result.to_dict()["decision"] == "APPROVE"
