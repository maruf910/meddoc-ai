"""Tests for the validation layer (M4).

The rule engine's contract is small and worth pinning down hard:

* A rule that passes returns ``None``.
* A rule that fails returns a finding -- **never an exception**.
* The worst severity decides the decision.
* The engine is deterministic: same context in, same report out.

Every rule is tested twice: once in isolation (so a failure points at
one rule), and once through the engine (so we know the wiring is right).
"""

from __future__ import annotations

from datetime import date

import pytest

from meddoc.extract.schemas import (
    ExtractedBilledItem,
    ExtractedClaim,
    ExtractedLab,
    ExtractedLabResult,
)
from meddoc.rag.index import CoverageDecision
from meddoc.validate import (
    RuleEngine,
    Severity,
    ValidationContext,
    decide,
    normalize_name,
)
from meddoc.validate.rules import (
    rule_coverage,
    rule_critical_values,
    rule_date_match,
    rule_duplicate_items,
    rule_flag_critical,
    rule_icd10_format,
    rule_icd10_matches_diagnosis,
    rule_patient_match,
    rule_required_fields,
    rule_total_matches_items,
    rule_unsupported_test,
)

# --- fixtures ----------------------------------------------------------------


def make_lab(**overrides) -> ExtractedLab:
    defaults = dict(
        patient="Jean Warren",
        mrn="MRN478998",
        report_date=date(2026, 4, 25),
        provider="Sunrise Family Clinic",
        extractor="test",
        results=[],
    )
    defaults.update(overrides)
    return ExtractedLab(**defaults)


def make_claim(**overrides) -> ExtractedClaim:
    defaults = dict(
        claim_id="C-0001",
        claim_date=date(2026, 4, 25),
        patient="Jean Warren",
        member_id="MEM480047",
        provider="Sunrise Family Clinic",
        diagnosis_text="Type 2 diabetes mellitus",
        icd10_code="E11",
        extractor="test",
        billed_items=[],
        total_amount=None,
    )
    defaults.update(overrides)
    return ExtractedClaim(**defaults)


def make_ctx(**overrides) -> ValidationContext:
    lab = overrides.pop("lab", None) or make_lab()
    claim = overrides.pop("claim", None) or make_claim()
    return ValidationContext(lab=lab, claim=claim, **overrides)


# --- the severity ladder -----------------------------------------------------


def test_decide_approves_with_no_findings() -> None:
    assert decide([]) == "APPROVE"


def test_decide_reviews_on_a_warning() -> None:
    from meddoc.validate import Finding

    assert decide([Finding(rule_id="x", severity=Severity.WARN, message="m")]) == "REVIEW"


def test_decide_rejects_on_a_rejection() -> None:
    from meddoc.validate import Finding

    assert decide([Finding(rule_id="x", severity=Severity.REJECT, message="m")]) == "REJECT"


def test_the_worst_finding_wins_not_the_count() -> None:
    """Ten warnings must not outvote one rejection.

    A weighted score would let trivial findings outvote a policy
    exclusion. That is the behaviour a claims processor must not have.
    """
    from meddoc.validate import Finding

    findings = [Finding(rule_id="x", severity=Severity.WARN, message="m") for _ in range(10)]
    findings.append(Finding(rule_id="y", severity=Severity.REJECT, message="m"))
    assert decide(findings) == "REJECT"


def test_severity_is_ordered() -> None:
    assert Severity.INFO < Severity.WARN < Severity.REJECT


# --- name normalisation ------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Jean Warren", "jean warren"),
        ("jean warren", "jean warren"),
        ("Dr. Jean Warren", "jean warren"),
        ("DR JEAN WARREN", "jean warren"),
        ("Jean  Warren", "jean warren"),
        ("Jean O'Brien-Warren", "jean o brien warren"),
        ("  Jean Warren  ", "jean warren"),
        (None, ""),
        ("", ""),
    ],
)
def test_normalize_name(raw: str | None, expected: str) -> None:
    assert normalize_name(raw) == expected


# --- patient match -----------------------------------------------------------


def test_patient_match_passes_when_the_names_agree() -> None:
    assert rule_patient_match(make_ctx()) is None


def test_patient_match_ignores_a_title_difference() -> None:
    """The same person, written with and without a title, is the same."""
    ctx = make_ctx(lab=make_lab(patient="Dr Jean Warren"))
    assert rule_patient_match(ctx) is None


def test_patient_match_fires_when_the_names_differ() -> None:
    ctx = make_ctx(lab=make_lab(patient="Jean Warren"))
    ctx.claim.patient = "Katherine Cross"
    finding = rule_patient_match(ctx)
    assert finding is not None
    assert finding.rule_id == "patient_name_match"
    assert finding.severity is Severity.WARN


def test_patient_match_is_silent_when_a_name_is_missing() -> None:
    """A missing name is the required-field rule's job, not this one's."""
    ctx = make_ctx(lab=make_lab(patient=None))
    assert rule_patient_match(ctx) is None


# --- date match --------------------------------------------------------------


def test_date_match_passes_on_the_same_day() -> None:
    assert rule_date_match(make_ctx()) is None


def test_date_match_flags_a_lab_dated_after_the_claim() -> None:
    ctx = make_ctx(lab=make_lab(report_date=date(2026, 5, 10)))
    finding = rule_date_match(ctx)
    assert finding is not None
    assert finding.severity is Severity.WARN
    assert finding.detail["days_after"] == 15


def test_date_match_tolerates_a_recent_older_lab() -> None:
    ctx = make_ctx(lab=make_lab(report_date=date(2026, 4, 1)))
    assert rule_date_match(ctx) is None


def test_date_match_flags_a_very_old_lab() -> None:
    ctx = make_ctx(lab=make_lab(report_date=date(2025, 1, 1)))
    finding = rule_date_match(ctx)
    assert finding is not None
    assert "days before" in finding.message


def test_date_match_is_silent_when_a_date_is_missing() -> None:
    ctx = make_ctx(lab=make_lab(report_date=None))
    assert rule_date_match(ctx) is None


# --- required fields ---------------------------------------------------------


def test_required_fields_finds_nothing_on_a_complete_claim() -> None:
    assert rule_required_fields(make_ctx()) == []


@pytest.mark.parametrize("field", ["member_id", "provider", "diagnosis_text"])
def test_required_fields_flags_a_missing_claim_field(field: str) -> None:
    claim = make_claim()
    setattr(claim, field, "")
    findings = rule_required_fields(make_ctx(claim=claim))
    assert any(f.detail.get("field") == field for f in findings)
    assert all(f.severity is Severity.WARN for f in findings)


def test_required_fields_flags_a_missing_lab_field() -> None:
    ctx = make_ctx(lab=make_lab(mrn=None))
    findings = rule_required_fields(ctx)
    assert any(f.detail.get("field") == "mrn" for f in findings)


# --- amount consistency ------------------------------------------------------


def test_total_matches_items_passes_when_they_agree() -> None:
    claim = make_claim(
        billed_items=[
            ExtractedBilledItem(code="LAB-CBC", name="Complete Blood Count", amount=832.26),
            ExtractedBilledItem(code="LAB-UA", name="Urinalysis", amount=618.94),
        ],
        total_amount=1451.20,
    )
    assert rule_total_matches_items(make_ctx(claim=claim)) is None


def test_total_matches_items_fires_on_a_mismatch() -> None:
    claim = make_claim(
        billed_items=[
            ExtractedBilledItem(code="LAB-CBC", name="Complete Blood Count", amount=832.26),
        ],
        total_amount=999.99,
    )
    finding = rule_total_matches_items(make_ctx(claim=claim))
    assert finding is not None
    assert finding.severity is Severity.REJECT
    assert finding.detail["sum_of_items"] == pytest.approx(832.26)


def test_total_matches_items_tolerates_cent_rounding() -> None:
    claim = make_claim(
        billed_items=[
            ExtractedBilledItem(code="A", name="A", amount=0.1),
            ExtractedBilledItem(code="B", name="B", amount=0.2),
        ],
        total_amount=0.3,
    )
    assert rule_total_matches_items(make_ctx(claim=claim)) is None


def test_total_matches_items_is_silent_without_a_total() -> None:
    claim = make_claim(
        billed_items=[ExtractedBilledItem(code="A", name="A", amount=100.0)],
        total_amount=None,
    )
    assert rule_total_matches_items(make_ctx(claim=claim)) is None


def test_total_matches_items_is_silent_when_an_item_amount_is_missing() -> None:
    claim = make_claim(
        billed_items=[ExtractedBilledItem(code="A", name="A", amount=None)],
        total_amount=100.0,
    )
    assert rule_total_matches_items(make_ctx(claim=claim)) is None


# --- duplicates --------------------------------------------------------------


def test_duplicate_items_passes_on_distinct_codes() -> None:
    claim = make_claim(
        billed_items=[
            ExtractedBilledItem(code="LAB-CBC", name="CBC", amount=100.0),
            ExtractedBilledItem(code="LAB-UA", name="UA", amount=200.0),
        ]
    )
    assert rule_duplicate_items(make_ctx(claim=claim)) is None


def test_duplicate_items_fires_on_a_repeat_code() -> None:
    claim = make_claim(
        billed_items=[
            ExtractedBilledItem(code="LAB-CBC", name="CBC", amount=100.0),
            ExtractedBilledItem(code="LAB-CBC", name="CBC", amount=100.0),
        ]
    )
    finding = rule_duplicate_items(make_ctx(claim=claim))
    assert finding is not None
    assert finding.detail["codes"] == ["LAB-CBC"]


# --- critical values ---------------------------------------------------------


def test_critical_values_passes_on_a_normal_result() -> None:
    lab = make_lab(
        results=[ExtractedLabResult(test="Serum Potassium", value="4.2", unit="mmol/L", flag="N")]
    )
    assert rule_critical_values(make_ctx(lab=lab)) == []


def test_critical_values_fires_above_the_policy_bound() -> None:
    lab = make_lab(
        results=[
            ExtractedLabResult(test="Serum Potassium", value="6.5", unit="mmol/L", flag="H")
        ]
    )
    findings = rule_critical_values(make_ctx(lab=lab))
    assert len(findings) == 1
    assert findings[0].severity is Severity.WARN
    assert findings[0].detail["test"] == "Serum Potassium"


def test_critical_values_fires_below_the_policy_bound() -> None:
    lab = make_lab(
        results=[ExtractedLabResult(test="Fasting Glucose", value="35", unit="mg/dL", flag="L")]
    )
    findings = rule_critical_values(make_ctx(lab=lab))
    assert len(findings) == 1


def test_critical_values_ignores_a_test_not_on_the_policy_list() -> None:
    """A ferritin of 900 is odd, not a same-hour emergency."""
    lab = make_lab(
        results=[ExtractedLabResult(test="Serum Ferritin", value="900", unit="ng/mL", flag="H")]
    )
    assert rule_critical_values(make_ctx(lab=lab)) == []


def test_critical_values_ignores_a_qualitative_result() -> None:
    lab = make_lab(
        results=[ExtractedLabResult(test="Urinalysis", value="Negative", unit="", flag="N")]
    )
    assert rule_critical_values(make_ctx(lab=lab)) == []


def test_critical_flag_on_sheet_is_silent_for_a_policy_listed_test() -> None:
    """The policy rule already handled it -- do not double-count."""
    lab = make_lab(
        results=[ExtractedLabResult(test="Serum Potassium", value="7.0", unit="mmol/L", flag="CRIT")]
    )
    assert rule_flag_critical(make_ctx(lab=lab)) == []


def test_critical_flag_on_sheet_fires_for_a_test_the_policy_does_not_list() -> None:
    lab = make_lab(
        results=[ExtractedLabResult(test="Serum Ferritin", value="900", unit="ng/mL", flag="CRIT")]
    )
    findings = rule_flag_critical(make_ctx(lab=lab))
    assert len(findings) == 1


def test_critical_flag_on_sheet_ignores_an_h_flag() -> None:
    lab = make_lab(
        results=[ExtractedLabResult(test="Serum Ferritin", value="900", unit="ng/mL", flag="H")]
    )
    assert rule_flag_critical(make_ctx(lab=lab)) == []


# --- ICD-10 ------------------------------------------------------------------


@pytest.mark.parametrize("code", ["E11", "I10", "J20", "N39", "M54", "F41"])
def test_icd10_format_accepts_valid_codes(code: str) -> None:
    ctx = make_ctx(claim=make_claim(icd10_code=code))
    assert rule_icd10_format(ctx) is None


@pytest.mark.parametrize("code", ["E1", "11E", "XYZ", "E112", "e11a"])
def test_icd10_format_rejects_invalid_codes(code: str) -> None:
    ctx = make_ctx(claim=make_claim(icd10_code=code))
    finding = rule_icd10_format(ctx)
    assert finding is not None
    assert finding.severity is Severity.WARN


def test_an_empty_icd10_code_is_a_missing_field_not_a_malformed_one() -> None:
    """An absent code is the required-field rule's job.

    Flagging "" as a *malformed* code would produce two findings for
    one problem, and would tell the reviewer the code was wrong when
    actually it was never there.
    """
    ctx = make_ctx(claim=make_claim(icd10_code=""))
    assert rule_icd10_format(ctx) is None


def test_icd10_format_is_silent_when_there_is_no_code() -> None:
    ctx = make_ctx(claim=make_claim(icd10_code=None))
    assert rule_icd10_format(ctx) is None


def test_icd10_matches_diagnosis_is_silent_before_the_icd_stage_runs() -> None:
    """M5 has not run, so there is nothing to compare against."""
    ctx = make_ctx(icd10_code=None)
    assert rule_icd10_matches_diagnosis(ctx) is None


def test_icd10_matches_diagnosis_passes_on_a_match() -> None:
    ctx = make_ctx(icd10_code="E11")
    assert rule_icd10_matches_diagnosis(ctx) is None


def test_icd10_matches_diagnosis_fires_on_a_mismatch() -> None:
    ctx = make_ctx(icd10_code="I10")
    finding = rule_icd10_matches_diagnosis(ctx)
    assert finding is not None
    assert finding.detail["classified"] == "I10"


# --- coverage (M6 seam) ------------------------------------------------------


def test_coverage_is_silent_before_the_policy_stage_runs() -> None:
    ctx = make_ctx()
    assert rule_coverage(ctx) == []


def test_coverage_rejects_an_excluded_item() -> None:
    claim = make_claim(
        billed_items=[ExtractedBilledItem(code="PROC-MRI-BRAIN", name="MRI Brain", amount=1200.0)]
    )
    ctx = make_ctx(
        claim=claim,
        coverage_by_item={
            "PROC-MRI-BRAIN": CoverageDecision(
                code="PROC-MRI-BRAIN",
                name="MRI Brain",
                status="excluded",
                citations=["policy_01 / Section 3: ..."],
            )
        },
    )
    findings = rule_coverage(ctx)
    assert len(findings) == 1
    assert findings[0].severity is Severity.REJECT


def test_coverage_carries_the_citation_into_the_finding() -> None:
    """A rejection without a citation is not defensible.

    A reviewer who is told "this claim was rejected" and nothing else
    has to take the system's word for it. The citation is what makes
    the decision checkable.
    """
    claim = make_claim(
        billed_items=[ExtractedBilledItem(code="PROC-MRI-BRAIN", name="MRI Brain", amount=1200.0)]
    )
    ctx = make_ctx(
        claim=claim,
        coverage_by_item={
            "PROC-MRI-BRAIN": CoverageDecision(
                code="PROC-MRI-BRAIN",
                name="MRI Brain",
                status="excluded",
                citations=["policy_01 / Section 3: The following items are not covered..."],
            )
        },
    )
    findings = rule_coverage(ctx)
    assert findings[0].detail["citations"] == [
        "policy_01 / Section 3: The following items are not covered..."
    ]


def test_unsupported_test_is_silent_before_the_policy_stage_runs() -> None:
    assert rule_unsupported_test(make_ctx()) == []


def test_unsupported_test_reviews_an_item_the_policy_does_not_cover() -> None:
    claim = make_claim(
        billed_items=[ExtractedBilledItem(code="LAB-CBC", name="CBC", amount=100.0)]
    )
    ctx = make_ctx(
        claim=claim,
        coverage_by_item={
            "LAB-CBC": CoverageDecision(code="LAB-CBC", name="CBC", status="not_listed")
        },
    )
    findings = rule_unsupported_test(ctx)
    assert len(findings) == 1
    # REVIEW, not REJECT: the policy is silent, and silence is not
    # a prohibition.
    assert findings[0].severity is Severity.WARN


def test_unsupported_test_stays_silent_for_an_explicitly_excluded_item() -> None:
    """An excluded item is handled by ``rule_coverage``, not here.

    The two rules must not both fire on the same item: the tri-state
    decision is what tells them apart.
    """
    claim = make_claim(
        billed_items=[ExtractedBilledItem(code="LAB-CBC", name="CBC", amount=100.0)]
    )
    ctx = make_ctx(
        claim=claim,
        coverage_by_item={
            "LAB-CBC": CoverageDecision(code="LAB-CBC", name="CBC", status="excluded")
        },
    )
    assert rule_unsupported_test(ctx) == []


# --- the engine --------------------------------------------------------------


def test_engine_approves_a_clean_claim() -> None:
    report = RuleEngine().validate(make_ctx())
    assert report.decision == "APPROVE"
    assert report.findings == []


def test_engine_reviews_a_patient_mismatch() -> None:
    claim = make_claim(patient="Katherine Cross")
    report = RuleEngine().validate(make_ctx(claim=claim))
    assert report.decision == "REVIEW"
    assert report.fired("patient_name_match")


def test_engine_rejects_a_total_mismatch() -> None:
    claim = make_claim(
        billed_items=[ExtractedBilledItem(code="A", name="A", amount=100.0)],
        total_amount=500.0,
    )
    report = RuleEngine().validate(make_ctx(claim=claim))
    assert report.decision == "REJECT"


def test_engine_records_the_claim_id_and_the_rules_it_ran() -> None:
    report = RuleEngine().validate(make_ctx())
    assert report.claim_id == "C-0001"
    assert "rule_patient_match" in report.rules_evaluated


def test_engine_is_deterministic() -> None:
    engine = RuleEngine()
    ctx = make_ctx()
    first = engine.validate(ctx)
    second = engine.validate(ctx)
    assert first.decision == second.decision
    assert [f.rule_id for f in first.findings] == [f.rule_id for f in second.findings]


def test_engine_survives_a_rule_that_raises() -> None:
    """One broken rule must not take down the batch."""

    def exploding_rule(ctx: ValidationContext):
        raise RuntimeError("boom")

    engine = RuleEngine(rules=[exploding_rule])
    reports = engine.validate_many([make_ctx(), make_ctx()])
    assert len(reports) == 2
    assert all(r.decision == "REVIEW" for r in reports)
    assert all(r.fired("engine_error") for r in reports)


def test_engine_accepts_a_new_rule_without_editing_the_engine() -> None:
    """The M5/M6 extension point: add a rule, do not fork the engine."""
    from meddoc.validate import Finding

    def always_rejects(ctx: ValidationContext) -> Finding:
        return Finding(rule_id="custom", severity=Severity.REJECT, message="nope")

    engine = RuleEngine()
    engine.add_rule(always_rejects)
    report = engine.validate(make_ctx())
    assert report.decision == "REJECT"
    assert report.fired("custom")


def test_report_summary_is_readable() -> None:
    report = RuleEngine().validate(make_ctx())
    assert "APPROVE" in report.summary()


def test_report_severity_is_info_when_nothing_fired() -> None:
    report = RuleEngine().validate(make_ctx())
    assert report.severity is Severity.INFO


def test_validate_many_returns_one_report_per_context() -> None:
    reports = RuleEngine().validate_many([make_ctx(), make_ctx(), make_ctx()])
    assert len(reports) == 3
