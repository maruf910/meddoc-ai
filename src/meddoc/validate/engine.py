"""The rule engine.

Runs a list of rules over a :class:`ValidationContext` and produces a
:class:`ValidationReport`.

The engine is intentionally trivial. All the intelligence lives in the
rules; the engine's only jobs are to *run* them and to *aggregate* the
results. This is the "open/closed principle" applied to a ruleset: adding
a rule (M5, M6) means appending to a list, never editing the engine.

Rule signatures
---------------
A rule is a callable taking a context and returning either:

* ``None`` -- the rule passed,
* a :class:`Finding` -- one violation,
* a ``list[Finding]`` -- zero or more violations.

All three shapes are supported because some checks are inherently
one-to-one (a patient-name comparison) and some are inherently
one-to-many (scan every lab result for critical values). Supporting both
means rule authors never have to wrap a single finding in a list.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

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
from meddoc.validate.schemas import (
    Finding,
    Severity,
    ValidationContext,
    ValidationReport,
    decide,
)

Rule = Callable[[ValidationContext], "Finding | list[Finding] | None"]


def _default_rules() -> list[Rule]:
    """The ruleset as it stands.

    Order matters for the *report* (findings are listed in rule order),
    but not for the decision -- the decision comes from the worst
    severity, which is order-independent.
    """
    return [
        rule_required_fields,
        rule_patient_match,
        rule_date_match,
        rule_icd10_format,
        rule_total_matches_items,
        rule_duplicate_items,
        rule_critical_values,
        rule_flag_critical,
        rule_icd10_matches_diagnosis,
        rule_coverage,
        rule_unsupported_test,
    ]


class RuleEngine:
    """Runs a ruleset over claims.

    Example
    -------
    >>> from meddoc.extract.schemas import ExtractedClaim, ExtractedLab
    >>> ctx = ValidationContext(lab=ExtractedLab(), claim=ExtractedClaim())
    >>> report = RuleEngine().validate(ctx)
    >>> report.decision
    'REVIEW'
    """

    def __init__(self, rules: Sequence[Rule] | None = None) -> None:
        self.rules: list[Rule] = list(rules) if rules is not None else _default_rules()

    def add_rule(self, rule: Rule) -> None:
        """Append a rule. This is the M5/M6 extension point."""
        self.rules.append(rule)

    def validate(self, ctx: ValidationContext) -> ValidationReport:
        """Run every rule and aggregate the findings."""
        findings: list[Finding] = []
        evaluated: list[str] = []

        for rule in self.rules:
            evaluated.append(getattr(rule, "__name__", rule.__class__.__name__))
            result = rule(ctx)
            if result is None:
                continue
            if isinstance(result, Finding):
                findings.append(result)
            elif isinstance(result, (list, tuple)):
                findings.extend(f for f in result if isinstance(f, Finding))

        return ValidationReport(
            claim_id=ctx.claim.claim_id,
            decision=decide(findings),
            findings=findings,
            rules_evaluated=evaluated,
        )

    def validate_many(
        self, contexts: Iterable[ValidationContext]
    ) -> list[ValidationReport]:
        """Run the engine over a batch.

        The batch API exists because batch adjudication is the real
        workload: a claims processor handles thousands of claims per
        night, and the per-item error isolation matters more than
        throughput here. One rule raising on one claim must not take
        down the batch.
        """
        reports: list[ValidationReport] = []
        for ctx in contexts:
            try:
                reports.append(self.validate(ctx))
            except Exception as exc:  # noqa: BLE001
                # A rule that raises is a bug, not a business outcome.
                # We fail that one claim to REVIEW and keep going, so a
                # single bad document cannot stall the batch.
                reports.append(
                    ValidationReport(
                        claim_id=ctx.claim.claim_id,
                        decision="REVIEW",
                        findings=[
                            Finding(
                                rule_id="engine_error",
                                severity=Severity.WARN,
                                subject="claim",
                                message=f"Validation failed with an internal error: {exc}",
                            )
                        ],
                    )
                )
        return reports


__all__ = ["Rule", "RuleEngine"]
