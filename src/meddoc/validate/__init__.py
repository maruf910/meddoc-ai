"""The validation layer.

A deterministic rule engine that adjudicates a claim from the extracted
lab report and claim form.

    extracted documents
            |
            v
    ValidationContext  --(ICD code, coverage map added by M5/M6)
            |
            v
    RuleEngine.validate()  -- rules: required fields, patient match,
            |                   date match, amount total, duplicates,
            |                   critical values, ICD format, coverage
            v
    ValidationReport  -- decision: APPROVE | REVIEW | REJECT
                        + a Finding for every rule that fired

The design in one line: **a failed check is data, not an exception.**
Every rule returns a finding; the engine aggregates; the worst severity
decides the claim.

Adding a rule (M5, M6) means appending to the ruleset, not editing the
engine:

    engine = RuleEngine()
    engine.add_rule(my_new_rule)
"""

from meddoc.validate.engine import Rule, RuleEngine
from meddoc.validate.rules import (
    normalize_name,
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
    Decision,
    Finding,
    Severity,
    ValidationContext,
    ValidationReport,
    decide,
)

__all__ = [
    "Decision",
    "Finding",
    "Rule",
    "RuleEngine",
    "Severity",
    "ValidationContext",
    "ValidationReport",
    "decide",
    "normalize_name",
    "rule_coverage",
    "rule_critical_values",
    "rule_date_match",
    "rule_duplicate_items",
    "rule_flag_critical",
    "rule_icd10_format",
    "rule_icd10_matches_diagnosis",
    "rule_patient_match",
    "rule_required_fields",
    "rule_total_matches_items",
    "rule_unsupported_test",
]
