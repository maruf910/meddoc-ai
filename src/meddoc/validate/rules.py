"""The rule set.

Each rule is a plain function that takes a :class:`ValidationContext` and
returns a :class:`Finding` or ``None``. That signature is the whole
contract, and it buys three things:

1. **Testability.** A rule is testable with a two-line context literal.
   No engine, no fixtures, no I/O.
2. **Composition.** M5 (ICD classification) and M6 (policy RAG) add rules
   to the same list. They do not modify the engine.
3. **Determinism.** Same context in, same findings out. Always. That is
   what lets the evaluation harness measure the ruleset as a system.

Rule ids are stable and are the unit of measurement. If a rule id changes
name, the eval history breaks -- so they are treated as part of the public
API of this project.
"""

from __future__ import annotations

import re

from meddoc.datagen.catalog import CRITICAL_RULES_BY_TEST
from meddoc.validate.schemas import Finding, Severity, ValidationContext

# --- name normalisation ------------------------------------------------------

# Titles and honorifics appear inconsistently between a lab sheet and a
# claim form ("Dr Katherine Cross" vs "Katherine Cross"). Strip them
# before comparing names.
_TITLES = re.compile(
    r"\b(?:dr|mr|mrs|ms|miss|prof|professor|sr)\b\.?", re.IGNORECASE
)
_NON_ALNUM = re.compile(r"[^a-z]+")


def normalize_name(name: str | None) -> str:
    """Normalise a person's name for comparison.

    Lowercase, drop titles, drop punctuation, collapse whitespace. The
    result is compared for *equality*, not similarity, because a name
    mismatch is a hard signal -- but the normalisation is generous about
    formatting and strict about identity.
    """
    if not name:
        return ""
    without_titles = _TITLES.sub(" ", name)
    cleaned = _NON_ALNUM.sub(" ", without_titles.lower())
    return " ".join(cleaned.split())


def _parse_number(value: str | None) -> float | None:
    """Parse a numeric string from an extracted lab value."""
    if value is None:
        return None
    text = str(value).strip().replace(",", "")
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


# --- cross-document rules (the "cross-check" the spec asks for) --------------


def rule_patient_match(ctx: ValidationContext) -> Finding | None:
    """The lab report and the claim form must name the same member.

    This is the classic cross-document join failure. It is a WARN, not a
    REJECT: a genuine OCR error on one of the two names produces exactly
    the same evidence as a real member mismatch, and we cannot tell them
    apart from the text alone. A human decides.
    """
    lab_name = normalize_name(ctx.lab.patient)
    claim_name = normalize_name(ctx.claim.patient)
    if not lab_name or not claim_name:
        return None
    if lab_name == claim_name:
        return None
    return Finding(
        rule_id="patient_name_match",
        severity=Severity.WARN,
        subject="both",
        message=(
            f"Patient name differs between documents: "
            f"lab report says {ctx.lab.patient!r}, claim form says {ctx.claim.patient!r}"
        ),
        detail={
            "lab_patient": ctx.lab.patient,
            "claim_patient": ctx.claim.patient,
        },
    )


def rule_date_match(ctx: ValidationContext) -> Finding | None:
    """The lab report and the claim must refer to the same date of service.

    Policy Section 1 is explicit: "A claim form and the corresponding
    laboratory report must refer to the same member and the same date of
    service. Claims that fail these checks are referred for manual
    review."

    Note the severity is WARN for **both** directions. A lab dated after
    the claim looks impossible, but in practice it is the classic OCR
    date misread -- "06/04" read as June 4 when it was April 6 -- and
    a rule that auto-rejects on that signal would reject legitimate
    claims. The policy says review, so the rule says review.

    A lab report *older* than the claim is normal (you may bill for
    last month's bloodwork), so only a large gap is flagged.
    """
    claim_date = ctx.claim.claim_date
    report_date = ctx.lab.report_date
    if claim_date is None or report_date is None:
        return None

    if report_date > claim_date:
        return Finding(
            rule_id="date_consistency",
            severity=Severity.WARN,
            subject="both",
            message=(
                f"Lab report date {report_date.isoformat()} is after the claim date "
                f"{claim_date.isoformat()}"
            ),
            detail={
                "lab_report_date": report_date.isoformat(),
                "claim_date": claim_date.isoformat(),
                "days_after": (report_date - claim_date).days,
            },
        )

    gap = (claim_date - report_date).days
    if gap > DATE_TOLERANCE_DAYS:
        return Finding(
            rule_id="date_consistency",
            severity=Severity.WARN,
            subject="both",
            message=(
                f"Lab report date {report_date.isoformat()} is {gap} days before the claim date "
                f"{claim_date.isoformat()} (tolerance {DATE_TOLERANCE_DAYS} days)"
            ),
            detail={
                "lab_report_date": report_date.isoformat(),
                "claim_date": claim_date.isoformat(),
                "days_before": gap,
            },
        )
    return None


# Days between the lab report and the claim date that still look normal.
DATE_TOLERANCE_DAYS = 30


def rule_required_fields(ctx: ValidationContext) -> list[Finding]:
    """Every field the policy requires must be present.

    Policy Section 1: a claim must state the member identifier, the
    treating provider, the date of service and a primary diagnosis.

    Missing fields are a REVIEW, not a REJECT: an unreadable field is
    usually an OCR problem, and the right outcome is "a human looks at
    the scan again", not "we refuse to pay".
    """
    findings: list[Finding] = []
    required = [
        ("member_id", ctx.claim.member_id),
        ("provider", ctx.claim.provider),
        ("claim_date", ctx.claim.claim_date),
        ("diagnosis_text", ctx.claim.diagnosis_text),
        ("patient", ctx.claim.patient),
        ("mrn", ctx.lab.mrn),
    ]
    for name, value in required:
        if value is None or (isinstance(value, str) and not value.strip()):
            findings.append(
                Finding(
                    rule_id="required_field",
                    severity=Severity.WARN,
                    subject="claim" if name in {"member_id", "provider", "diagnosis_text"} else "lab",
                    message=f"Required field {name!r} is missing",
                    detail={"field": name},
                )
            )
    return findings


# --- claim arithmetic rules ---------------------------------------------------


def rule_total_matches_items(ctx: ValidationContext) -> Finding | None:
    """The declared total must equal the sum of the billed items.

    A mismatch is a REJECT. Over-declaring is fraud; under-declaring is
    also wrong, but we cannot tell which side the error is on, so we
    reject and let a human read the form.

    We allow a small absolute tolerance for float rounding on the
    printed page (the form prints two decimals).
    """
    total = ctx.claim.total_amount
    items = ctx.claim.billed_items
    if total is None or not items:
        return None

    amounts = [item.amount for item in items if item.amount is not None]
    if len(amounts) != len(items):
        # Some item has no readable amount; we cannot compute a sum.
        return None

    expected = round(sum(amounts), 2)
    if abs(expected - total) <= AMOUNT_TOLERANCE:
        return None

    return Finding(
        rule_id="total_amount_consistency",
        severity=Severity.REJECT,
        subject="claim",
        message=(
            f"Declared total {total:.2f} does not match the sum of billed items "
            f"{expected:.2f} (difference {total - expected:+.2f})"
        ),
        detail={
            "declared_total": total,
            "sum_of_items": expected,
            "difference": round(total - expected, 2),
            "n_items": len(items),
        },
    )


# Two-decimal currency rounding on a printed form.
AMOUNT_TOLERANCE = 0.01


def rule_duplicate_items(ctx: ValidationContext) -> Finding | None:
    """The same investigation must not be billed twice on one claim.

    Duplicates are the single most common billing error and are almost
    always a form-filling accident. It is a WARN rather than a REJECT
    because a legitimate repeat test is possible (a repeat within the
    same day), and the policy's Section 2 only says repeats need
    medical justification -- which we cannot verify from the claim alone.
    """
    seen: dict[str, int] = {}
    for item in ctx.claim.billed_items:
        key = item.code.strip().upper()
        if not key:
            continue
        seen[key] = seen.get(key, 0) + 1

    duplicates = sorted(code for code, count in seen.items() if count > 1)
    if not duplicates:
        return None
    return Finding(
        rule_id="duplicate_billed_item",
        severity=Severity.WARN,
        subject="claim",
        message=f"Duplicate billed item(s): {', '.join(duplicates)}",
        detail={"codes": duplicates},
    )


# --- clinical rules -----------------------------------------------------------


def rule_critical_values(ctx: ValidationContext) -> list[Finding]:
    """A lab value in the critical range must go to a medical reviewer.

    Policy Section 4: critical results are "held for medical review
    before processing and are never auto-approved or auto-rejected".

    Note this is a **WARN**, i.e. REVIEW. It is deliberately *not* a
    REJECT: a critical potassium is a clinical emergency to be
    communicated, not a reason to refuse payment for the blood test
    that found it. The policy is explicit about this, and getting it
    backwards would be both wrong and dangerous.
    """
    findings: list[Finding] = []
    for result in ctx.lab.results:
        rule = CRITICAL_RULES_BY_TEST.get(result.test)
        if rule is None:
            continue
        value = _parse_number(result.value)
        if value is None:
            continue

        is_critical = (rule.above is not None and value > rule.above) or (
            rule.below is not None and value < rule.below
        )
        if not is_critical:
            continue

        bound = rule.above if (rule.above is not None and value > rule.above) else rule.below
        findings.append(
            Finding(
                rule_id="critical_lab_value",
                severity=Severity.WARN,
                subject="lab",
                message=(
                    f"{result.test} = {result.value}{(' ' + result.unit) if result.unit else ''} "
                    f"is a critical value ({rule.reason}); route to a medical reviewer"
                ),
                detail={
                    "test": result.test,
                    "value": result.value,
                    "unit": result.unit,
                    "bound": bound,
                    "reason": rule.reason,
                },
            )
        )
    return findings


def rule_flag_critical(ctx: ValidationContext) -> list[Finding]:
    """A result the lab sheet itself flagged ``CRIT``.

    Careful here: there are **two different meanings of "critical"** in
    this system, and conflating them is a bug.

    * The *lab's* ``CRIT`` stamp means "far outside my reference range"
      -- a statistical marker (the generator uses >2x the upper bound).
    * The *policy's* critical value list means "this value is dangerous
      and must reach a clinician within the hour" -- a clinical
      threshold, and much tighter.

    A lab that stamps CRIT on a ferritin of 600 ng/mL is correct about
    the lab's range and irrelevant to the insurer's critical list. If
    we treat every CRIT stamp as a policy trigger, 40 of 100 claims get
    routed to review for no reason -- and the whole review queue is
    worthless.

    So this rule fires only when the sheet's CRIT stamp is *also*
    policy-critical (already caught by ``rule_critical_values``, so we
    skip it), or when the test is **not in the policy's list at all** --
    there the sheet is the only signal we have, so we escalate rather
    than stay silent.
    """
    findings: list[Finding] = []
    for result in ctx.lab.results:
        if (result.flag or "").upper() != "CRIT":
            continue
        if result.test in CRITICAL_RULES_BY_TEST:
            # The policy has an opinion about this test; rule_critical_values
            # already applied it. Do not double-count.
            continue
        findings.append(
            Finding(
                rule_id="critical_flag_on_sheet",
                severity=Severity.WARN,
                subject="lab",
                message=(
                    f"{result.test} is flagged CRIT on the lab sheet and is not on the "
                    f"policy's critical value list; route to a medical reviewer"
                ),
                detail={"test": result.test, "value": result.value, "unit": result.unit},
            )
        )
    return findings


def rule_icd10_format(ctx: ValidationContext) -> Finding | None:
    """The ICD-10 code on the claim must be well-formed.

    ICD-10-CM codes are ``[A-Z][0-9][0-9A-Z]``. Our synthetic catalogue
    uses three-character codes (``E11``, ``I10``), which is the same
    shape truncated -- so we validate the *format*, not membership of a
    table we invented.

    The severity is a WARN: a malformed code means the coding is
    wrong, and Policy Section 6 says insufficient or wrong documentation
    goes to a medical reviewer.
    """
    code = ctx.claim.icd10_code or ctx.icd10_code
    if not code:
        return None
    code = code.strip().upper()
    if ICD10_RE.match(code):
        return None
    return Finding(
        rule_id="icd10_format",
        severity=Severity.WARN,
        subject="claim",
        message=f"ICD-10 code {code!r} is not a valid ICD-10 code",
        detail={"code": code},
    )


ICD10_RE = re.compile(r"^[A-Z][0-9][0-9A-Z]$")


# --- M5/M6 seams --------------------------------------------------------------
#
# These two rules do not fire until the ICD and policy stages run. They
# are wired into the engine now so the *contract* is fixed early, and
# so that the engine's rule list is identical before and after M5/M6.


def rule_icd10_matches_diagnosis(ctx: ValidationContext) -> Finding | None:
    """The classified ICD-10 code must match the code on the claim.

    Fires only when the ICD stage has supplied a code. A mismatch means
    the claim was coded to something other than what the documentation
    says -- Policy Section 6 says the adjudicated code is the one whose
    description best matches the documented text.
    """
    classified = ctx.icd10_code
    claimed = ctx.claim.icd10_code
    if not classified or not claimed:
        return None
    if classified.strip().upper() == claimed.strip().upper():
        return None
    return Finding(
        rule_id="icd10_matches_diagnosis",
        severity=Severity.WARN,
        subject="claim",
        message=(
            f"Claim is coded {claimed.strip().upper()} but the documentation classifies as "
            f"{classified.strip().upper()}"
        ),
        detail={"claimed": claimed, "classified": classified},
    )


def rule_coverage(ctx: ValidationContext) -> list[Finding]:
    """A billed item that the policy excludes must be rejected.

    Policy Section 3: items listed as excluded for the diagnosis "are
    rejected". This is the one rule where a policy exclusion produces a
    REJECT rather than a REVIEW, because the policy says so explicitly.

    Only fires once the policy stage has populated
    ``coverage_by_item``.
    """
    findings: list[Finding] = []
    for item in ctx.claim.billed_items:
        key = item.code.strip().upper()
        decision = ctx.coverage_by_item.get(key)
        if decision is not None and decision.is_excluded:
            findings.append(
                Finding(
                    rule_id="coverage_exclusion",
                    severity=Severity.REJECT,
                    subject="claim",
                    message=(
                        f"{item.name} ({item.code}) is excluded by the coverage policy "
                        f"for this diagnosis"
                    ),
                    detail={
                        "code": item.code,
                        "name": item.name,
                        # The citation is what makes the finding
                        # defensible: a reviewer can read the exact
                        # policy sentence that rejected the claim.
                        "citations": decision.citations,
                    },
                )
            )
    return findings


def rule_unsupported_test(ctx: ValidationContext) -> list[Finding]:
    """A billed investigation not supported by the stated diagnosis.

    Policy Section 5: where support is unclear, the claim goes to a
    reviewer. So this is a WARN.

    Fires only when the policy stage has populated
    ``coverage_by_item``. The policy distinguishes "explicitly
    excluded" (REJECT, handled by ``rule_coverage``) from "not listed
    as supported" (REVIEW, handled here), and the tri-state decision
    is what tells them apart.

    Note the asymmetry with ``rule_coverage``: a *listed* exclusion
    is a REJECT because the policy says rejected items are rejected,
    but an item the policy simply never mentions is only a WARN,
    because we cannot tell whether it is excluded or whether it just
    needs a prior authorisation.
    """
    findings: list[Finding] = []
    if not ctx.coverage_by_item:
        return findings

    for item in ctx.claim.billed_items:
        key = item.code.strip().upper()
        decision = ctx.coverage_by_item.get(key)
        if decision is not None and decision.status == "not_listed":
            findings.append(
                Finding(
                    rule_id="unsupported_test",
                    severity=Severity.WARN,
                    subject="claim",
                    message=(
                        f"{item.name} ({item.code}) is not supported by the stated diagnosis"
                    ),
                    detail={
                        "code": item.code,
                        "name": item.name,
                        "citations": decision.citations,
                    },
                )
            )
    return findings


__all__ = [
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
    "normalize_name",
]
