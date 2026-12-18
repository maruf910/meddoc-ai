"""Field-level evaluation for extractors.

This module turns "the extractor produced something" into a number you can
compare across approaches. Without it, the M3 comparison is a matter of
opinion; with it, the choice of regex vs LLM-text vs LLM-vision is a
measured trade-off.

The scoring rules are deliberately strict, because the fields are clinical:

* **Numeric values are compared numerically.** "83" and "83.0" match;
  "83" and "84" do not. A near-miss on a lab value is an error.
* **Dates are compared as dates.** "2026-04-25" and "25/04/2026" match
  after parsing, because a human reader would read them the same way.
* **Names are compared case- and punctuation-insensitively**, because OCR
  noise often changes "Al-Mansouri" to "Al Mansouri" without changing
  who the person is.
* **Lists are matched as sets**, not sequences. The order of lab results
  on a page is not meaningful; the *set* of results is.

That last rule matters more than it looks. A strict sequence comparison
would penalise an extractor for reading the page in a different order --
which is not a real error, and would make the LLM extractors look worse
than they are.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from meddoc.datagen.schemas import DocumentTruth
from meddoc.eval.metrics import FieldScorecard, normalize_text
from meddoc.extract.schemas import ExtractedClaim, ExtractedLab


def _norm_number(value: Any) -> str | None:
    """Normalise a numeric-ish value for comparison."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return f"{float(value):g}"
    text = str(value).strip()
    if not text:
        return None
    try:
        return f"{float(text):g}"
    except ValueError:
        return None


def _norm_date(value: Any) -> str | None:
    """Normalise a date to ISO form, accepting the common input shapes."""
    if value is None:
        return None
    if isinstance(value, date):
        return value.isoformat()
    text = str(value).strip()
    if not text:
        return None
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%m/%d/%Y", "%d %b %Y", "%B %d, %Y"):
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            continue
    return normalize_text(text) or None


def _norm_name(value: Any) -> str | None:
    """Normalise a person/provider name for comparison."""
    if value is None:
        return None
    text = normalize_text(str(value))
    return text or None


def _norm_identifier(value: Any) -> str | None:
    """Normalise an id (MRN, member id, claim id) -- case-insensitive."""
    if value is None:
        return None
    text = str(value).strip().upper()
    return text or None


def _norm_amount(value: Any) -> str | None:
    """Normalise a money amount."""
    return _norm_number(value)


def _norm_flag(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().upper()
    return text or None


@dataclass
class ExtractorScorecard:
    """Per-field scores for one extractor over a corpus."""

    name: str
    scorecard: FieldScorecard = field(default_factory=FieldScorecard)
    documents: int = 0
    # Timing / cost, summed across the corpus.
    latency_ms: float = 0.0
    cost_usd: float = 0.0

    @property
    def micro_f1(self) -> float:
        """Micro-F1 over every field instance.

        Micro-averaging weights each field by how often it occurs, so a
        field that appears on every document dominates. That is the right
        headline number for "will this pipeline work in production".
        """
        total_tp = sum(s.true_positives for s in self.scorecard.scores.values())
        total_fp = sum(s.false_positives for s in self.scorecard.scores.values())
        total_fn = sum(s.false_negatives for s in self.scorecard.scores.values())
        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)

    @property
    def macro_f1(self) -> float:
        """Macro-F1: every field counts equally, regardless of frequency.

        Fields with **no instances** are excluded. A field that never
        appeared in the corpus has no defined F1, and averaging in a
        vacuous 0.0 would understate the extractor for no reason.
        """
        scores = [s.f1 for s in self.scorecard.scores.values() if s.support > 0]
        return sum(scores) / len(scores) if scores else 0.0

    @property
    def avg_latency_ms(self) -> float:
        return self.latency_ms / self.documents if self.documents else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "extractor": self.name,
            "documents": self.documents,
            "micro_f1": round(self.micro_f1, 4),
            "macro_f1": round(self.macro_f1, 4),
            "avg_latency_ms": round(self.avg_latency_ms, 2),
            "cost_usd": round(self.cost_usd, 6),
            "fields": {
                name: score.as_dict() for name, score in self.scorecard.scores.items()
            },
        }


def score_extraction(
    card: ExtractorScorecard,
    lab: ExtractedLab,
    claim: ExtractedClaim,
    truth: DocumentTruth,
) -> None:
    """Score one extracted pair (lab + claim) against the ground truth."""
    card.documents += 1
    sc = card.scorecard

    # -- lab header fields ------------------------------------------------
    sc.add("lab.patient", predicted=lab.patient, truth=truth.lab_report.patient,
           normalizer=_norm_name)
    sc.add("lab.mrn", predicted=lab.mrn, truth=truth.lab_report.mrn,
           normalizer=_norm_identifier)
    sc.add("lab.report_date", predicted=lab.report_date,
           truth=truth.lab_report.report_date, normalizer=_norm_date)
    sc.add("lab.provider", predicted=lab.provider, truth=truth.lab_report.provider,
           normalizer=_norm_name)

    # -- lab results ------------------------------------------------------
    # Each result is a (test, value, unit, flag) tuple. We score the test
    # name as the key and the value/unit/flag as attributes of that key, so
    # a misread value is charged to the right test.
    truth_results = {r.test: r for r in truth.lab_report.results}
    got_results = {r.test: r for r in lab.results if r.test}

    for test_name, truth_result in truth_results.items():
        got = got_results.get(test_name)
        sc.add(
            f"lab.result[{test_name}].value",
            predicted=got.value if got else None,
            truth=truth_result.value,
            normalizer=_norm_number,
        )
        sc.add(
            f"lab.result[{test_name}].unit",
            predicted=got.unit if got else None,
            truth=truth_result.unit or None,
            normalizer=lambda v: normalize_text(str(v)) or None if v else None,
        )
        sc.add(
            f"lab.result[{test_name}].flag",
            predicted=got.flag if got else None,
            truth=truth_result.flag,
            normalizer=_norm_flag,
        )

    # Extra results the extractor invented -- false positives.
    for test_name in got_results:
        if test_name not in truth_results:
            sc.add(
                f"lab.result[{test_name}].value",
                predicted=got_results[test_name].value,
                truth=None,
                normalizer=_norm_number,
            )

    # -- claim header fields ---------------------------------------------
    sc.add("claim.claim_id", predicted=claim.claim_id, truth=truth.claim_form.claim_id,
           normalizer=_norm_identifier)
    sc.add("claim.claim_date", predicted=claim.claim_date,
           truth=truth.claim_form.claim_date, normalizer=_norm_date)
    sc.add("claim.patient", predicted=claim.patient, truth=truth.claim_form.patient,
           normalizer=_norm_name)
    sc.add("claim.member_id", predicted=claim.member_id,
           truth=truth.claim_form.member_id, normalizer=_norm_identifier)
    sc.add("claim.provider", predicted=claim.provider, truth=truth.claim_form.provider,
           normalizer=_norm_name)
    sc.add("claim.diagnosis_text", predicted=claim.diagnosis_text,
           truth=truth.claim_form.diagnosis_text, normalizer=_norm_name)
    sc.add("claim.total_amount", predicted=claim.total_amount,
           truth=sum(b.amount for b in truth.claim_form.billed_items) or None,
           normalizer=_norm_amount)

    # -- billed items -----------------------------------------------------
    truth_items = {b.code: b for b in truth.claim_form.billed_items}
    got_items = {b.code: b for b in claim.billed_items if b.code}

    for code, truth_item in truth_items.items():
        got = got_items.get(code)
        sc.add(
            f"claim.item[{code}].name",
            predicted=got.name if got else None,
            truth=truth_item.name,
            normalizer=_norm_name,
        )
        sc.add(
            f"claim.item[{code}].amount",
            predicted=got.amount if got else None,
            truth=truth_item.amount,
            normalizer=_norm_amount,
        )

    for code in got_items:
        if code not in truth_items:
            sc.add(
                f"claim.item[{code}].amount",
                predicted=got_items[code].amount,
                truth=None,
                normalizer=_norm_amount,
            )
