"""Text and field metrics shared by every evaluation stage.

CER/WER
-------
Character Error Rate is the standard measure for OCR:

    CER = (substitutions + deletions + insertions) / N_reference_characters

It is a Levenshtein distance normalised by the reference length, so it is
comparable across documents of different sizes.

Two rules matter for this project:

1. **Normalise before comparing.** PDF text and OCR text differ in whitespace
   and punctuation even when semantically identical. We lowercase, keep
   alphanumerics and decimal points, and collapse whitespace.
2. **Compare like with like.** The reference must be the text that was
   actually *drawn on the page*. If the reference omits a footer that OCR
   reads, every one of those characters is counted as an insertion and CER
   inflates wildly. The generator's ``ideal_text`` is drawn from the same
   constants as the PDF, which is what keeps this honest.

Field metrics
-------------
For extraction we need per-field precision / recall / F1, where a field counts
as correct only on an **exact match** after normalisation. A partially correct
MRN is not a correct MRN.

    precision = correct_predicted / total_predicted
    recall    = correct_predicted / total_truth
    F1        = 2 * P * R / (P + R)
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from jiwer import cer as jiwer_cer
from jiwer import wer as jiwer_wer

_WS = re.compile(r"\s+")
_KEEP = re.compile(r"[^a-z0-9.]+")


def normalize_text(text: str) -> str:
    """Lowercase, strip non-alphanumerics (keep dots), collapse whitespace."""
    if not text:
        return ""
    lowered = text.lower()
    cleaned = _KEEP.sub(" ", lowered)
    return _WS.sub(" ", cleaned).strip()


def character_error_rate(reference: str, hypothesis: str) -> float:
    """CER in [0, 1]. 0 = perfect, 1 = completely wrong."""
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return float(jiwer_cer(ref, hyp))


def word_error_rate(reference: str, hypothesis: str) -> float:
    """WER in [0, 1]."""
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return float(jiwer_wer(ref, hyp))


# --- field-level metrics -----------------------------------------------------


@dataclass
class FieldScore:
    """Precision / recall / F1 for one field."""

    name: str
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0

    @property
    def precision(self) -> float:
        denom = self.true_positives + self.false_positives
        return self.true_positives / denom if denom else 0.0

    @property
    def recall(self) -> float:
        denom = self.true_positives + self.false_negatives
        return self.true_positives / denom if denom else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    @property
    def support(self) -> int:
        """How many ground-truth instances existed."""
        return self.true_positives + self.false_negatives

    def as_dict(self) -> dict[str, Any]:
        return {
            "field": self.name,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "support": self.support,
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
        }


@dataclass
class FieldScorecard:
    """A collection of per-field scores with a micro-average."""

    scores: dict[str, FieldScore] = field(default_factory=dict)

    def add(
        self,
        name: str,
        *,
        predicted: Any,
        truth: Any,
        normalizer: Any = normalize_text,
    ) -> bool:
        """Score one field instance. Returns True if it matched exactly."""
        score = self.scores.setdefault(name, FieldScore(name=name))
        pred_norm = _norm_value(predicted, normalizer)
        truth_norm = _norm_value(truth, normalizer)

        if truth_norm is None and pred_norm is None:
            # Both absent: a true negative, not counted in P/R.
            return True
        if truth_norm is None:
            score.false_positives += 1
            return False
        if pred_norm is None:
            score.false_negatives += 1
            return False
        if pred_norm == truth_norm:
            score.true_positives += 1
            return True
        score.false_positives += 1
        score.false_negatives += 1
        return False

    @property
    def micro(self) -> FieldScore:
        """Micro-average across all fields (the headline number)."""
        total = FieldScore(name="micro")
        for score in self.scores.values():
            total.true_positives += score.true_positives
            total.false_positives += score.false_positives
            total.false_negatives += score.false_negatives
        return total

    def macro_f1(self) -> float:
        """Unweighted mean of per-field F1."""
        if not self.scores:
            return 0.0
        return sum(s.f1 for s in self.scores.values()) / len(self.scores)

    def as_dict(self) -> dict[str, Any]:
        return {
            "micro": self.micro.as_dict(),
            "macro_f1": round(self.macro_f1(), 4),
            "per_field": {name: s.as_dict() for name, s in sorted(self.scores.items())},
        }


def _norm_value(value: Any, normalizer: Any) -> str | None:
    """Normalise a field value to a comparable string, or None if absent."""
    if value is None:
        return None
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float)):
        # Numbers compare by value, not formatting: 7.80 == 7.8.
        return f"{float(value):.6g}"
    if isinstance(value, str):
        text = normalizer(value)
        return text or None
    if isinstance(value, (list, tuple)):
        # Lists compare as a sorted set of normalised items.
        items = sorted(filter(None, (_norm_value(v, normalizer) for v in value)))
        return "|".join(items) or None
    if isinstance(value, dict):
        items = sorted(f"{k}={_norm_value(v, normalizer)}" for k, v in value.items())
        return "|".join(items) or None
    text = normalizer(str(value))
    return text or None


# --- classification metrics --------------------------------------------------


def accuracy(y_true: Sequence[Any], y_pred: Sequence[Any]) -> float:
    if not y_true:
        return 0.0
    correct = sum(1 for t, p in zip(y_true, y_pred, strict=False) if t == p)
    return correct / len(y_true)


def macro_f1(y_true: Sequence[Any], y_pred: Sequence[Any]) -> float:
    """Unweighted mean F1 across the classes present in y_true."""
    labels = sorted(set(y_true) | set(y_pred))
    scores = []
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred, strict=False) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred, strict=False) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred, strict=False) if t == label and p != label)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        scores.append(
            2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        )
    return sum(scores) / len(scores) if scores else 0.0


def confusion_matrix(
    y_true: Sequence[Any], y_pred: Sequence[Any], labels: Sequence[Any] | None = None
) -> dict[str, dict[str, int]]:
    """A dict-of-dicts confusion matrix, ready to render."""
    if labels is None:
        labels = sorted(set(y_true) | set(y_pred))
    matrix = {str(t): {str(p): 0 for p in labels} for t in labels}
    for t, p in zip(y_true, y_pred, strict=False):
        matrix[str(t)][str(p)] += 1
    return matrix


def recall_at_k(
    retrieved: Iterable[Sequence[str]], relevant: Iterable[Sequence[str]], k: int
) -> float:
    """Recall@k for retrieval: fraction of relevant docs found in the top-k."""
    hits = 0
    total = 0
    for retrieved_ids, relevant_ids in zip(retrieved, relevant, strict=False):
        top = set(list(retrieved_ids)[:k])
        hits += len(top & set(relevant_ids))
        total += len(relevant_ids)
    return hits / total if total else 0.0


def mean_reciprocal_rank(
    retrieved: Iterable[Sequence[str]], relevant: Iterable[Sequence[str]]
) -> float:
    """MRR: mean of 1/rank of the first relevant hit."""
    reciprocals = []
    for retrieved_ids, relevant_ids in zip(retrieved, relevant, strict=False):
        relevant_set = set(relevant_ids)
        rr = 0.0
        for rank, doc_id in enumerate(list(retrieved_ids), start=1):
            if doc_id in relevant_set:
                rr = 1.0 / rank
                break
        reciprocals.append(rr)
    return sum(reciprocals) / len(reciprocals) if reciprocals else 0.0
