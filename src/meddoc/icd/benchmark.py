"""The M5 ICD-10 benchmark: three classifiers, one split, one scorer.

The point of this module is the *comparison*, not any single number.
Each classifier is measured on exactly the same test fold, with the
same metric code, so the differences are attributable to the approach
rather than to the sampling.

What is measured
----------------
* **Accuracy** -- the plain fraction correct.
* **Macro-F1** -- the unweighted mean F1 across the ten codes. This
  is the headline metric, because the dataset is balanced but the
  *errors* are not: if a classifier collapses two similar codes into
  one, micro-F1 hides it and macro-F1 does not.
* **Per-code F1** -- where each classifier's errors actually are.
* **Latency** -- median and p95 wall-clock per note.
* **Cost** -- for the LLM, in USD. For the trained classifiers, the
  compute cost of fitting, and zero at inference.
* **A confusion matrix** -- the artefact that turns "it got 97% right"
  into "it confused asthma with bronchitis 12 times".

Why macro-F1 and not accuracy
------------------------------
A balanced dataset makes accuracy and micro-F1 agree closely, which
hides the interesting failure. Macro-F1 asks "how well did you do on
the *rarest* class" -- which for a claims pipeline is exactly the
right question, because a miscoded claim is expensive regardless of
how common the condition is.

The LLM's place in the comparison
---------------------------------
The LLM classifier is zero-shot: it is never fitted on the training
split. It is scored on the same test fold, but its "training cost" is
zero and its "training data" is the label space plus a prompt. The
comparison is therefore not apples-to-apples on data, and the report
says so explicitly. That asymmetry is the interesting part: the LLM
reaches comparable accuracy with no labelled data at all, and pays
for it in dollars per note.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from meddoc.eval.metrics import accuracy, confusion_matrix, macro_f1
from meddoc.icd.base import IcdExample, IcdPrediction


@dataclass
class ClassifierResult:
    """One classifier's performance on the test fold."""

    name: str
    accuracy: float
    macro_f1: float
    per_code_f1: dict[str, float]
    confusion: dict[str, dict[str, int]]
    n_test: int
    train_seconds: float = 0.0
    p50_ms: float = 0.0
    p95_ms: float = 0.0
    total_ms: float = 0.0
    cost_usd: float = 0.0
    trained: bool = True
    notes: str = ""
    errors: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "accuracy": round(self.accuracy, 4),
            "macro_f1": round(self.macro_f1, 4),
            "per_code_f1": {k: round(v, 4) for k, v in self.per_code_f1.items()},
            "confusion": self.confusion,
            "n_test": self.n_test,
            "train_seconds": round(self.train_seconds, 3),
            "p50_ms": round(self.p50_ms, 2),
            "p95_ms": round(self.p95_ms, 2),
            "total_ms": round(self.total_ms, 2),
            "cost_usd": round(self.cost_usd, 4),
            "trained": self.trained,
            "notes": self.notes,
            "errors": self.errors,
        }


def _per_code_f1(
    y_true: list[str], y_pred: list[str], codes: list[str]
) -> dict[str, float]:
    """F1 for each code, including codes with zero support.

    A code with no true instances and no predictions gets F1 1.0 by
    the usual formula (empty/empty), which flatters the score, so we
    report 0.0 for it and say so in the docs. In our balanced dataset
    every code has support, so this does not arise -- but the code
    should not silently reward a missing class.
    """
    scores: dict[str, float] = {}
    for code in codes:
        tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == code and p == code)
        fp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t != code and p == code)
        fn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == code and p != code)
        if tp + fn == 0 and tp + fp == 0:
            scores[code] = 0.0
            continue
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        scores[code] = (
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )
    return scores


def _percentile(values: list[float], pct: float) -> float:
    """The ``pct`` percentile of ``values`` (nearest-rank)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(pct / 100 * len(ordered)) - 1))
    return ordered[index]


def evaluate_classifier(
    name: str,
    predictions: list[IcdPrediction],
    examples: list[IcdExample],
    *,
    train_seconds: float = 0.0,
    per_note_ms: list[float] | None = None,
    cost_usd: float = 0.0,
    trained: bool = True,
    notes: str = "",
    max_errors: int = 25,
) -> ClassifierResult:
    """Score one classifier's predictions against the test fold."""
    y_true = [e.label for e in examples]
    y_pred = [p.code for p in predictions]
    codes = sorted(set(y_true))

    errors = []
    for example, prediction, truth in zip(examples, predictions, y_true, strict=True):
        if prediction.code != truth:
            errors.append(
                {
                    "note_id": example.note_id,
                    "expected": truth,
                    "predicted": prediction.code,
                    "confidence": round(prediction.confidence, 4),
                    "margin": round(prediction.margin, 4),
                    "text": example.text,
                }
            )

    return ClassifierResult(
        name=name,
        accuracy=accuracy(y_true, y_pred),
        macro_f1=macro_f1(y_true, y_pred),
        per_code_f1=_per_code_f1(y_true, y_pred, codes),
        confusion=confusion_matrix(y_true, y_pred, codes),
        n_test=len(examples),
        train_seconds=train_seconds,
        p50_ms=_percentile(per_note_ms or [], 50),
        p95_ms=_percentile(per_note_ms or [], 95),
        total_ms=sum(per_note_ms or []),
        cost_usd=cost_usd,
        trained=trained,
        notes=notes,
        errors=errors[:max_errors],
    )


def time_predictions(
    classifier: Any, texts: list[str]
) -> tuple[list[IcdPrediction], list[float], float]:
    """Run a classifier over texts, timing each note.

    Returns the predictions, the per-note latencies in milliseconds,
    and the wall-clock cost in USD (0 for the trained classifiers).

    Each note is timed individually rather than the batch as a whole,
    because the p95 is the number a claims reviewer feels: the worst
    note in a batch, not the average.
    """
    predictions: list[IcdPrediction] = []
    latencies: list[float] = []
    cost_before = 0.0

    client = getattr(classifier, "client", None)
    if client is not None and hasattr(client, "stats"):
        stats = client.stats()
        cost_before = float(stats.get("cost_usd", 0.0))

    for text in texts:
        started = time.perf_counter()
        predictions.append(classifier.predict(text))
        latencies.append((time.perf_counter() - started) * 1000)

    cost_after = cost_before
    if client is not None and hasattr(client, "stats"):
        stats = client.stats()
        cost_after = float(stats.get("cost_usd", 0.0))

    return predictions, latencies, max(0.0, cost_after - cost_before)


__all__ = ["ClassifierResult", "evaluate_classifier", "time_predictions"]
