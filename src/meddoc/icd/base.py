"""The ICD-10 classification contract.

Three classifiers, one interface, so they can be compared on the same
notes with the same scorer:

* :class:`~meddoc.icd.tfidf.TfidfIcdClassifier` -- TF-IDF features +
  logistic regression. The classic baseline.
* :class:`~meddoc.icd.embed.EmbeddingIcdClassifier` -- sentence
  embeddings + logistic regression. Dense, semantic, heavier.
* :class:`~meddoc.icd.llm.LlmIcdClassifier` -- the LLM codes the note
  directly. No training, costs money per call.

Every classifier returns an :class:`IcdPrediction` carrying the code,
a confidence and the full probability distribution. The distribution
matters: a claim whose top-2 codes are within a hair of each other
should go to a human, not be auto-coded with false confidence. That is
the same "worst finding wins" discipline the M4 validation engine uses,
applied to classification.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass
class IcdPrediction:
    """One classifier's answer for one note.

    ``probabilities`` maps every known ICD-10 code to its probability,
    so downstream code can compute a margin without re-running the
    model.
    """

    code: str
    confidence: float
    probabilities: dict[str, float] = field(default_factory=dict)
    # The runner-up, and the gap to the winner. A small gap is the
    # signal to route to a human reviewer.
    alternatives: list[tuple[str, float]] = field(default_factory=list)
    classifier: str = ""

    @property
    def margin(self) -> float:
        """Gap between the top two probabilities.

        1.0 means the model was certain and had no runner-up in the
        label space. 0.0 means a two-way tie.
        """
        if not self.alternatives:
            return 1.0
        return self.confidence - self.alternatives[0][1]

    def is_confident(self, threshold: float = 0.60, margin: float = 0.25) -> bool:
        """Whether this prediction is safe to act on without review.

        Two conditions, not one: the winner must be likely *and*
        clearly ahead of the runner-up. A model that spreads 45% / 44%
        across two codes is confident in neither.
        """
        return self.confidence >= threshold and self.margin >= margin

    def to_dict(self) -> dict[str, object]:
        return {
            "code": self.code,
            "confidence": round(self.confidence, 4),
            "margin": round(self.margin, 4),
            "classifier": self.classifier,
            "alternatives": [(c, round(p, 4)) for c, p in self.alternatives],
        }


@dataclass
class IcdExample:
    """One training or evaluation note."""

    text: str
    label: str
    note_id: str = ""


@runtime_checkable
class IcdClassifier(Protocol):
    """The interface every ICD classifier implements.

    Two methods, because there are two things you do with a classifier:
    fit it (for the two that learn), and use it (for all three).
    """

    name: str

    def predict(self, text: str) -> IcdPrediction:
        """Classify one note."""
        ...

    def predict_batch(self, texts: list[str]) -> list[IcdPrediction]:
        """Classify many notes."""
        ...


__all__ = ["IcdClassifier", "IcdExample", "IcdPrediction"]
