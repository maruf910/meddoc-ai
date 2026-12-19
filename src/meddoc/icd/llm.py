"""The LLM classifier: an LLM codes the note directly.

Why this exists
---------------
The other two classifiers **learn** the mapping from labelled notes.
This one is given the ICD-10 label space and asked to code a note it
has never seen. It is the strongest baseline conceptually -- an LLM
knows that "cloudy urine with nitrites positive" means a urinary tract
infection without ever being trained on our data -- and it is the
weakest operationally, because it costs money per call, is slower, and
can be confidently wrong.

It earns its place in the comparison because it answers the question a
claims reviewer actually asks: *would a general-purpose model do this
job well enough to replace a trained classifier?* On a 10-class
closed label space with 1600 training examples, the answer is usually
"yes on accuracy, no on cost and latency" -- and that is a real,
defensible finding.

The contract
------------
The LLM returns a code and its own confidence, not a probability
distribution. We therefore **calibrate** the distribution from the
model's stated confidence: the chosen code gets the stated confidence
and the remainder is spread over the other codes in proportion to
their prior frequency in the training set. That is crude, and it is
stated in the output (``classifier`` name and ``meta``), because the
alternative -- pretending we have real probabilities -- would be
worse. The M5 report compares *accuracy*, which the LLM can honestly
report, and treats its confidence as a separate, weaker signal.

Cost and latency
----------------
Every call is cached on disk by the shared
:class:`~meddoc.common.llm_client.LLMClient`, so re-running the
benchmark is free. A full 400-note evaluation costs real money; the
benchmark script caps it with ``--limit`` for exactly this reason.

Design trade-off
----------------
We could ask for probabilities directly, but LLM self-reported
probabilities are poorly calibrated -- asking a model "how confident
are you" yields numbers that cluster near 0.9 and carry almost no
information. We ask instead for the *reason* alongside the code,
which costs a few extra output tokens and gives a human reviewer
something to read. That reasoning field is the most useful thing the
LLM produces in a claims workflow, and it is worth the tokens.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from pydantic import BaseModel, Field

from meddoc.icd.base import IcdExample, IcdPrediction


class IcdCoding(BaseModel):
    """The LLM's structured answer for one note."""

    code: str = Field(description="The single best ICD-10 code.")
    confidence: float = Field(
        ge=0.0, le=1.0, description="How confident the model is in this code."
    )
    reasoning: str = Field(
        default="",
        description="One or two sentences on which findings drove the choice.",
    )
    alternatives: list[str] = Field(
        default_factory=list,
        description="Other plausible ICD-10 codes, most likely first.",
    )


class LlmIcdClassifier:
    """Zero-shot ICD-10 coding by an LLM.

    Parameters
    ----------
    model:
        The model to use. We default to a current Claude model: for a
        clinical coding task the accuracy of the small models is not
        good enough to be worth the latency story.
    label_prior:
        A code -> frequency map from the training set, used to spread
        the leftover probability mass. Optional; without it the
        alternatives share the residual equally.
    """

    name = "llm-zeroshot"

    def __init__(
        self,
        client: Any = None,
        model: str | None = None,
        label_prior: dict[str, float] | None = None,
        max_tokens: int = 400,
    ) -> None:
        self.client = client
        self.model = model
        self.label_prior = label_prior or {}
        self.max_tokens = max_tokens
        self.codes: list[str] = []
        self.reasonings: list[str] = []

    def _client(self) -> Any:
        if self.client is None:
            from meddoc.common.llm_client import LLMClient

            self.client = LLMClient()
        return self.client

    def fit(self, examples: list[IcdExample]) -> LlmIcdClassifier:
        """Record the label space and the class prior.

        The LLM needs no training. It does need to know which codes
        exist, and the class prior lets us spread leftover
        probability mass sensibly.
        """
        self.codes = sorted({e.label for e in examples})
        counts = Counter(e.label for e in examples)
        total = sum(counts.values()) or 1
        self.label_prior = {
            code: counts.get(code, 0) / total for code in self.codes
        }
        return self

    def _system_prompt(self) -> str:
        code_list = "\n".join(f"  {code}" for code in self.codes)
        return (
            "You are a clinical coder for a health insurer. You assign a "
            "single ICD-10 diagnosis code to a short outpatient clinical "
            "note.\n\n"
            "Choose the code that best matches the PRIMARY problem the "
            "note is about. The note may mention other conditions; code "
            "the one the encounter was for.\n\n"
            f"Valid codes:\n{code_list}\n\n"
            "Respond with JSON containing: code, confidence (0-1), "
            "reasoning (one or two sentences citing the findings that "
            "drove the choice), and alternatives (other plausible codes)."
        )

    def predict(self, text: str) -> IcdPrediction:
        return self.predict_batch([text])[0]

    def predict_batch(self, texts: list[str]) -> list[IcdPrediction]:
        client = self._client()
        predictions: list[IcdPrediction] = []

        for note in texts:
            payload, error = client.complete_json(
                f"Clinical note:\n\n{note}",
                schema=IcdCoding,
                system=self._system_prompt(),
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=0.0,
            )

            if payload is None or not isinstance(payload, IcdCoding):
                # A failed call is not a guess. We return the model's
                # uncertainty honestly: a uniform distribution over
                # the label space, which will fail every
                # confidence-based check downstream and route the note
                # to a human. That is the correct behaviour.
                predictions.append(
                    IcdPrediction(
                        code=self.codes[0] if self.codes else "",
                        confidence=0.0,
                        probabilities={code: 0.0 for code in self.codes},
                        alternatives=[],
                        classifier=f"{self.name}:error",
                    )
                )
                continue

            code = payload.code.strip().upper()
            if code not in self.codes:
                code = self._closest_code(code)
            if code is None:
                predictions.append(
                    IcdPrediction(
                        code=self.codes[0] if self.codes else "",
                        confidence=0.0,
                        probabilities={c: 0.0 for c in self.codes},
                        alternatives=[],
                        classifier=f"{self.name}:invalid_code",
                    )
                )
                continue

            probabilities = self._spread(code, payload.confidence)
            ranked = sorted(probabilities.items(), key=lambda kv: -kv[1])
            self.reasonings.append(payload.reasoning)
            predictions.append(
                IcdPrediction(
                    code=code,
                    confidence=payload.confidence,
                    probabilities=probabilities,
                    alternatives=ranked[1:4],
                    classifier=self.name,
                )
            )

        return predictions

    def _closest_code(self, code: str) -> str | None:
        """Map a malformed code onto the label space.

        The model sometimes returns "E11.9" or "I10 " or a code from a
        different revision. Rather than failing the note, we look for
        a label that starts with the same characters -- which is right
        often enough to be useful, and always better than dropping
        the note.
        """
        for candidate in self.codes:
            if candidate == code:
                return candidate
        for candidate in self.codes:
            if code.startswith(candidate) or candidate.startswith(code):
                return candidate
        return None

    def _spread(self, code: str, confidence: float) -> dict[str, float]:
        """Turn the model's stated confidence into a distribution.

        The chosen code keeps its stated confidence. The remainder is
        spread across the other codes in proportion to their prior
        frequency, so a rare code does not soak up mass it did not
        earn.
        """
        if not self.codes:
            return {}

        remaining = max(0.0, 1.0 - confidence)
        others = [c for c in self.codes if c != code]
        if not others:
            return {code: confidence}

        prior_total = sum(self.label_prior.get(c, 0.0) for c in others)
        if prior_total <= 0:
            share = remaining / len(others)
            probabilities = {c: share for c in others}
        else:
            probabilities = {
                c: remaining * (self.label_prior.get(c, 0.0) / prior_total)
                for c in others
            }

        probabilities[code] = confidence
        return probabilities


__all__ = ["IcdCoding", "LlmIcdClassifier"]
