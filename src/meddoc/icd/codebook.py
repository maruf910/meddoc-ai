"""Code the documented diagnosis text against the ICD-10 codebook.

Policy Section 6 is explicit about how a claim's diagnosis is coded:

    "The code used for adjudication must be the code whose description
    best matches the documented diagnosis text."

That sentence describes a different job from M5's. The M5 classifiers
read a *clinical note* -- paragraphs of findings that never name the
diagnosis -- and have to infer it. A claim form carries no note: it
carries one short line ("T2DM, known case", "Essential hypertension"),
which **names** the condition. Feeding that phrase to the
note-trained TF-IDF classifier asks it to recognise a distribution it
has never seen: measured on the real scans its confidence was 0.13-0.42
and not one claim passed the 0.60 threshold, which turned every claim
into a REVIEW.

What the claim needs is not a classifier but a *lookup*: normalise the
text, compare it against the descriptions each code owns (the label,
the short form, the synonyms a clinician writes), and score the match.
The score doubles as the confidence -- an exact description is 1.0, an
alias contained in the text is high, a fuzzy near-match is
proportionally lower -- so the decision engine's confidence and margin
thresholds work unchanged.

Why text similarity and not exact dictionary lookup
---------------------------------------------------
OCR damages the diagnosis line too ("fron deficiency anaemia"). A
lookup table returns nothing for that; a similarity score still finds
D50 and reports 0.96, confident. And an unfamiliar phrase ("chest
pain") scores low against every code, which is the right answer: the
decision engine raises it to REVIEW instead of guessing.
"""

from __future__ import annotations

import difflib
import re
import unicodedata

from meddoc.datagen.catalog import DIAGNOSES, ICD_DESCRIPTIONS
from meddoc.icd.base import IcdPrediction

_PARENTHETICAL = re.compile(r"\([^)]*\)")
_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def _normalise(text: str | None) -> str:
    """Lowercase, drop parentheticals, collapse to single-space tokens.

    "Essential (primary) hypertension" and "Essential hypertension" must
    normalise to the same string, or the codebook's own label would not
    exactly match a synonym of itself.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKD", text).lower()
    text = _PARENTHETICAL.sub(" ", text)
    return " ".join(_NON_ALNUM.sub(" ", text).split())


def _similarity(description: str, target: str) -> float:
    """How well a code description matches the documented text (0..1).

    Three bands, in order:

    * exact equality -> 1.0
    * the description appears as a whole-token substring of the text
      ("t2dm" inside "t2dm known case") -> 0.9 plus a little credit for
      how much of the text it explains, so a longer alias outranks a
      shorter one
    * otherwise the character-level ratio, which is what lets a
      one-character OCR error still land on the right code
    """
    if not description or not target:
        return 0.0
    if description == target:
        return 1.0
    shorter, longer = sorted((description, target), key=len)
    if f" {shorter} " in f" {longer} ":
        return 0.9 + 0.1 * len(shorter) / len(longer)
    return difflib.SequenceMatcher(None, description, target).ratio()


def default_codebook() -> dict[str, tuple[str, ...]]:
    """Every code -> its normalised descriptions.

    Built from the catalogue: the label, the short form (``T2DM``), the
    synonyms a doctor actually writes, and the full ICD description.
    The claim-form phrasing (``claim_text``) is deliberately left out --
    it is how the generator *renders* a diagnosis, not a description a
    code owns.
    """
    by_code: dict[str, list[str]] = {}
    for diagnosis in DIAGNOSES:
        by_code[diagnosis.code] = [diagnosis.label, diagnosis.short, *diagnosis.aliases]
    for code, label in ICD_DESCRIPTIONS.items():
        by_code.setdefault(code, []).append(label)
    return {
        code: tuple(sorted({n for n in (_normalise(d) for d in descriptions) if n}))
        for code, descriptions in by_code.items()
    }


class CodebookIcdClassifier:
    """Resolve a documented diagnosis text to the best-matching code.

    Stateless and deterministic: same text in, same prediction out.
    Implements the same :class:`~meddoc.icd.base.IcdClassifier` contract
    as the M5 classifiers, so the pipeline treats it as one more
    interchangeable ICD stage.
    """

    name = "codebook"

    def __init__(self, descriptions: dict[str, tuple[str, ...]] | None = None) -> None:
        self.descriptions = descriptions or default_codebook()

    def predict(self, text: str) -> IcdPrediction:
        return self.predict_batch([text])[0]

    def predict_batch(self, texts: list[str]) -> list[IcdPrediction]:
        return [self._predict_one(text) for text in texts]

    def _predict_one(self, text: str) -> IcdPrediction:
        target = _normalise(text)
        scores = {
            code: max(_similarity(description, target) for description in descriptions)
            for code, descriptions in self.descriptions.items()
        }
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        code, confidence = ranked[0]
        return IcdPrediction(
            code=code,
            confidence=confidence,
            probabilities=scores,
            alternatives=ranked[1:4],
            classifier=self.name,
        )


__all__ = ["CodebookIcdClassifier", "default_codebook"]
