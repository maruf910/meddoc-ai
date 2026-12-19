"""The TF-IDF + logistic regression classifier.

This is the baseline every other approach has to beat, and it is a
genuinely strong baseline for clinical text: the notes are short, the
vocabulary is narrow (10 diagnoses, a few hundred words), and the
signal is largely lexical ("HbA1c" -> diabetes, "dyspnoea" -> asthma).

Why TF-IDF works here
---------------------
Clinical notes are short documents. IDF is doing real work: "patient"
appears in every note and carries no information, so TF-IDF drives its
weight to ~0, while "HbA1c" appears in one class and gets a high
weight. That is exactly the behaviour we want.

Why it *fails* here
-------------------
TF-IDF cannot see that "HTN" and "high blood pressure" are the same
thing. It matches tokens, not meaning. The note generator deliberately
injects abbreviations and aliases, so this is a real gap -- and it is
the gap the embedding classifier closes.

The model
---------
Logistic regression, not a neural net, on purpose:

* It trains in under a second on 1600 notes.
* The coefficients are *inspectable* -- we can print "which words push
  this note towards diabetes", which is a genuinely useful artefact for
  a claims auditor and for an interview.
* It is calibrated enough that ``predict_proba`` means something, and
  we rely on the confidence to decide whether to auto-code or escalate.
"""

from __future__ import annotations

import time

from meddoc.icd.base import IcdExample, IcdPrediction


class TfidfIcdClassifier:
    """TF-IDF features + logistic regression.

    Parameters
    ----------
    ngram_range:
        Word n-gram range. ``(1, 2)`` captures "type 2" and "blood
        pressure" as features, which single words miss.
    min_df:
        Drop terms appearing in fewer than this many documents. A term
        in one note out of 1600 is noise.
    sublinear_tf:
        Use ``1 + log(tf)`` instead of raw term frequency. Without it,
        a note that repeats "diabetes" five times gets five times the
        weight, which is not how clinicians write.
    C:
        Inverse regularisation strength. Smaller = stronger
        regularisation.
    """

    name = "tfidf-logreg"

    def __init__(
        self,
        ngram_range: tuple[int, int] = (1, 2),
        min_df: int = 2,
        sublinear_tf: bool = True,
        C: float = 4.0,
        max_features: int = 20_000,
    ) -> None:
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.sublinear_tf = sublinear_tf
        self.C = C
        self.max_features = max_features
        self.model = None
        self.vectorizer = None
        self.labels: list[str] = []
        self.train_seconds: float = 0.0

    def fit(self, examples: list[IcdExample]) -> TfidfIcdClassifier:
        """Train the vectorizer and the classifier."""
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        started = time.perf_counter()
        texts = [e.text for e in examples]
        self.labels = sorted({e.label for e in examples})

        self.vectorizer = TfidfVectorizer(
            ngram_range=self.ngram_range,
            min_df=self.min_df,
            sublinear_tf=self.sublinear_tf,
            max_features=self.max_features,
            lowercase=True,
            strip_accents="unicode",
            # Token pattern keeps alphanumerics and hyphens, so
            # "HbA1c" and "COPD" survive as single tokens.
            token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9\-]*\b",
        )
        features = self.vectorizer.fit_transform(texts)

        self.model = LogisticRegression(
            # sklearn 1.10 renamed the inverse-regularisation knob
            # from ``C`` to ``alpha``, where ``alpha = 1/C``. We keep
            # the public ``C`` parameter (it is the conventional name)
            # and convert here.
            alpha=1.0 / self.C,
            max_iter=2000,
            # 'lbfgs' handles multinomial fine at this scale.
            solver="lbfgs",
            class_weight="balanced",
            random_state=20260314,
        )
        self.model.fit(features, [e.label for e in examples])
        self.train_seconds = time.perf_counter() - started
        return self

    def predict_proba(self, texts: list[str]) -> list[dict[str, float]]:
        """Class-probability dictionaries, one per input text."""
        if self.model is None or self.vectorizer is None:
            raise RuntimeError("classifier is not fitted")
        features = self.vectorizer.transform(texts)
        probabilities = self.model.predict_proba(features)
        classes = list(self.model.classes_)
        return [
            {label: float(p) for label, p in zip(classes, row, strict=True)}
            for row in probabilities
        ]

    def predict(self, text: str) -> IcdPrediction:
        return self.predict_batch([text])[0]

    def predict_batch(self, texts: list[str]) -> list[IcdPrediction]:
        if self.model is None:
            raise RuntimeError("classifier is not fitted")
        rows = self.predict_proba(texts)
        return [
            self._to_prediction(row, len(texts) > 1) for row in rows
        ]

    def _to_prediction(self, probabilities: dict[str, float], batch: bool) -> IcdPrediction:
        ranked = sorted(probabilities.items(), key=lambda kv: -kv[1])
        code, confidence = ranked[0]
        alternatives = ranked[1:4]
        return IcdPrediction(
            code=code,
            confidence=confidence,
            probabilities=probabilities,
            alternatives=alternatives,
            classifier=self.name,
        )

    def top_features(self, code: str, k: int = 10) -> list[tuple[str, float]]:
        """The ``k`` terms that most push a note towards ``code``.

        An inspectable model is worth a lot in a domain where you have
        to explain to a reviewer why a claim was coded the way it was.
        """
        if self.model is None or self.vectorizer is None:
            raise RuntimeError("classifier is not fitted")
        if code not in self.model.classes_:
            raise KeyError(f"unknown code {code!r}")
        index = list(self.model.classes_).index(code)
        coefficients = self.model.coef_[index]
        names = self.vectorizer.get_feature_names_out()
        order = sorted(range(len(names)), key=lambda i: -coefficients[i])[:k]
        return [(str(names[i]), float(coefficients[i])) for i in order]


__all__ = ["TfidfIcdClassifier"]
