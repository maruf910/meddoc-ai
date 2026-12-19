"""The sentence-embedding classifier: semantic features + logistic regression.

Why this exists
---------------
TF-IDF matches *tokens*. It cannot see that "dysuria" and "urinary
symptoms" mean the same thing, that "HbA1c 9.2" implies diabetes, or
that "wheeze" and "bronchospasm" are related. On our note set it
scores about 0.97 macro-F1 -- and the errors it makes are exactly the
cases where the note used different words than the training set did.

An embedding model maps a sentence to a fixed-length vector where
*meaning* is the geometry. Two sentences that mean the same thing land
near each other, whatever words they use. So the classifier sees
"dysuria" and "burning on micturition" as near-identical, and it can
generalise to a note phrased in words the training set never used.

The model
---------
``all-MiniLM-L6-v2`` (384 dimensions) -- small, fast, CPU-friendly.
Then the *same* logistic regression as the TF-IDF baseline, so the
comparison isolates the *features*, not the classifier. If we used a
different head, "embeddings beat TF-IDF" would be an untestable claim:
we would not know whether the gain came from the representation or
from the head.

Design trade-off
----------------
Two-stage: embed the text, then fit a linear model on the embeddings.
The alternative -- fine-tuning a transformer -- would score higher but
costs GPU hours and a much heavier dependency, and it makes the
comparison with the baseline confounded. The linear-probe approach
is the standard way to *measure what a representation contains*, and
that measurement is what this milestone is for.

Cost: the model is ~90MB and downloads on first use. It runs on CPU at
roughly 200 notes/second, so the 1600 training notes take about 8
seconds to embed. The logistic regression on 384 dense features is
faster than TF-IDF's sparse matrix, because dense linear algebra is
BLAS-optimised.
"""

from __future__ import annotations

import time
from typing import Any

from meddoc.icd.base import IcdExample, IcdPrediction


class EmbeddingIcdClassifier:
    """Sentence embeddings + logistic regression.

    Parameters
    ----------
    model_name:
        The sentence-transformers model to use. The default is small
        and CPU-friendly, which matches this project's deployment
        target.
    C:
        Inverse regularisation strength for the logistic regression.
        Dense features need less regularisation than sparse ones,
        because there is far less redundancy to lean on.
    batch_size:
        How many notes to embed at once. Larger is faster (BLAS
        parallelism) but uses more memory.
    """

    name = "embedding-logreg"

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        C: float = 4.0,
        batch_size: int = 64,
        max_seq_length: int = 256,
    ) -> None:
        self.model_name = model_name
        self.C = C
        self.batch_size = batch_size
        self.max_seq_length = max_seq_length
        self.model: Any = None
        self.classifier: Any = None
        self.labels: list[str] = []
        self.train_seconds: float = 0.0
        self.embed_seconds: float = 0.0
        self.dimension: int = 0

    # --- the encoder --------------------------------------------------------

    def _encoder(self) -> Any:
        """The sentence-transformers model, loaded once."""
        if self.model is None:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(self.model_name)
            self.model.max_seq_length = self.max_seq_length
        return self.model

    def encode(self, texts: list[str]) -> Any:
        """Embed a list of texts into a matrix of vectors."""
        import numpy as np

        encoder = self._encoder()
        vectors = encoder.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        self.dimension = int(vectors.shape[1])
        return np.asarray(vectors, dtype=np.float32)

    # --- the classifier -----------------------------------------------------

    def fit(self, examples: list[IcdExample]) -> EmbeddingIcdClassifier:
        """Embed the training notes and fit the linear head."""
        from sklearn.linear_model import LogisticRegression

        started = time.perf_counter()
        texts = [e.text for e in examples]
        self.labels = sorted({e.label for e in examples})

        embed_started = time.perf_counter()
        features = self.encode(texts)
        self.embed_seconds = time.perf_counter() - embed_started

        self.classifier = LogisticRegression(
            # sklearn 1.10 renamed ``C`` to ``alpha`` (alpha = 1/C).
            alpha=1.0 / self.C,
            max_iter=2000,
            solver="lbfgs",
            class_weight="balanced",
            random_state=20260314,
        )
        self.classifier.fit(features, [e.label for e in examples])
        self.train_seconds = time.perf_counter() - started
        return self

    def predict_proba(self, texts: list[str]) -> list[dict[str, float]]:
        """Class-probability dictionaries, one per input text."""
        if self.classifier is None:
            raise RuntimeError("classifier is not fitted")
        features = self.encode(texts)
        probabilities = self.classifier.predict_proba(features)
        classes = list(self.classifier.classes_)
        return [
            {label: float(p) for label, p in zip(classes, row, strict=True)}
            for row in probabilities
        ]

    def predict(self, text: str) -> IcdPrediction:
        return self.predict_batch([text])[0]

    def predict_batch(self, texts: list[str]) -> list[IcdPrediction]:
        rows = self.predict_proba(texts)
        return [self._to_prediction(row) for row in rows]

    def _to_prediction(self, probabilities: dict[str, float]) -> IcdPrediction:
        ranked = sorted(probabilities.items(), key=lambda kv: -kv[1])
        code, confidence = ranked[0]
        return IcdPrediction(
            code=code,
            confidence=confidence,
            probabilities=probabilities,
            alternatives=ranked[1:4],
            classifier=self.name,
        )

    def nearest_examples(
        self, text: str, examples: list[IcdExample], k: int = 5
    ) -> list[tuple[IcdExample, float]]:
        """The training notes closest to this one in embedding space.

        This is the interpretability counterpart to the TF-IDF
        model's ``top_features``. TF-IDF shows you *which words* push
        a note towards a class; this shows you *which notes* it looks
        like. For a claims auditor, "this claim resembles these five
        historical claims" is a more useful story than "the token
        'polyuria' had a high weight".
        """
        if not examples:
            return []
        query = self.encode([text])
        corpus = self.encode([e.text for e in examples])
        # Vectors are L2-normalised, so the dot product is the cosine
        # similarity.
        similarities = corpus @ query[0]
        order = sorted(
            range(len(examples)), key=lambda i: -float(similarities[i])
        )[:k]
        return [(examples[i], float(similarities[i])) for i in order]


__all__ = ["EmbeddingIcdClassifier"]
