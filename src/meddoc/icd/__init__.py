"""ICD-10 classification: three approaches, one interface.

The package exists to answer a question a claims team actually asks:
*given a clinical note, what diagnosis code should this claim carry,
and which approach should we use to find it?*

Three classifiers implement the same :class:`~meddoc.icd.base.IcdClassifier`
protocol, so they are scored on identical folds with identical metrics:

* :class:`~meddoc.icd.tfidf.TfidfIcdClassifier` -- TF-IDF + logistic
  regression. Trains in under a second, predicts in a fraction of a
  millisecond, and its coefficients can be printed and explained.
* :class:`~meddoc.icd.embed.EmbeddingIcdClassifier` -- sentence
  embeddings + logistic regression. Semantic, slower, heavier.
* :class:`~meddoc.icd.llm.LlmIcdClassifier` -- an LLM codes the note
  directly. No training data, costs money per call, and can explain
  its reasoning.

The measured comparison lives in :mod:`meddoc.icd.benchmark` and the
results in ``data/results/icd_benchmark.json``.
"""

from meddoc.icd.base import IcdClassifier, IcdExample, IcdPrediction
from meddoc.icd.codebook import CodebookIcdClassifier

__all__ = ["CodebookIcdClassifier", "IcdClassifier", "IcdExample", "IcdPrediction"]
