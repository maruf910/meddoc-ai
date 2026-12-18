"""The extraction layer.

Three extractors, one output contract, so they can be compared
apples-to-apples:

* :func:`~meddoc.extract.regex_extractor.extract_lab` /
  :func:`~meddoc.extract.regex_extractor.extract_claim` -- deterministic
  regex over the OCR text. Instant, free, and brittle to OCR noise.
* :class:`~meddoc.extract.llm_extractor.LlmTextExtractor` -- a text LLM
  over the OCR text. Slower, costs money, but reads damaged text well.
* :class:`~meddoc.extract.llm_extractor.LlmVisionExtractor` -- a vision
  LLM over the scan itself. Sees the page, so it can recover fields the
  OCR mangled.

All three return the schemas in :mod:`meddoc.extract.schemas`, and
:mod:`meddoc.extract.evaluate` scores them against the ground truth the
same way.
"""

from meddoc.extract.evaluate import ExtractorScorecard, score_extraction
from meddoc.extract.regex_extractor import extract_claim, extract_claim_id, extract_lab
from meddoc.extract.schemas import (
    ExtractedBilledItem,
    ExtractedClaim,
    ExtractedLab,
    ExtractedLabResult,
    ExtractionResult,
)

__all__ = [
    "ExtractedBilledItem",
    "ExtractedClaim",
    "ExtractedLab",
    "ExtractedLabResult",
    "ExtractionResult",
    "ExtractorScorecard",
    "extract_claim",
    "extract_claim_id",
    "extract_lab",
    "score_extraction",
]
