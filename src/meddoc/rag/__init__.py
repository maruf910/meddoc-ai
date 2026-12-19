"""M6: the policy retrieval layer.

The ruleset already knew how to *act* on a coverage decision; what it
did not have was a way to *obtain* one, with a citation. That is what
this package provides.

Three layers, each with a distinct job:

* :mod:`meddoc.rag.chunk` -- cut the corpus into citable units.
* :mod:`meddoc.rag.index` -- embed and search those units, and
  extract the structured coverage facts the rule engine consumes.
* :mod:`meddoc.rag.stage` -- the bridge: turn a claim plus an ICD-10
  code into the ``coverage_by_item`` map the rules read.

The split matters because the two consumers of this corpus want
different things. The LLM path wants *prose* ("is this specialist
referral covered for a member with diabetes and hypertension?"). The
rule engine wants a *decision and a citation* ("is CT Abdomen covered
for I10? cite me"). Semantic search cannot answer the second question
because it always returns its top-k, even when the policy is silent --
and "the policy does not mention this" is exactly the third state the
coverage rules need.
"""

from meddoc.rag.chunk import PolicyChunk, chunk_policy, split_sentences
from meddoc.rag.index import (
    CoverageDecision,
    PolicyFact,
    PolicyIndex,
    SearchHit,
)
from meddoc.rag.stage import PolicyStage

__all__ = [
    "CoverageDecision",
    "PolicyChunk",
    "PolicyFact",
    "PolicyIndex",
    "PolicyStage",
    "SearchHit",
    "chunk_policy",
    "split_sentences",
]
