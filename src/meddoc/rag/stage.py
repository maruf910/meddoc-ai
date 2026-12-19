"""The policy stage: bridge the RAG index to the validation context.

This is the seam between M6 and M4. The rule engine already knows how
to act on a coverage decision; what it did not have was a way to
*obtain* one, with a citation.

Keeping the bridge in its own module is what lets both sides stay
simple:

* :mod:`meddoc.rag.index` knows about policy documents and nothing
  about claims.
* :mod:`meddoc.validate.rules` knows about claims and nothing about
  how the policy was stored or searched.

The stage's whole job is to take a claim and an ICD-10 code and
produce the ``coverage_by_item`` map that the rules read.

Design trade-off: the ICD code, not the claim text
------------------------------------------------------
Which policy schedule applies is decided by the **diagnosis code**,
not by the claim's free-text diagnosis field. That is how insurance
works -- the schedule is keyed on the coded diagnosis -- and it means
the policy lookup is deterministic even when the claim's wording is
garbled by OCR. The alternative, matching on the diagnosis *text*,
would make coverage depend on how well the OCR read a line, which is
the wrong coupling.

The consequence is worth stating: the policy stage inherits the ICD
classifier's mistakes. If the classifier picks the wrong code, the
lookup uses the wrong schedule. That is why M5's confusion matrix
and M6's coverage accuracy are reported together rather than
separately -- the errors compound.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from meddoc.rag.index import CoverageDecision, PolicyIndex

if TYPE_CHECKING:
    from meddoc.validate.schemas import ValidationContext


class PolicyStage:
    """Answers coverage questions from the policy corpus.

    The index is built once and shared. Building it embeds every
    chunk, which is a few seconds of work -- doing that per claim
    would dominate the pipeline's runtime.
    """

    def __init__(self, index: PolicyIndex) -> None:
        self.index = index

    @classmethod
    def from_corpus_path(
        cls, path: Path | str, *, embed: bool = False
    ) -> PolicyStage:
        """Load and index the policy corpus."""
        return cls(PolicyIndex.from_path(path, embed=embed))

    @classmethod
    def default(cls) -> PolicyStage:
        """The index over the project's generated policy corpus."""
        from meddoc.common.config import get_settings

        settings = get_settings()
        return cls.from_corpus_path(settings.data_dir / "policies" / "corpus.json")

    def annotate(self, ctx: ValidationContext) -> ValidationContext:
        """Populate ``ctx.coverage_by_item`` from the policy corpus.

        The context is mutated in place and returned, so this reads
        naturally in a pipeline::

            ctx = stage.annotate(ctx)

        If the claim has no ICD code, the coverage map stays empty and
        the coverage rules simply do not fire -- the same graceful
        degradation the M4 seams were designed for.
        """
        code = (ctx.icd10_code or "").strip().upper()
        if not code:
            return ctx

        items = [
            (item.code.strip().upper(), item.name)
            for item in ctx.claim.billed_items
        ]
        ctx.coverage_by_item = self.index.coverage_map(code, items)
        return ctx

    def decide(
        self, icd10_code: str, item_code: str, item_name: str
    ) -> CoverageDecision:
        """The policy's answer about one item, without a context."""
        return self.index.coverage_for(icd10_code, item_code, item_name)

    def explain(
        self, icd10_code: str, item_code: str, item_name: str
    ) -> str:
        """A one-paragraph explanation with the citation attached.

        This is what the Streamlit UI will show a reviewer, and what
        an appeals team would paste into a response letter.
        """
        decision = self.decide(icd10_code, item_code, item_name)
        if decision.status == "covered":
            head = f"{item_name} ({item_code}) is covered for {icd10_code}."
        elif decision.status == "excluded":
            head = (
                f"{item_name} ({item_code}) is excluded for {icd10_code} "
                f"and the claim is rejected."
            )
        else:
            head = (
                f"{item_name} ({item_code}) is not listed as covered or "
                f"excluded for {icd10_code}; the claim goes to review."
            )

        if not decision.citations:
            return head
        return head + "\n\n" + "\n".join(decision.citations)


__all__ = ["PolicyStage"]
