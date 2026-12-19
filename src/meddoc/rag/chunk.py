"""Chunking the policy corpus.

What a chunk is
---------------
A policy document here is short -- a title, a section heading, and a
paragraph. Chunking a document that is already one paragraph sounds
like overkill, and it would be, if we only wanted to search prose.

We do not. The output of this stage is not "some text an LLM might
read"; it is a **retrievable unit that a rule can cite**. A claims
auditor who rejects a claim needs to know *which sentence* said so. So
a chunk has to be small enough to point at and big enough to stand on
its own, and it has to carry its provenance -- document id, section,
and the exact text -- all the way through to the finding.

The unit
---------
We split on **sentences**, then group adjacent sentences into chunks
up to a character budget. Splitting on sentences rather than on
characters matters for a reason that is easy to miss: a character
split can cut a policy sentence in half, and then a retrieved chunk
says "...payable only by the member" with no subject. The citation a
reviewer sees would not support the decision.

For a document this short, most chunks end up being one sentence --
which is exactly right for citation purposes.

Why not one chunk per document?
-------------------------------
Because the corpus has two sections per policy, and they say opposite
things. "Section 2: Covered Investigations" lists what *is* covered;
"Section 3: Exclusions" lists what is *not*. A single chunk containing
both would retrieve the exclusion text when asked about coverage, and
the rule engine would need to parse prose to work out which half
applied. Splitting by section keeps the distinction structural.

Design trade-off
----------------
Splitting finer makes citations sharper but retrieval noisier: a
one-sentence chunk has fewer words to match on, so it ranks worse.
Splitting coarser ranks better but cites worse. We pick sentences
with a small character budget, which favours sharp citations -- this
is a claims system, where "why was this rejected?" must always have a
defensible answer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Sentence end: a period, question mark or exclamation followed by
# whitespace and a capital or a digit. The capital requirement avoids
# splitting on "U.S." or "Dr." mid-abbreviation.
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")

# A single capital letter followed by a period is an initial, not the
# end of a sentence: "H. Pylori Stool Antigen" and "C. Reactive
# Protein" are test names, and splitting them would truncate the
# policy's covered list to "H" and "C".
_INITIAL = re.compile(r"(?<=\b[A-Z])\.")

# An abbreviation that must not end a sentence.
_ABBREVIATIONS = (
    "Dr",
    "Mr",
    "Mrs",
    "Ms",
    "Prof",
    "St",
    "No",
    "vs",
    "etc",
    "e.g",
    "i.e",
)


@dataclass(frozen=True)
class PolicyChunk:
    """One retrievable, citable unit of a policy document."""

    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    # Which ICD-10 code this chunk is about, if any. General
    # sections have none.
    icd10_code: str | None = None
    # "covered", "excluded" or None (general guidance).
    coverage: str | None = None
    # The tests this chunk names, if it names any.
    tests: tuple[str, ...] = field(default_factory=tuple)
    metadata: dict[str, str] = field(default_factory=dict)

    def citation(self) -> str:
        """A human-readable reference for a finding or an answer."""
        return f"{self.doc_id} / {self.section}: {self.text}"

    def to_dict(self) -> dict[str, object]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "title": self.title,
            "section": self.section,
            "text": self.text,
            "icd10_code": self.icd10_code,
            "coverage": self.coverage,
            "tests": list(self.tests),
        }


def split_sentences(text: str) -> list[str]:
    """Split a paragraph into sentences.

    We protect a small set of common abbreviations so that "Dr Smith
    reviewed the results" does not become two sentences.

    Single-letter initials ("H. Pylori") are protected too. That case
    matters more than it looks: the policy's covered list is a
    comma-separated list of test names, and several of them start with
    an initial. Truncating "H. Pylori Stool Antigen" to "H" silently
    drops a test from the schedule -- and a dropped test reads as
    "not covered", which would push a legitimate claim into review.
    """
    if not text.strip():
        return []

    protected = text
    placeholders: dict[str, str] = {}
    for index, abbreviation in enumerate(_ABBREVIATIONS):
        token = f"\x00{index}\x00"
        pattern = re.compile(rf"\b{re.escape(abbreviation)}\.")
        if pattern.search(protected):
            placeholders[token] = abbreviation
            protected = pattern.sub(token, protected)

    # Initials get their own placeholder namespace so they do not
    # collide with the abbreviation tokens above.
    initial_tokens: list[str] = []

    def _stash_initial(match: re.Match[str]) -> str:
        token = f"\x01{len(initial_tokens)}\x01"
        initial_tokens.append(match.group(0))
        return token

    protected = _INITIAL.sub(_stash_initial, protected)

    parts = _SENTENCE_BOUNDARY.split(protected)
    sentences: list[str] = []
    for part in parts:
        sentence = part.strip()
        for token, abbreviation in placeholders.items():
            sentence = sentence.replace(token, f"{abbreviation}.")
        for index, initial in enumerate(initial_tokens):
            sentence = sentence.replace(f"\x01{index}\x01", initial)
        if sentence:
            sentences.append(sentence)
    return sentences


def chunk_policy(
    doc_id: str,
    title: str,
    section: str,
    text: str,
    *,
    max_chars: int = 400,
) -> list[PolicyChunk]:
    """Split one policy section into citable chunks.

    Adjacent sentences are grouped while they fit in ``max_chars``,
    because a two-sentence chunk often reads better than two
    one-sentence chunks and is still small enough to cite.
    """
    sentences = split_sentences(text)
    if not sentences:
        return []

    chunks: list[PolicyChunk] = []
    current: list[str] = []
    current_length = 0

    def flush() -> None:
        if not current:
            return
        index = len(chunks)
        chunks.append(
            PolicyChunk(
                chunk_id=f"{doc_id}:{section.split(':')[0].strip().lower()}:{index}",
                doc_id=doc_id,
                title=title,
                section=section,
                text=" ".join(current),
            )
        )
        current.clear()

    for sentence in sentences:
        addition = len(sentence) + (1 if current else 0)
        if current and current_length + addition > max_chars:
            flush()
            current_length = 0
            addition = len(sentence)
        current.append(sentence)
        current_length += addition

    flush()
    return chunks


__all__ = ["PolicyChunk", "chunk_policy", "split_sentences"]
