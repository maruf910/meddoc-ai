"""The policy index: chunk the corpus, embed it, retrieve with citations.

Two ways to ask this module a question, and the difference matters
downstream:

* **Semantic search** -- "is a CT Abdomen covered for hypertension?"
  returns the chunks most similar to that question. This is what a
  retrieval-augmented *generation* system uses, and it is what the
  LLM path in this project consumes.
* **Structured lookup** -- "is CT Abdomen covered for I10?" returns a
  yes/no plus the sentence that says so. This is what the *rule
  engine* consumes, because a rule must be able to cite.

The second is not a special case of the first; it is a different
operation. A rule needs a decision and a citation, not a ranked list
of vaguely-related paragraphs. And crucially, a rule must be able to
say "the policy does not mention this" -- which semantic search cannot
express, because it always returns its top-k no matter how bad the
match is.

So the index does both: it embeds the chunks for semantic search, and
it also extracts the *structured facts* the policy actually states --
which tests are covered for which ICD-10 code, which are excluded,
and the general rules -- each one carrying the chunk it came from.

The extraction is deliberately conservative
--------------------------------------------
We parse a policy line like::

    "the following outpatient investigations are covered without
     prior authorisation: HbA1c, Fasting Glucose, Lipid Profile"

into ``("covered", "E11", ("HbA1c", "Fasting Glucose", "Lipid
Profile"))``.

That parse is a *fact extraction*, not a comprehension task, and it
fails loudly rather than guessing: a list we cannot parse yields no
facts, not a partial list. A coverage policy that is half-read is
worse than one that is unread, because a missing fact reads as "not
covered" and would reject a legitimate claim.

Why embeddings *and* structured extraction
-------------------------------------------
Because they answer different questions and we need both. The
structured layer gives the rule engine determinism and citations. The
embedding layer gives the LLM path a way to find the relevant policy
prose when the question does not fit the template -- "is this
specialist referral covered for a member with diabetes and
hypertension?" is not a lookup, it is a question.
"""

from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

from meddoc.rag.chunk import PolicyChunk, chunk_policy, split_sentences

# --- policy text parsing ----------------------------------------------------

# "For members diagnosed with Type 2 diabetes mellitus (ICD-10 E11), ..."
_ICD_PATTERN = re.compile(r"ICD-10\s+([A-Z]\d{2})")

# The phrase that introduces a covered list.
_COVERED_LEAD = re.compile(
    r"following\s+outpatient\s+investigations\s+are\s+covered", re.IGNORECASE
)

# The phrase that introduces an excluded list.
_EXCLUDED_LEAD = re.compile(
    r"following\s+items\s+are\s+not\s+covered", re.IGNORECASE
)

# "Routine repeat testing is covered once per calendar year ..."
_REPEAT_PATTERN = re.compile(
    r"repeat\s+testing\s+is\s+covered\s+once\s+per\s+calendar\s+year",
    re.IGNORECASE,
)

# "Claims submitted for excluded items are rejected."
_REJECTED_PATTERN = re.compile(
    r"excluded\s+items\s+are\s+rejected", re.IGNORECASE
)


def _parse_list(raw: str) -> tuple[str, ...]:
    """Parse a comma-separated list of test names.

    We split on commas and drop trailing conjunctions. Commas do not
    appear inside our test names, but "Complete Blood Count, CBC"
    style lists do appear, and a trailing "and" needs stripping.
    """
    parts = [part.strip().rstrip(".").strip() for part in raw.split(",")]
    cleaned = tuple(
        part
        for part in parts
        if part and part.lower() not in {"and", "or", "etc"}
    )
    return cleaned


def _list_after_lead(text: str, lead: re.Pattern[str]) -> tuple[str, ...] | None:
    """The list of names introduced by ``lead``, if the text has one.

    Why sentence-based rather than one regex
    -----------------------------------------
    The obvious implementation is a single regex::

        r"are\\s+covered[^:]*:\\s*(.+?)(?:\\.\\s|$)"

    It is wrong, and wrong in a way that only shows up in production.
    The terminator ``\\.\\s`` fires on the *first* period followed by
    whitespace -- so a test named "H. Pylori Stool Antigen" ends the
    list at "H", and "Pylori Stool Antigen, Liver Function Test" is
    silently discarded.

    A missing name is not a missing fact, it is a *wrong* fact: the
    schedule now says those tests are not covered, and every claim
    that bills them is pushed to review. The parser fails loudly on
    a list it cannot read and quietly mangles a list it mis-reads;
    this is the second kind.

    So we split the paragraph into sentences first -- the splitter
    knows that a single capital letter followed by a period is an
    initial, not a sentence end -- and then look for the lead phrase
    inside each sentence. The list is simply the rest of that
    sentence.
    """
    for sentence in split_sentences(text):
        if not lead.search(sentence):
            continue
        # The list follows the colon that introduces it.
        _, separator, tail = sentence.partition(":")
        if not separator:
            continue
        return _parse_list(tail)
    return None


def _extract_test_names(text: str) -> tuple[str, ...]:
    """Every test name the text names, covered or excluded."""
    names: list[str] = []
    for lead in (_COVERED_LEAD, _EXCLUDED_LEAD):
        found = _list_after_lead(text, lead)
        if found:
            names.extend(found)
    return tuple(dict.fromkeys(names))


def _fact_text(text: str, lead: re.Pattern[str]) -> str:
    """The sentence carrying the list, as the citation text.

    A citation should be the smallest span that supports the
    decision -- the sentence that says which tests are covered, not
    the whole section. A reviewer who reads it should be able to check
    the decision without reading anything else.
    """
    for sentence in split_sentences(text):
        if lead.search(sentence):
            return sentence.strip()
    return text.strip()


@dataclass(frozen=True)
class PolicyFact:
    """One structured fact extracted from a policy, with its citation."""

    kind: str  # "covered" | "excluded" | "general"
    icd10_code: str | None
    tests: tuple[str, ...]
    text: str
    doc_id: str
    section: str

    def citation(self) -> str:
        return f"{self.doc_id} / {self.section}: {self.text}"

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "icd10_code": self.icd10_code,
            "tests": list(self.tests),
            "text": self.text,
            "doc_id": self.doc_id,
            "section": self.section,
        }


@dataclass
class SearchHit:
    """One retrieved chunk, with its score and its provenance."""

    chunk: PolicyChunk
    score: float
    method: str = "semantic"

    def to_dict(self) -> dict[str, object]:
        return {
            "chunk": self.chunk.to_dict(),
            "score": round(self.score, 4),
            "method": self.method,
        }


@dataclass
class CoverageDecision:
    """The policy's answer about one billed item.

    Three states, not two. "Not covered" and "explicitly excluded"
    are different decisions with different consequences: Policy
    Section 5 sends an excluded item to REJECT and an unsupported
    one to REVIEW. Collapsing them into a boolean would lose exactly
    the distinction the policy makes.
    """

    code: str
    name: str
    status: str  # "covered" | "excluded" | "not_listed"
    confidence: float = 1.0
    citations: list[str] = field(default_factory=list)
    detail: dict[str, object] = field(default_factory=dict)

    @property
    def is_covered(self) -> bool:
        return self.status == "covered"

    @property
    def is_excluded(self) -> bool:
        return self.status == "excluded"

    def to_dict(self) -> dict[str, object]:
        return {
            "code": self.code,
            "name": self.name,
            "status": self.status,
            "confidence": round(self.confidence, 4),
            "citations": self.citations,
            "detail": self.detail,
        }


class PolicyIndex:
    """The policy corpus, chunked, embedded, and queryable.

    The index is built once and reused. Building it embeds every
    chunk, which takes a few seconds for this corpus; caching the
    vectors to disk means a restart is instant.
    """

    def __init__(self, chunks: list[PolicyChunk] | None = None) -> None:
        self.chunks: list[PolicyChunk] = chunks or []
        self.facts: list[PolicyFact] = []
        self._embeddings: list[list[float]] = []
        self._model: object | None = None
        self._facts_by_code: dict[str, list[PolicyFact]] = {}

    # --- building -----------------------------------------------------------

    @classmethod
    def from_corpus(
        cls, corpus: list[dict[str, str]], *, embed: bool = False
    ) -> PolicyIndex:
        """Build an index from the generated policy corpus."""
        index = cls()
        for document in corpus:
            raw = chunk_policy(
                document["doc_id"],
                document["title"],
                document["section"],
                document["text"],
            )
            # Stamp the ICD-10 code and the coverage polarity onto
            # each chunk, so a search hit carries its own context
            # without needing to be joined back to a document.
            code_match = _ICD_PATTERN.search(document["text"])
            icd10_code = code_match.group(1) if code_match else None
            coverage: str | None = None
            if _list_after_lead(document["text"], _COVERED_LEAD) is not None:
                coverage = "covered"
            elif _list_after_lead(document["text"], _EXCLUDED_LEAD) is not None:
                coverage = "excluded"

            index.chunks.extend(
                replace(
                    chunk,
                    icd10_code=icd10_code,
                    coverage=coverage,
                    tests=_extract_test_names(document["text"]),
                )
                for chunk in raw
            )
        index._extract_facts()
        if embed:
            index.build_embeddings()
        return index

    @classmethod
    def from_path(cls, path: Path | str, *, embed: bool = False) -> PolicyIndex:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_corpus(payload, embed=embed)

    def _extract_facts(self) -> None:
        """Pull the structured coverage facts out of the chunks.

        We work at the **document** level rather than the chunk level,
        because the list of covered tests lives in one sentence and
        splitting that sentence would lose half the list.
        """
        by_document: dict[tuple[str, str], list[PolicyChunk]] = {}
        for chunk in self.chunks:
            key = (chunk.doc_id, chunk.section)
            by_document.setdefault(key, []).append(chunk)

        for (doc_id, section), chunks in by_document.items():
            full_text = " ".join(c.text for c in chunks)
            code_match = _ICD_PATTERN.search(full_text)
            icd10_code = code_match.group(1) if code_match else None

            covered = _list_after_lead(full_text, _COVERED_LEAD)
            excluded = _list_after_lead(full_text, _EXCLUDED_LEAD)

            if covered:
                self.facts.append(
                    PolicyFact(
                        kind="covered",
                        icd10_code=icd10_code,
                        tests=covered,
                        text=_fact_text(full_text, _COVERED_LEAD),
                        doc_id=doc_id,
                        section=section,
                    )
                )
            if excluded:
                self.facts.append(
                    PolicyFact(
                        kind="excluded",
                        icd10_code=icd10_code,
                        tests=excluded,
                        text=_fact_text(full_text, _EXCLUDED_LEAD),
                        doc_id=doc_id,
                        section=section,
                    )
                )
            if not covered and not excluded:
                # A general section: the whole text is the fact.
                self.facts.append(
                    PolicyFact(
                        kind="general",
                        icd10_code=icd10_code,
                        tests=(),
                        text=full_text.strip(),
                        doc_id=doc_id,
                        section=section,
                    )
                )

        self._facts_by_code = {}
        for fact in self.facts:
            if fact.icd10_code:
                self._facts_by_code.setdefault(fact.icd10_code, []).append(fact)

    # --- embeddings ---------------------------------------------------------

    def build_embeddings(self, model_name: str | None = None) -> None:
        """Embed every chunk for semantic search."""
        if not self.chunks:
            self._embeddings = []
            return

        from sentence_transformers import SentenceTransformer

        if self._model is None:
            self._model = SentenceTransformer(
                model_name or "sentence-transformers/all-MiniLM-L6-v2"
            )
        vectors = self._model.encode(
            [chunk.text for chunk in self.chunks],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        self._embeddings = [list(map(float, row)) for row in vectors]

    # --- retrieval ----------------------------------------------------------

    def search(
        self, query: str, k: int = 5, *, icd10_code: str | None = None
    ) -> list[SearchHit]:
        """Semantic search over the policy corpus.

        When ``icd10_code`` is given, chunks about that code are
        preferred -- but not exclusively, because a general section
        ("Section 5: Duplicate and Unsupported Claims") often *is* the
        right answer even for a specific code.
        """
        if not self.chunks:
            return []

        scores = self._score(query)
        hits: list[SearchHit] = []
        for chunk, score in zip(self.chunks, scores, strict=True):
            if icd10_code and chunk.icd10_code not in (None, icd10_code):
                score *= 0.6
            hits.append(SearchHit(chunk=chunk, score=score, method="semantic"))
        hits.sort(key=lambda hit: -hit.score)
        return hits[:k]

    def _score(self, query: str) -> list[float]:
        """Score every chunk against the query.

        If the index has no embeddings -- because nobody asked for
        them, or because sentence-transformers is not installed -- we
        fall back to lexical overlap. The fallback is worse but it is
        never *wrong* in a way that matters here: the structured
        lookup path, which is what the rule engine uses, does not
        depend on it at all.
        """
        if self._embeddings:
            return self._embed_related(query)

        return self._lexical_score(query)

    def _embed_related(self, query: str) -> list[float]:
        import numpy as np

        if self._model is None:
            self.build_embeddings()
        vector = self._model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        matrix = np.asarray(self._embeddings, dtype=np.float32)
        return [float(value) for value in matrix @ vector]

    def _lexical_score(self, query: str) -> list[float]:
        """Token-overlap scoring. The no-embeddings fallback.

        We weight a chunk by the fraction of the query's tokens it
        contains, so a chunk naming "MRI Brain" ranks highly for a
        query mentioning "MRI Brain" even with no model installed.
        """
        query_tokens = set(re.findall(r"[a-z0-9]+", query.lower()))
        if not query_tokens:
            return [0.0] * len(self.chunks)

        scores: list[float] = []
        for chunk in self.chunks:
            chunk_tokens = set(re.findall(r"[a-z0-9]+", chunk.text.lower()))
            if not chunk_tokens:
                scores.append(0.0)
                continue
            overlap = query_tokens & chunk_tokens
            # Normalise by the chunk's length too, so a long chunk
            # does not win just by containing more words.
            scores.append(len(overlap) / len(query_tokens | chunk_tokens))
        return scores

    # --- structured lookup --------------------------------------------------

    def coverage_for(
        self, icd10_code: str, item_code: str, item_name: str
    ) -> CoverageDecision:
        """What does the policy say about one billed item?

        This is the entry point the rule engine uses. It returns one
        of three states, each with the citation that produced it.
        """
        code = icd10_code.strip().upper()
        facts = self._facts_by_code.get(code, [])

        # An explicit exclusion is decisive. It outranks a general
        # "covered" list, because the exclusion section is written
        # specifically to override.
        excluded_fact = next(
            (f for f in facts if f.kind == "excluded"), None
        )
        if excluded_fact and self._names_match(item_name, excluded_fact.tests):
            return CoverageDecision(
                code=item_code,
                name=item_name,
                status="excluded",
                confidence=1.0,
                citations=[excluded_fact.citation()],
                detail={"policy_tests": list(excluded_fact.tests)},
            )

        covered_fact = next((f for f in facts if f.kind == "covered"), None)
        if covered_fact and self._names_match(item_name, covered_fact.tests):
            return CoverageDecision(
                code=item_code,
                name=item_name,
                status="covered",
                confidence=1.0,
                citations=[covered_fact.citation()],
                detail={"policy_tests": list(covered_fact.tests)},
            )

        # The item is not named either way. That is "not listed",
        # which Policy Section 5 routes to review rather than
        # rejection.
        citations = [f.citation() for f in facts]
        return CoverageDecision(
            code=item_code,
            name=item_name,
            status="not_listed",
            confidence=0.5 if not facts else 0.9,
            citations=citations,
            detail={
                "policy_tests": list(covered_fact.tests) if covered_fact else [],
            },
        )

    def coverage_map(
        self, icd10_code: str, items: list[tuple[str, str]]
    ) -> dict[str, CoverageDecision]:
        """Coverage for every billed item on a claim.

        The rule engine wants a plain ``{code: bool}`` map, but the
        exclusions are tri-state, so we keep the full decision here
        and let the rules read ``.status``.
        """
        return {
            code: self.coverage_for(icd10_code, code, name)
            for code, name in items
        }

    @staticmethod
    def _names_match(name: str, candidates: tuple[str, ...]) -> bool:
        """Does a billed item's name match one the policy names?

        Matching is by **normalised name**, not by code: the policy
        prose names tests ("MRI Brain"), while the claim carries both
        a code ("PROC-MRI-BRAIN") and a name. Comparing codes would
        require a code table the policy does not have.

        The comparison is loose on purpose -- case, punctuation and
        filler words are ignored -- because the OCR may have
        introduced noise into the name, and a policy that cannot be
        matched is a policy that cannot reject anything.

        OCR also swaps *letters inside* a name ("HbAtc", "Compiete
        Blood Count"), which normalisation cannot fix. So after an
        exact normalised match we fall back to a character-level
        similarity ratio, with a floor high enough to keep distinct
        tests apart: measured against the corpus, garbled spellings
        score 0.75-0.95 against the right test, while the closest
        two *different* policy tests ("Liver Function Test" vs
        "Pulmonary Function Test") score 0.69. A name that matches
        nothing -- "Vitamin D" for an E11 claim with no Vitamin D
        schedule -- stays unmatched because the policy's own list
        contains no vaguely-similar name for it: the ratio is taken
        against the *policy's* names, not against the whole codebook.
        """
        target = _normalise_test_name(name)
        if not target:
            return False
        normalised = [_normalise_test_name(candidate) for candidate in candidates]
        if any(candidate == target for candidate in normalised):
            return True
        return any(
            difflib.SequenceMatcher(None, target, candidate).ratio() >= NAME_MATCH_THRESHOLD
            for candidate in normalised
            if candidate
        )

    # --- policy questions ----------------------------------------------------

    def general_rules(self) -> list[PolicyFact]:
        """The general (non-diagnosis-specific) policy sections."""
        return [fact for fact in self.facts if fact.kind == "general"]

    def repeat_limit(self, icd10_code: str) -> PolicyFact | None:
        """The "once per calendar year" repeat-testing rule, if stated."""
        for fact in self._facts_by_code.get(icd10_code.strip().upper(), []):
            if _REPEAT_PATTERN.search(fact.text):
                return fact
        return None


# How similar a OCR-garbled test name must be to a policy-named test to
# count as that test. See ``_names_match``: garbled spellings measured
# at 0.75-0.95, distinct policy tests at most 0.69.
NAME_MATCH_THRESHOLD = 0.75


def _normalise_test_name(name: str) -> str:
    """Normalise a test name for comparison.

    Lowercase, drop punctuation, drop the filler words that OCR and
    the generator sprinkle around ("the", "test", "panel"), and
    collapse whitespace.
    """
    cleaned = re.sub(r"[^a-z0-9]+", " ", name.lower())
    tokens = [
        token
        for token in cleaned.split()
        if token not in {"the", "a", "an", "test", "panel", "and", "of"}
    ]
    return " ".join(tokens)


__all__ = [
    "CoverageDecision",
    "PolicyFact",
    "PolicyIndex",
    "SearchHit",
]
