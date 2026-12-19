"""Tests for the policy retrieval layer (M6).

The property under test is not "does the search return something".
It is: **does every coverage decision come with the sentence that
produced it, and does the decision match what the policy actually
says?**

Three things are worth pinning down:

1. The tri-state decision. ``covered`` / ``excluded`` / ``not_listed``
   are three different situations with two different consequences
   (reject vs review). A boolean cannot express the third.
2. The parser does not silently truncate a list. This is the bug
   class that cost us a 0.37 accuracy drop once -- see
   ``test_a_test_name_with_an_initial_is_not_truncated``.
3. The citation is real: it names a document, a section, and text
   that actually contains the claim being made.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from meddoc.rag.chunk import chunk_policy, split_sentences
from meddoc.rag.index import (
    CoverageDecision,
    PolicyIndex,
    _normalise_test_name,
)
from meddoc.rag.stage import PolicyStage

CORPUS_PATH = Path("data/policies/corpus.json")


# --- fixtures ----------------------------------------------------------------


def make_lab():
    """A minimal lab report.

    The coverage rules never look at the lab, but ``ValidationContext``
    requires one -- and a rule is only testable if the fixture is
    cheap to build.
    """
    from meddoc.extract.schemas import ExtractedLab

    return ExtractedLab(
        patient="Jean Warren",
        mrn="MRN478998",
        report_date="2026-04-25",
        provider="Sunrise Family Clinic",
        extractor="test",
        results=[],
    )


def make_claim(**overrides):
    from meddoc.extract.schemas import ExtractedClaim

    defaults = dict(
        claim_id="C-0001",
        claim_date="2026-04-25",
        patient="Jean Warren",
        member_id="MEM480047",
        provider="Sunrise Family Clinic",
        diagnosis_text="Type 2 diabetes mellitus",
        icd10_code="E11",
        extractor="test",
        total_amount=100.0,
        billed_items=[],
    )
    defaults.update(overrides)
    return ExtractedClaim(**defaults)


@pytest.fixture(scope="module")
def index() -> PolicyIndex:
    if not CORPUS_PATH.exists():
        pytest.skip("policy corpus not generated; run `make data`")
    return PolicyIndex.from_path(CORPUS_PATH)


@pytest.fixture(scope="module")
def stage() -> PolicyStage:
    if not CORPUS_PATH.exists():
        pytest.skip("policy corpus not generated; run `make data`")
    return PolicyStage.from_corpus_path(CORPUS_PATH)


# --- chunking ----------------------------------------------------------------


def test_split_sentences_keeps_abbreviations_intact() -> None:
    text = "Dr Smith reviewed the results. The claim was paid."
    assert split_sentences(text) == ["Dr Smith reviewed the results.", "The claim was paid."]


def test_split_sentences_keeps_single_letter_initials_intact() -> None:
    """``H. Pylori`` is a test name, not two sentences.

    This is not cosmetic. The policy's covered list is a
    comma-separated list of test names, and several start with an
    initial. Splitting there truncates the list, and a truncated list
    reads as "not covered" -- which pushes a legitimate claim into
    review.
    """
    text = "Covered without prior authorisation: H. Pylori Stool Antigen, C. Reactive Protein."
    assert split_sentences(text) == [text]


def test_chunk_policy_splits_into_citable_units() -> None:
    """Adjacent sentences are grouped, but the budget is respected.

    Grouping is deliberate: a two-sentence chunk reads better than
    two one-sentence chunks and is still small enough to cite. The
    character budget is what stops a long paragraph becoming one
    unciteable blob.
    """
    text = "HbA1c is covered. Lipid Profile is covered. Chest X-Ray is not covered."
    chunks = chunk_policy("policy_01", "Schedule", "Section 2: Covered Investigations", text)
    assert len(chunks) == 1
    assert chunks[0].text == text

    # With a tight budget the same text splits.
    tight = chunk_policy(
        "policy_01",
        "Schedule",
        "Section 2: Covered Investigations",
        text,
        max_chars=30,
    )
    assert len(tight) == 3
    for chunk in tight:
        assert chunk.doc_id == "policy_01"
        assert chunk.section.startswith("Section 2")
        assert chunk.citation().startswith("policy_01 / Section 2")


def test_a_chunk_carries_its_provenance() -> None:
    chunks = chunk_policy("policy_07", "Gastritis", "Section 3: Exclusions", "MRI Brain is not covered.")
    assert chunks
    payload = chunks[0].to_dict()
    assert payload["doc_id"] == "policy_07"
    assert payload["section"] == "Section 3: Exclusions"
    assert "MRI Brain" in payload["text"]


# --- the parser ---------------------------------------------------------------


def test_a_test_name_with_an_initial_is_not_truncated(index: PolicyIndex) -> None:
    """``H. Pylori Stool Antigen`` must survive the parser intact.

    Regression test. The first implementation used a regex whose
    terminator was ``\\.\\s`` -- the first period followed by a space.
    That fires on the period in "H." and truncates the K29 covered
    list to ``("Complete Blood Count", "H")``.

    The failure mode is nasty because it is silent: the policy still
    *looks* parsed, the schedule just quietly stops covering two
    tests, and every claim billing them is routed to review for no
    reason.
    """
    facts = [f for f in index.facts if f.icd10_code == "K29" and f.kind == "covered"]
    assert facts, "expected a covered fact for K29"
    assert "H. Pylori Stool Antigen" in facts[0].tests
    assert "Liver Function Test" in facts[0].tests
    assert len(facts[0].tests) == 3


def test_every_covered_list_is_complete(index: PolicyIndex) -> None:
    """No covered list may be shorter than the catalogue's typical tests."""
    from meddoc.datagen.catalog import DIAGNOSES

    for diagnosis in DIAGNOSES:
        facts = [
            f for f in index.facts if f.icd10_code == diagnosis.code and f.kind == "covered"
        ]
        assert facts, f"no covered fact for {diagnosis.code}"
        assert len(facts[0].tests) == len(diagnosis.typical_tests), (
            f"{diagnosis.code}: parsed {facts[0].tests} "
            f"but the catalogue lists {diagnosis.typical_tests}"
        )


def test_the_excluded_list_is_also_complete(index: PolicyIndex) -> None:
    from meddoc.datagen.catalog import DIAGNOSES

    for diagnosis in DIAGNOSES:
        facts = [
            f for f in index.facts if f.icd10_code == diagnosis.code and f.kind == "excluded"
        ]
        assert facts, f"no excluded fact for {diagnosis.code}"
        assert set(facts[0].tests) == set(diagnosis.excluded_tests)


# --- the tri-state decision --------------------------------------------------


def test_a_covered_item_is_covered(index: PolicyIndex) -> None:
    decision = index.coverage_for("E11", "LAB-HBA1C", "HbA1c")
    assert decision.status == "covered"
    assert decision.is_covered
    assert not decision.is_excluded
    assert decision.citations


def test_an_excluded_item_is_excluded(index: PolicyIndex) -> None:
    decision = index.coverage_for("E11", "PROC-MRI-BRAIN", "MRI Brain")
    assert decision.status == "excluded"
    assert decision.is_excluded
    assert decision.citations


def test_an_unlisted_item_is_not_listed(index: PolicyIndex) -> None:
    """The third state -- and the reason the decision is not a bool.

    Vitamin D is neither covered nor excluded for asthma. The policy
    is silent, and silence is not permission to reject.
    """
    decision = index.coverage_for("J45", "LAB-VITD", "Vitamin D")
    assert decision.status == "not_listed"
    assert not decision.is_covered
    assert not decision.is_excluded


def test_an_exclusion_outranks_a_covered_list(index: PolicyIndex) -> None:
    """If a policy both covers and excludes an item, exclusion wins."""
    decision = index.coverage_for("I10", "LAB-HBA1C", "HbA1c")
    assert decision.status == "excluded"


def test_a_citation_names_the_document_and_the_section(index: PolicyIndex) -> None:
    decision = index.coverage_for("E11", "PROC-MRI-BRAIN", "MRI Brain")
    assert decision.citations
    citation = decision.citations[0]
    assert "policy_" in citation
    assert "Section" in citation
    # The citation must actually contain the sentence it cites.
    assert "not covered" in citation


def test_name_matching_ignores_case_and_punctuation() -> None:
    assert _normalise_test_name("Chest X-Ray") == _normalise_test_name("chest x ray")
    assert _normalise_test_name("C-Reactive Protein") == _normalise_test_name("c reactive protein")


def test_name_matching_drops_filler_words() -> None:
    assert _normalise_test_name("the CBC test") == _normalise_test_name("CBC")


# --- the coverage map ---------------------------------------------------------


def test_the_coverage_map_covers_every_billed_item(index: PolicyIndex) -> None:
    items = [("LAB-HBA1C", "HbA1c"), ("PROC-MRI-BRAIN", "MRI Brain"), ("LAB-VITD", "Vitamin D")]
    coverage = index.coverage_map("E11", items)
    assert set(coverage) == {"LAB-HBA1C", "PROC-MRI-BRAIN", "LAB-VITD"}
    assert all(isinstance(d, CoverageDecision) for d in coverage.values())


def test_the_stage_annotates_a_context(stage: PolicyStage) -> None:
    from meddoc.extract.schemas import ExtractedBilledItem
    from meddoc.validate.schemas import ValidationContext

    claim = make_claim(
        total_amount=950.0,
        billed_items=[
            ExtractedBilledItem(code="LAB-HBA1C", name="HbA1c", amount=50.0),
            ExtractedBilledItem(code="PROC-MRI-BRAIN", name="MRI Brain", amount=900.0),
        ],
    )
    ctx = ValidationContext(lab=make_lab(), claim=claim, icd10_code="E11")
    stage.annotate(ctx)
    assert ctx.coverage_by_item["LAB-HBA1C"].status == "covered"
    assert ctx.coverage_by_item["PROC-MRI-BRAIN"].status == "excluded"


def test_the_stage_degrades_gracefully_without_an_icd_code(stage: PolicyStage) -> None:
    """No ICD code means no coverage map, and no crash.

    This is the seam the M5/M6 design promised: the coverage rules
    simply do not fire until an upstream stage supplies a code.
    """
    from meddoc.extract.schemas import ExtractedBilledItem
    from meddoc.validate.schemas import ValidationContext

    claim = make_claim(
        icd10_code=None,
        total_amount=50.0,
        billed_items=[ExtractedBilledItem(code="LAB-HBA1C", name="HbA1c", amount=50.0)],
    )
    ctx = ValidationContext(lab=make_lab(), claim=claim)
    stage.annotate(ctx)
    assert ctx.coverage_by_item == {}


def test_the_stage_explains_a_decision_with_its_citation(stage: PolicyStage) -> None:
    explanation = stage.explain("E11", "PROC-MRI-BRAIN", "MRI Brain")
    assert "excluded" in explanation
    assert "policy_" in explanation


# --- the rules see the coverage map ------------------------------------------


def test_the_coverage_rule_rejects_an_excluded_item() -> None:
    from meddoc.extract.schemas import ExtractedBilledItem
    from meddoc.validate.rules import rule_coverage
    from meddoc.validate.schemas import ValidationContext

    claim = make_claim(
        total_amount=900.0,
        billed_items=[ExtractedBilledItem(code="PROC-MRI-BRAIN", name="MRI Brain", amount=900.0)],
    )
    ctx = ValidationContext(
        lab=make_lab(),
        claim=claim,
        icd10_code="E11",
        coverage_by_item={
            "PROC-MRI-BRAIN": CoverageDecision(
                code="PROC-MRI-BRAIN",
                name="MRI Brain",
                status="excluded",
                citations=["policy_01 / Section 3: ..."],
            )
        },
    )
    findings = rule_coverage(ctx)
    assert len(findings) == 1
    assert findings[0].severity.label == "REJECT"
    assert findings[0].detail["citations"]


def test_the_unsupported_rule_reviews_an_unlisted_item() -> None:
    from meddoc.extract.schemas import ExtractedBilledItem
    from meddoc.validate.rules import rule_unsupported_test
    from meddoc.validate.schemas import ValidationContext

    claim = make_claim(
        total_amount=90.0,
        billed_items=[ExtractedBilledItem(code="LAB-VITD", name="Vitamin D", amount=90.0)],
    )
    ctx = ValidationContext(
        lab=make_lab(),
        claim=claim,
        icd10_code="E11",
        coverage_by_item={
            "LAB-VITD": CoverageDecision(
                code="LAB-VITD", name="Vitamin D", status="not_listed"
            )
        },
    )
    findings = rule_unsupported_test(ctx)
    assert len(findings) == 1
    # Review, not reject: the policy is silent, and silence is not
    # a prohibition.
    assert findings[0].severity.label == "WARN"


def test_the_coverage_rules_are_dormant_without_a_coverage_map() -> None:
    from meddoc.extract.schemas import ExtractedBilledItem
    from meddoc.validate.rules import rule_coverage, rule_unsupported_test
    from meddoc.validate.schemas import ValidationContext

    claim = make_claim(
        total_amount=900.0,
        billed_items=[ExtractedBilledItem(code="PROC-MRI-BRAIN", name="MRI Brain", amount=900.0)],
    )
    ctx = ValidationContext(lab=make_lab(), claim=claim, icd10_code="E11")
    assert rule_coverage(ctx) == []
    assert rule_unsupported_test(ctx) == []
