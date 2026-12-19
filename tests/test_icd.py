"""Tests for the M5 ICD-10 classifiers and the benchmark harness."""

from __future__ import annotations

import pytest

from meddoc.icd.base import IcdExample, IcdPrediction

# --------------------------------------------------------------------------
# The prediction contract
# --------------------------------------------------------------------------


def test_prediction_margin_is_the_gap_to_the_runner_up() -> None:
    prediction = IcdPrediction(
        code="E11",
        confidence=0.80,
        alternatives=[("I10", 0.55), ("E78", 0.20)],
    )
    assert prediction.margin == pytest.approx(0.25)


def test_prediction_with_no_alternatives_is_certain() -> None:
    prediction = IcdPrediction(code="E11", confidence=0.9)
    assert prediction.margin == 1.0


def test_is_confident_needs_both_a_high_score_and_a_clear_margin() -> None:
    # High confidence but a near-tie: not safe to auto-code.
    tied = IcdPrediction(
        code="E11", confidence=0.95, alternatives=[("I10", 0.94)]
    )
    assert not tied.is_confident()

    # Comfortable winner.
    clear = IcdPrediction(
        code="E11", confidence=0.95, alternatives=[("I10", 0.40)]
    )
    assert clear.is_confident()

    # Low confidence but a clear winner: still not safe.
    unsure = IcdPrediction(
        code="E11", confidence=0.30, alternatives=[("I10", 0.05)]
    )
    assert not unsure.is_confident()


# --------------------------------------------------------------------------
# The dataset
# --------------------------------------------------------------------------


def test_notes_do_not_name_their_diagnosis() -> None:
    """The disease name must not appear in the note text.

    If it does, the task is trivial and the benchmark measures
    nothing -- this is the mistake the note generator made twice.

    We check for the *disease* names, not every alias. The alias list
    serves the claim form, where naming the condition is correct, and
    it mixes genuine synonyms ("UTI", "Cystitis") with symptom names
    ("Cough", "Acid Reflux"). A note saying "persistent cough" is
    clinical evidence, not a label leak.
    """
    from meddoc.datagen.catalog import DIAGNOSES, ICD_DESCRIPTIONS

    # Aliases that are disease names rather than symptoms.
    symptom_aliases = {
        "cough",
        "high bp",
        "acid reflux",
        "lumbar strain",
        "anxiety",
        "chest infection",
        "low hb",
    }
    disease_aliases = {
        alias.lower()
        for diagnosis in DIAGNOSES
        for alias in diagnosis.aliases
        if alias.lower() not in symptom_aliases
    }
    labels = {label.lower() for label in ICD_DESCRIPTIONS.values()}

    import re

    from meddoc.icd.data import load_notes

    def _normalise(text: str) -> str:
        # Collapse British/American spelling differences, so that
        # "hyperlipidaemia" and "hyperlipidemia" count as the same
        # leak. Both name the condition, so both must be absent.
        return re.sub(r"ae", "a", re.sub(r"ise\b", "ize", text.lower()))

    for example in load_notes():
        lowered = _normalise(example.text)
        for alias in disease_aliases:
            # Word-boundary match: "ida" must not match inside
            # "advised".
            pattern = rf"\b{re.escape(_normalise(alias))}\b"
            assert not re.search(pattern, lowered), (
                f"note {example.note_id} contains the alias {alias!r}"
            )
        for label in labels:
            pattern = rf"\b{re.escape(_normalise(label))}\b"
            assert not re.search(pattern, lowered), (
                f"note {example.note_id} contains the label {label!r}"
            )


def test_notes_contain_shared_vocabulary_across_classes() -> None:
    """If no token is shared between classes, the task is trivial.

    The note generator deliberately mixes in symptoms that several
    diagnoses present with, so the classes overlap and a single
    keyword no longer identifies the diagnosis.
    """
    import re
    from collections import defaultdict

    from meddoc.icd.data import load_notes

    token_classes: dict[str, set[str]] = defaultdict(set)
    for example in load_notes():
        for token in set(re.findall(r"[a-z]{4,}", example.text.lower())):
            token_classes[token].add(example.label)

    shared = {t: c for t, c in token_classes.items() if len(c) > 1}
    # Stopwords alone would satisfy this, so require at least one
    # token that is not pure filler.
    meaningful = {
        t
        for t in shared
        if t
        not in {
            "with", "that", "this", "from", "have", "been", "were", "they",
            "them", "then", "than", "also", "over", "such", "each", "will",
            "after", "before", "plan", "days", "clinic", "review", "patient",
            "follow", "records", "protocol", "consent", "obtained", "discussed",
            "specialist", "medication", "advised", "continue", "presents",
            "attend", "seen", "main", "complaint", "past", "history",
            "examination", "investigations", "consultation", "new",
            "presentation", "noted", "background", "referral", "follow-up",
            "appointment", "preparing", "bloods", "repeated", "months",
            "lifestyle", "advice", "given", "symptomatic",
            "treatment", "safety", "netting", "gp", "interim",
        }
    }
    assert len(meaningful) >= 10, (
        "the note generator has stopped producing shared clinical "
        f"vocabulary (only {len(meaningful)} meaningful shared tokens)"
    )


def test_stratified_split_keeps_every_class_in_both_folds() -> None:
    from meddoc.icd.data import load_notes, stratified_split

    examples = load_notes()
    train, test = stratified_split(examples, test_size=0.2)
    assert {e.label for e in train} == {e.label for e in test}
    assert len(train) + len(test) == len(examples)
    # The split must be deterministic: all three classifiers see the
    # same fold.
    train2, test2 = stratified_split(examples, test_size=0.2)
    assert [e.note_id for e in test] == [e.note_id for e in test2]


# --------------------------------------------------------------------------
# The TF-IDF classifier
# --------------------------------------------------------------------------


def test_tfidf_classifier_fits_and_predicts() -> None:
    from meddoc.icd.tfidf import TfidfIcdClassifier

    examples = [
        IcdExample(text="polyuria polydipsia HbA1c 9.2", label="E11"),
        IcdExample(text="dysuria frequency nitrites positive", label="N39"),
        IcdExample(text="polyuria polydipsia HbA1c 8.4", label="E11"),
        IcdExample(text="dysuria urgency culture positive", label="N39"),
    ]
    classifier = TfidfIcdClassifier().fit(examples)
    prediction = classifier.predict("polyuria and polydipsia, HbA1c 9.9")
    assert prediction.code == "E11"
    assert prediction.confidence > 0.5


def test_tfidf_top_features_are_inspectable() -> None:
    """The model's coefficients are a claim-auditor artefact."""
    from meddoc.icd.tfidf import TfidfIcdClassifier

    # min_df defaults to 2, so every term needs to appear in at least
    # two documents -- hence two examples per class.
    examples = [
        IcdExample(text="polyuria polydipsia HbA1c", label="E11"),
        IcdExample(text="polyuria thirst HbA1c raised", label="E11"),
        IcdExample(text="dysuria nitrites culture", label="N39"),
        IcdExample(text="dysuria urgency culture positive", label="N39"),
    ]
    classifier = TfidfIcdClassifier().fit(examples)
    features = classifier.top_features("E11", k=3)
    assert features
    assert all(isinstance(name, str) for name, _ in features)
    assert features[0][1] > features[-1][1]


def test_tfidf_predict_before_fit_raises() -> None:
    from meddoc.icd.tfidf import TfidfIcdClassifier

    with pytest.raises(RuntimeError):
        TfidfIcdClassifier().predict("anything")


# --------------------------------------------------------------------------
# The LLM classifier -- offline, with a stub client
# --------------------------------------------------------------------------


class StubClient:
    """A fake LLM client that returns a fixed code.

    The real classifier talks to the Anthropic API. These tests pin
    the *logic around* the call -- label-space mapping, probability
    spreading, failure handling -- without spending money or needing
    an API key.
    """

    def __init__(self, code="E11", confidence=0.9, error=None) -> None:
        self.code = code
        self.confidence = confidence
        self.error = error
        self.calls: list[str] = []

    def complete_json(self, prompt=None, *, schema=None, **kwargs):
        self.calls.append(prompt or "")
        if self.error is not None:
            return None, self.error
        return (
            schema(code=self.code, confidence=self.confidence, reasoning="because"),
            None,
        )

    def stats(self):
        return {"cost_usd": 0.0}


def test_llm_classifier_maps_a_code_to_the_label_space() -> None:
    from meddoc.icd.llm import LlmIcdClassifier

    client = StubClient(code="E11")
    classifier = LlmIcdClassifier(client=client).fit(
        [IcdExample(text="a", label="E11"), IcdExample(text="b", label="N39")]
    )
    prediction = classifier.predict("polyuria")
    assert prediction.code == "E11"
    assert prediction.confidence == pytest.approx(0.9)


def test_llm_classifier_repairs_a_malformed_code() -> None:
    """A code like "E11.9" should map onto "E11" rather than failing."""
    from meddoc.icd.llm import LlmIcdClassifier

    client = StubClient(code="E11.9")
    classifier = LlmIcdClassifier(client=client).fit(
        [IcdExample(text="a", label="E11"), IcdExample(text="b", label="N39")]
    )
    assert classifier.predict("polyuria").code == "E11"


def test_llm_classifier_returns_uncertainty_when_the_call_fails() -> None:
    """A failed call must not become a guess.

    The prediction carries zero confidence across the whole label
    space, which fails every downstream confidence check and routes
    the note to a human. That is the correct behaviour.
    """
    from meddoc.icd.llm import LlmIcdClassifier

    client = StubClient(error="llm_error: rate limited")
    classifier = LlmIcdClassifier(client=client).fit(
        [IcdExample(text="a", label="E11"), IcdExample(text="b", label="N39")]
    )
    prediction = classifier.predict("polyuria")
    assert prediction.confidence == 0.0
    assert not prediction.is_confident()
    assert prediction.classifier.endswith(":error")


def test_llm_classifier_spreads_confidence_over_the_prior() -> None:
    """The chosen code keeps its confidence; the rest follows the prior."""
    from meddoc.icd.llm import LlmIcdClassifier

    client = StubClient(code="E11", confidence=0.8)
    classifier = LlmIcdClassifier(client=client).fit(
        [
            IcdExample(text="a", label="E11"),
            IcdExample(text="b", label="N39"),
            IcdExample(text="c", label="N39"),
        ]
    )
    prediction = classifier.predict("polyuria")
    assert prediction.probabilities["E11"] == pytest.approx(0.8)
    assert prediction.probabilities["N39"] == pytest.approx(0.2)
    assert sum(prediction.probabilities.values()) == pytest.approx(1.0)


# --------------------------------------------------------------------------
# The benchmark harness
# --------------------------------------------------------------------------


def test_evaluate_classifier_scores_predictions() -> None:
    from meddoc.icd.benchmark import evaluate_classifier

    examples = [
        IcdExample(text="a", label="E11", note_id="n1"),
        IcdExample(text="b", label="N39", note_id="n2"),
        IcdExample(text="c", label="E11", note_id="n3"),
    ]
    predictions = [
        IcdPrediction(code="E11", confidence=0.9),
        IcdPrediction(code="E11", confidence=0.4),
        IcdPrediction(code="E11", confidence=0.8),
    ]
    result = evaluate_classifier("stub", predictions, examples)

    assert result.accuracy == pytest.approx(2 / 3)
    assert 0.0 < result.macro_f1 < 1.0
    assert result.n_test == 3
    # The one wrong note is recorded with its details.
    assert len(result.errors) == 1
    assert result.errors[0]["expected"] == "N39"
    assert result.errors[0]["predicted"] == "E11"


def test_confusion_matrix_counts_both_directions() -> None:
    from meddoc.icd.benchmark import evaluate_classifier

    examples = [
        IcdExample(text="a", label="E11", note_id="n1"),
        IcdExample(text="b", label="N39", note_id="n2"),
    ]
    predictions = [
        IcdPrediction(code="N39", confidence=0.5),
        IcdPrediction(code="N39", confidence=0.5),
    ]
    result = evaluate_classifier("stub", predictions, examples)
    assert result.confusion["E11"]["N39"] == 1
    assert result.confusion["N39"]["N39"] == 1


def test_benchmark_report_serialises_to_json() -> None:
    import json

    from meddoc.icd.benchmark import evaluate_classifier

    examples = [IcdExample(text="a", label="E11", note_id="n1")]
    predictions = [IcdPrediction(code="E11", confidence=0.9)]
    payload = evaluate_classifier("stub", predictions, examples).to_dict()
    # Round-trip it: the report is written to disk as JSON.
    assert json.loads(json.dumps(payload))["accuracy"] == 1.0
