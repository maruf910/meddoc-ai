"""Tests for the evaluation metrics."""

from __future__ import annotations

import pytest

from meddoc.eval.metrics import (
    FieldScorecard,
    accuracy,
    character_error_rate,
    confusion_matrix,
    macro_f1,
    mean_reciprocal_rank,
    normalize_text,
    recall_at_k,
    word_error_rate,
)

# --- text normalisation ------------------------------------------------------


def test_normalize_lowercases_and_strips_punctuation() -> None:
    assert normalize_text("HbA1c: 7.8 %") == "hba1c 7.8"


def test_normalize_collapses_whitespace() -> None:
    assert normalize_text("  a \n\n b \t c  ") == "a b c"


def test_normalize_keeps_decimal_points() -> None:
    assert normalize_text("value 3.31") == "value 3.31"


def test_normalize_empty() -> None:
    assert normalize_text("") == ""


# --- CER / WER ---------------------------------------------------------------


def test_cer_is_zero_for_identical_text() -> None:
    assert character_error_rate("Hello World", "Hello World") == 0.0


def test_cer_ignores_formatting_differences() -> None:
    # Same content, different punctuation and spacing -> no error.
    assert character_error_rate("Patient: Ahmed Khan", "PATIENT   AHMED  KHAN") == 0.0


def test_cer_counts_substitution() -> None:
    # "cat" -> "car": 1 substitution out of 3 reference characters.
    assert character_error_rate("cat", "car") == pytest.approx(1 / 3)


def test_cer_counts_insertion() -> None:
    # "cat" -> "cart": 1 insertion out of 3 reference characters.
    assert character_error_rate("cat", "cart") == pytest.approx(1 / 3)


def test_cer_counts_deletion() -> None:
    assert character_error_rate("cart", "cat") == pytest.approx(1 / 4)


def test_cer_handles_empty_reference() -> None:
    assert character_error_rate("", "") == 0.0
    assert character_error_rate("", "anything") == 1.0


def test_wer_is_zero_for_identical_text() -> None:
    assert word_error_rate("one two three", "one two three") == 0.0


def test_wer_counts_word_errors() -> None:
    assert word_error_rate("one two three", "one two four") == pytest.approx(1 / 3)


# --- field scorecard ---------------------------------------------------------


def test_field_scorecard_exact_match() -> None:
    card = FieldScorecard()
    assert card.add("mrn", predicted="MRN123", truth="MRN123") is True
    score = card.scores["mrn"]
    assert score.true_positives == 1
    assert score.precision == 1.0
    assert score.recall == 1.0
    assert score.f1 == 1.0


def test_field_scorecard_mismatch_is_both_fp_and_fn() -> None:
    card = FieldScorecard()
    assert card.add("mrn", predicted="MRN999", truth="MRN123") is False
    score = card.scores["mrn"]
    assert score.true_positives == 0
    assert score.false_positives == 1
    assert score.false_negatives == 1
    assert score.f1 == 0.0


def test_field_scorecard_missing_prediction_is_fn_only() -> None:
    card = FieldScorecard()
    assert card.add("mrn", predicted=None, truth="MRN123") is False
    score = card.scores["mrn"]
    assert score.false_negatives == 1
    assert score.false_positives == 0


def test_field_scorecard_extra_prediction_is_fp_only() -> None:
    card = FieldScorecard()
    assert card.add("mrn", predicted="MRN123", truth=None) is False
    score = card.scores["mrn"]
    assert score.false_positives == 1
    assert score.false_negatives == 0


def test_field_scorecard_both_missing_is_not_penalised() -> None:
    card = FieldScorecard()
    assert card.add("mrn", predicted=None, truth=None) is True
    score = card.scores["mrn"]
    assert score.false_positives == 0
    assert score.false_negatives == 0
    assert score.support == 0


def test_field_scorecard_numbers_compare_by_value() -> None:
    card = FieldScorecard()
    # 7.80 and 7.8 are the same measurement.
    assert card.add("value", predicted=7.8, truth=7.80) is True


def test_field_scorecard_micro_average() -> None:
    card = FieldScorecard()
    card.add("a", predicted="x", truth="x")  # TP
    card.add("a", predicted="y", truth="x")  # FP + FN
    card.add("b", predicted="z", truth="z")  # TP
    card.add("b", predicted=None, truth="z")  # FN
    micro = card.micro
    assert micro.true_positives == 2
    assert micro.false_positives == 1
    assert micro.false_negatives == 2
    assert micro.precision == pytest.approx(2 / 3)
    assert micro.recall == pytest.approx(2 / 4)
    assert micro.f1 == pytest.approx(2 * (2 / 3) * 0.5 / ((2 / 3) + 0.5))


def test_field_scorecard_macro_f1_weights_fields_equally() -> None:
    card = FieldScorecard()
    card.add("common", predicted="x", truth="x")  # F1 = 1
    card.add("rare", predicted="y", truth="x")  # F1 = 0
    assert card.macro_f1() == pytest.approx(0.5)


def test_field_scorecard_lists_compare_as_sets() -> None:
    card = FieldScorecard()
    assert card.add("tests", predicted=["HbA1c", "CBC"], truth=["CBC", "HbA1c"]) is True


def test_field_scorecard_as_dict_is_serialisable() -> None:
    card = FieldScorecard()
    card.add("mrn", predicted="MRN1", truth="MRN1")
    payload = card.as_dict()
    assert payload["micro"]["f1"] == 1.0
    assert "mrn" in payload["per_field"]


# --- classification metrics --------------------------------------------------


def test_accuracy() -> None:
    assert accuracy(["a", "b", "c"], ["a", "b", "x"]) == pytest.approx(2 / 3)
    assert accuracy([], []) == 0.0


def test_macro_f1_perfect() -> None:
    assert macro_f1(["a", "b"], ["a", "b"]) == 1.0


def test_macro_f1_penalises_rare_class_misses() -> None:
    # A model that always says "a" gets high accuracy but poor macro-F1.
    y_true = ["a"] * 9 + ["b"]
    y_pred = ["a"] * 10
    assert accuracy(y_true, y_pred) == pytest.approx(0.9)
    assert macro_f1(y_true, y_pred) < 0.5


def test_confusion_matrix_shape_and_counts() -> None:
    matrix = confusion_matrix(["a", "a", "b"], ["a", "b", "b"], labels=["a", "b"])
    assert matrix["a"]["a"] == 1
    assert matrix["a"]["b"] == 1
    assert matrix["b"]["b"] == 1


# --- retrieval metrics -------------------------------------------------------


def test_recall_at_k() -> None:
    retrieved = [["d1", "d2", "d3", "d4"], ["d5", "d6"]]
    relevant = [["d2", "d4"], ["d9"]]
    # 3 relevant docs in total across both queries.
    # k=2 finds d2 only -> 1/3. k=4 finds d2 and d4 -> 2/3.
    assert recall_at_k(retrieved, relevant, k=2) == pytest.approx(1 / 3)
    assert recall_at_k(retrieved, relevant, k=4) == pytest.approx(2 / 3)


def test_mean_reciprocal_rank() -> None:
    retrieved = [["a", "b", "c"], ["x", "y"]]
    relevant = [["b"], ["z"]]
    # First: b at rank 2 -> 1/2. Second: no hit -> 0.
    assert mean_reciprocal_rank(retrieved, relevant) == pytest.approx(0.25)
