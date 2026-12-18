"""Tests for the dataset loader."""

from __future__ import annotations

import pytest

from meddoc.datagen.dataset import Dataset
from meddoc.datagen.generate import Generator, GeneratorConfig


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Dataset:
    root = tmp_path_factory.mktemp("dataset")
    Generator(GeneratorConfig(n_claims=8, seed=11, n_notes=20, data_dir=root)).run()
    return Dataset(root)


def test_dataset_length(dataset: Dataset) -> None:
    assert len(dataset) == 8


def test_iteration_yields_items_with_files(dataset: Dataset) -> None:
    for item in dataset:
        assert item.claim_id.startswith("C-")
        assert item.lab_scan.exists()
        assert item.claim_scan.exists()
        assert item.lab_pdf.exists()
        assert item.claim_pdf.exists()


def test_get_by_claim_id(dataset: Dataset) -> None:
    first = next(iter(dataset))
    assert dataset.get(first.claim_id).claim_id == first.claim_id


def test_get_unknown_claim_raises(dataset: Dataset) -> None:
    with pytest.raises(KeyError):
        dataset.get("C-9999")


def test_ideal_text_is_populated(dataset: Dataset) -> None:
    for item in dataset:
        assert item.ideal_for("lab_report")
        assert item.ideal_for("claim_form")


def test_policies_are_loaded(dataset: Dataset) -> None:
    policies = dataset.policies()
    assert len(policies) > 0
    assert {"doc_id", "section", "title", "text"} <= set(policies[0])


def test_notes_are_loaded(dataset: Dataset) -> None:
    notes = dataset.notes()
    assert len(notes) == 20
    assert {"note_id", "text", "icd10_code"} <= set(notes[0])


def test_summary_is_loaded(dataset: Dataset) -> None:
    assert dataset.summary()["n_claims"] == 8


def test_limit_returns_requested_count(dataset: Dataset) -> None:
    assert len(dataset.limit(3)) == 3
