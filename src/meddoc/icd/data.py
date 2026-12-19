"""Loading and splitting the ICD-10 note dataset.

The split is **stratified** and **seeded**, which matters more than it
sounds: the dataset is balanced across 10 classes, but a random split
can still produce a test fold with a missing class, and then macro-F1
silently drops because one class has zero support. A stratified split
guarantees every class appears in every fold.
"""

from __future__ import annotations

import json
from pathlib import Path

from meddoc.common.config import get_settings
from meddoc.icd.base import IcdExample


def load_notes(path: Path | None = None) -> list[IcdExample]:
    """Load the synthetic clinical notes."""
    if path is None:
        path = get_settings().data_dir / "notes" / "notes.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [
        IcdExample(text=item["text"], label=item["icd10_code"], note_id=item["note_id"])
        for item in payload
    ]


def stratified_split(
    examples: list[IcdExample], test_size: float = 0.2, seed: int = 20260314
) -> tuple[list[IcdExample], list[IcdExample]]:
    """Split into train/test, preserving the class balance in both.

    We do this by hand rather than reaching for ``sklearn``'s
    ``train_test_split`` so that the seed semantics are ours and the
    behaviour is identical across the three classifiers. A classifier
    comparison where the splits differ by a note is not a comparison.
    """
    import random

    by_label: dict[str, list[IcdExample]] = {}
    for example in examples:
        by_label.setdefault(example.label, []).append(example)

    rng = random.Random(seed)
    train: list[IcdExample] = []
    test: list[IcdExample] = []
    for label in sorted(by_label):
        group = sorted(by_label[label], key=lambda e: e.note_id)
        rng.shuffle(group)
        n_test = max(1, int(round(len(group) * test_size)))
        test.extend(group[:n_test])
        train.extend(group[n_test:])

    train.sort(key=lambda e: e.note_id)
    test.sort(key=lambda e: e.note_id)
    return train, test


def label_set(examples: list[IcdExample]) -> list[str]:
    """The sorted set of ICD-10 codes present."""
    return sorted({e.label for e in examples})


__all__ = ["label_set", "load_notes", "stratified_split"]
