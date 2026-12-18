"""Loading the generated dataset.

A small, stable API over the files in ``data/`` so that every later stage
(OCR, extraction, ICD, RAG, decision, evaluation) reads the dataset the same
way, and so that tests can point at a temporary directory.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from meddoc.common.config import get_settings
from meddoc.datagen.schemas import DocumentTruth


@dataclass(frozen=True)
class DatasetItem:
    """One claim with its two documents, ground truth, and file locations."""

    truth: DocumentTruth
    truth_path: Path
    lab_pdf: Path
    claim_pdf: Path
    lab_scan: Path
    claim_scan: Path
    lab_clean: Path
    claim_clean: Path
    ideal_text: dict[str, str]

    @property
    def claim_id(self) -> str:
        return self.truth.claim_id

    def scan_for(self, kind: str) -> Path:
        return self.lab_scan if kind == "lab_report" else self.claim_scan

    def pdf_for(self, kind: str) -> Path:
        return self.lab_pdf if kind == "lab_report" else self.claim_pdf

    def clean_for(self, kind: str) -> Path:
        return self.lab_clean if kind == "lab_report" else self.claim_clean

    def ideal_for(self, kind: str) -> str:
        return self.ideal_text.get(kind, "")


class Dataset:
    """Read-only accessor over a generated dataset directory."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root or get_settings().data_dir)
        self.truth_dir = self.root / "truth"
        self.scans_dir = self.root / "scans"
        self.pdf_dir = self.root / "pdf"

    def exists(self) -> bool:
        return self.truth_dir.exists() and any(self.truth_dir.glob("*.json"))

    def __len__(self) -> int:
        return len(list(self.truth_dir.glob("*.json")))

    def __iter__(self) -> Iterator[DatasetItem]:
        for path in sorted(self.truth_dir.glob("*.json")):
            yield self._load(path)

    def _load(self, path: Path) -> DatasetItem:
        raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        truth = DocumentTruth.model_validate(raw)
        ideal_text = raw.get("ideal_text", {})

        lab_id = truth.lab_report.doc_id
        claim_id = truth.claim_form.doc_id
        return DatasetItem(
            truth=truth,
            truth_path=path,
            lab_pdf=self.pdf_dir / f"{lab_id}.pdf",
            claim_pdf=self.pdf_dir / f"{claim_id}.pdf",
            lab_scan=self.scans_dir / f"{lab_id}.png",
            claim_scan=self.scans_dir / f"{claim_id}.png",
            lab_clean=self.scans_dir / f"{lab_id}_clean.png",
            claim_clean=self.scans_dir / f"{claim_id}_clean.png",
            ideal_text=ideal_text,
        )

    def get(self, claim_id: str) -> DatasetItem:
        """Load one claim by its id (e.g. ``C-0001``)."""
        path = self.truth_dir / f"{claim_id}.json"
        if not path.exists():
            raise KeyError(f"no such claim: {claim_id}")
        return self._load(path)

    def limit(self, n: int) -> list[DatasetItem]:
        """The first n items, in a stable order."""
        return [item for _, item in zip(range(n), self, strict=False)]

    def policies(self) -> list[dict[str, Any]]:
        """The policy corpus, as a list of ``{doc_id, section, title, text}``."""
        path = self.root / "policies" / "corpus.json"
        if not path.exists():
            return []
        return json.loads(path.read_text(encoding="utf-8"))

    def notes(self) -> list[dict[str, Any]]:
        """The ICD-10 training notes."""
        path = self.root / "notes" / "notes.json"
        if not path.exists():
            return []
        return json.loads(path.read_text(encoding="utf-8"))

    def summary(self) -> dict[str, Any]:
        path = self.root / "dataset_summary.json"
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))
