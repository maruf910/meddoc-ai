"""The M3 extraction benchmark: regex vs LLM-text vs LLM-vision.

This is the comparison the project is really about. The same documents go
through every extractor and we score the extracted fields against the
ground truth, so the numbers answer one question: **what do you buy by
adding a language model to a pipeline that could use regexes?**

The cost side matters as much as the accuracy side, so every extractor
reports latency and USD cost per document alongside its F1.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from meddoc.datagen.dataset import Dataset
from meddoc.extract.evaluate import ExtractorScorecard, score_extraction
from meddoc.extract.regex_extractor import extract_claim, extract_lab
from meddoc.ocr.base import OcrResult
from meddoc.ocr.tesseract import TesseractEngine


@dataclass
class ExtractionBenchmark:
    """One extractor's results over the corpus."""

    name: str
    scorecard: ExtractorScorecard = field(
        default_factory=lambda: ExtractorScorecard(name="unnamed")
    )
    errors: list[str] = field(default_factory=list)
    documents: int = 0

    def as_row(self) -> dict[str, Any]:
        data = self.scorecard.as_dict()
        return {
            "extractor": self.name,
            "documents": self.documents,
            "micro_f1": data["micro_f1"],
            "macro_f1": data["macro_f1"],
            "avg_latency_ms": data["avg_latency_ms"],
            "cost_usd_total": data["cost_usd"],
            "cost_usd_per_doc": round(
                data["cost_usd"] / self.documents, 6
            )
            if self.documents
            else 0.0,
            "errors": len(self.errors),
        }


@dataclass
class BenchmarkReport:
    """All extractors, one table."""

    rows: list[dict[str, Any]] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)
    per_field: dict[str, Any] = field(default_factory=dict)

    def to_table(self) -> str:
        if not self.rows:
            return "(no results)"
        header = (
            f"{'extractor':<14} {'docs':>5} {'micro F1':>10} {'macro F1':>10} "
            f"{'ms/doc':>9} {'$/doc':>9} {'errs':>6}"
        )
        lines = [header, "-" * len(header)]
        for row in self.rows:
            lines.append(
                f"{row['extractor']:<14} {row['documents']:>5} "
                f"{row['micro_f1']:>10.4f} {row['macro_f1']:>10.4f} "
                f"{row['avg_latency_ms']:>9.1f} {row['cost_usd_per_doc']:>9.6f} "
                f"{row['errors']:>6}"
            )
        return "\n".join(lines)

    def as_dict(self) -> dict[str, Any]:
        return {"config": self.config, "rows": self.rows, "per_field": self.per_field}

    def to_json(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.as_dict(), indent=2), encoding="utf-8")
        return path


def _ocr_all(
    dataset: Dataset, limit: int, ocr: TesseractEngine
) -> list[tuple[Any, OcrResult, OcrResult]]:
    """OCR every document once, and share the results across extractors.

    This matters for fairness and cost: the OCR pass is identical for all
    extractors, so any difference in the table comes from the extractor,
    not from a different OCR.
    """
    prepared = []
    for item in dataset.limit(limit):
        lab_ocr = ocr.recognize_file(item.lab_scan)
        claim_ocr = ocr.recognize_file(item.claim_scan)
        prepared.append((item, lab_ocr, claim_ocr))
    return prepared


def benchmark_regex(
    prepared: list[tuple[Any, OcrResult, OcrResult]],
) -> ExtractionBenchmark:
    """Run the regex extractor over the prepared documents."""
    bench = ExtractionBenchmark(name="regex")
    bench.scorecard.name = "regex"
    for item, lab_ocr, claim_ocr in prepared:
        started = time.perf_counter()
        lab = extract_lab(lab_ocr)
        claim = extract_claim(claim_ocr)
        elapsed = (time.perf_counter() - started) * 1000

        bench.documents += 1
        bench.scorecard.documents += 1
        bench.scorecard.latency_ms += elapsed
        score_extraction(bench.scorecard, lab, claim, item.truth)
    return bench


def benchmark_llm(
    prepared: list[tuple[Any, OcrResult, OcrResult]],
    extractor: Any,
    images: dict[str, Path] | None = None,
) -> ExtractionBenchmark:
    """Run an LLM extractor over the prepared documents.

    ``images`` maps a claim id to (lab image, claim image) so the vision
    extractor can find the files.
    """
    bench = ExtractionBenchmark(name=extractor.name)
    bench.scorecard.name = extractor.name
    for item, lab_ocr, claim_ocr in prepared:
        lab_image = claim_image = None
        if images is not None:
            lab_image = item.lab_scan
            claim_image = item.claim_scan

        started = time.perf_counter()
        lab, lab_error = extractor.extract_lab(lab_ocr, lab_image)
        claim, claim_error = extractor.extract_claim(claim_ocr, claim_image)
        elapsed = (time.perf_counter() - started) * 1000

        if lab_error:
            bench.errors.append(f"{item.claim_id} lab: {lab_error}")
        if claim_error:
            bench.errors.append(f"{item.claim_id} claim: {claim_error}")

        bench.documents += 1
        bench.scorecard.documents += 1
        bench.scorecard.latency_ms += elapsed
        score_extraction(bench.scorecard, lab, claim, item.truth)
    return bench


def run_extraction_benchmark(
    dataset: Dataset,
    limit: int = 20,
    include_llm: bool = True,
    llm_extractors: list[Any] | None = None,
    ocr: TesseractEngine | None = None,
) -> BenchmarkReport:
    """Run every extractor and return the comparison report."""
    ocr = ocr or TesseractEngine()
    prepared = _ocr_all(dataset, limit, ocr)

    benchmarks = [benchmark_regex(prepared)]

    if include_llm:
        for extractor in llm_extractors or []:
            benchmarks.append(benchmark_llm(prepared, extractor))

    rows = [b.as_row() for b in benchmarks]

    # Per-field breakdown: which fields does each extractor get wrong?
    per_field: dict[str, Any] = {}
    for bench in benchmarks:
        per_field[bench.name] = {
            name: score.as_dict() for name, score in bench.scorecard.scorecard.scores.items()
        }

    return BenchmarkReport(
        rows=rows,
        config={
            "documents": len(prepared),
            "ocr_engine": ocr.name,
            "extractors": [b.name for b in benchmarks],
        },
        per_field=per_field,
    )
