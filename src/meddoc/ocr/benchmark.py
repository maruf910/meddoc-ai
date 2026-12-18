"""The M2 OCR benchmark: Tesseract vs EasyOCR, with and without preprocessing.

This module produces the measurement that justifies the OCR choice later in
the pipeline. The comparison is deliberately narrow and honest:

* Every engine is measured on **the same images** and **the same reference
  text**, so the numbers are comparable.
* Every engine is measured **the same way** -- CER and WER against the
  ground-truth ``ideal_text`` that the renderer captured.
* Preprocessing is a **variant**, not a given, because "preprocessing always
  helps" is false: it helps classical OCR and usually *hurts* neural OCR.

The output is a table, printed and saved as JSON, of the form::

    engine      variant    docs   CER      WER      p50 ms   p95 ms   mean conf
    tesseract   raw        50     0.0812   0.1450   1104     1902     0.902
    tesseract   full       50     0.0740   0.1310   1210     2010     0.910
    easyocr     raw        50     0.0455   0.0900   8900     14200    0.931

Why CER and WER:

* **CER** (character error rate) counts character edits (substitutions,
  deletions, insertions) divided by reference length. It is the strict metric:
  a single wrong digit in a lab value is a real clinical risk.
* **WER** (word error rate) counts word edits. It is the forgiving metric:
  a misread word may still be *findable* by a downstream regex, so it
  predicts pipeline accuracy better than CER does.

Reporting both is what makes the trade-off visible: CER tells you how bad the
text is, WER tells you how bad the *extraction* will be.

Latency is reported as p50/p95 rather than mean, because OCR latency has a
long right tail (the first call warms a model, some pages are slow), and
p95 is what a user actually experiences.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from meddoc.eval.metrics import character_error_rate, word_error_rate
from meddoc.ocr.base import OcrEngine, OcrResult
from meddoc.ocr.preprocess import (
    CONFIG_BINARIZE,
    CONFIG_FULL,
    CONFIG_GRAY,
    CONFIG_RAW,
    PreprocessConfig,
    preprocess,
)


@dataclass
class VariantResult:
    """Scores for one (engine, preprocessing) combination."""

    engine: str
    variant: str
    docs: int = 0
    cer_sum: float = 0.0
    wer_sum: float = 0.0
    latency_ms: list[float] = field(default_factory=list)
    confidence_sum: float = 0.0
    word_count: int = 0
    failures: int = 0

    def add(self, result: OcrResult, reference: str) -> None:
        self.docs += 1
        self.cer_sum += character_error_rate(reference, result.text)
        self.wer_sum += word_error_rate(reference, result.text)
        self.latency_ms.append(result.latency_ms)
        self.confidence_sum += result.mean_confidence
        self.word_count += len(result.words)

    def as_row(self) -> dict[str, Any]:
        if self.docs == 0:
            return {"engine": self.engine, "variant": self.variant, "docs": 0}
        latencies = sorted(self.latency_ms)
        return {
            "engine": self.engine,
            "variant": self.variant,
            "docs": self.docs,
            "cer": round(self.cer_sum / self.docs, 4),
            "wer": round(self.wer_sum / self.docs, 4),
            "p50_ms": round(_percentile(latencies, 50), 1),
            "p95_ms": round(_percentile(latencies, 95), 1),
            "mean_conf": round(self.confidence_sum / self.docs, 4),
            "words_per_doc": round(self.word_count / self.docs, 1),
            "failures": self.failures,
        }


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Nearest-rank percentile over an already-sorted list."""
    if not sorted_values:
        return 0.0
    index = min(len(sorted_values) - 1, int(round((pct / 100) * (len(sorted_values) - 1))))
    return sorted_values[index]


# The preprocessing variants we compare. "raw" is the control.
VARIANTS: dict[str, PreprocessConfig] = {
    "raw": CONFIG_RAW,
    "gray": CONFIG_GRAY,
    "full": CONFIG_FULL,
    "binarize": CONFIG_BINARIZE,
}


@dataclass
class BenchmarkReport:
    """The whole benchmark: many variants, many engines, one table."""

    rows: list[dict[str, Any]] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)
    elapsed_s: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "config": self.config,
            "elapsed_s": round(self.elapsed_s, 2),
            "rows": self.rows,
        }

    def to_json(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.as_dict(), indent=2), encoding="utf-8")
        return path

    def to_table(self) -> str:
        """Render as a fixed-width table for the terminal and the README."""
        if not self.rows:
            return "(no results)"
        header = (
            f"{'engine':<12} {'variant':<10} {'docs':>5} {'CER':>8} {'WER':>8} "
            f"{'p50 ms':>8} {'p95 ms':>8} {'conf':>6}"
        )
        lines = [header, "-" * len(header)]
        for row in self.rows:
            lines.append(
                f"{row['engine']:<12} {row['variant']:<10} {row['docs']:>5} "
                f"{row['cer']:>8.4f} {row['wer']:>8.4f} "
                f"{row['p50_ms']:>8.0f} {row['p95_ms']:>8.0f} {row['mean_conf']:>6.3f}"
            )
        return "\n".join(lines)


def benchmark_engine(
    engine: OcrEngine,
    documents: list[tuple[Path, str]],
    variants: dict[str, PreprocessConfig] | None = None,
    variant_names: list[str] | None = None,
) -> list[VariantResult]:
    """Run one engine over the documents under each preprocessing variant.

    Args:
        engine: The OCR engine to measure.
        documents: ``(image_path, reference_text)`` pairs.
        variants: Mapping of variant name -> config. Defaults to :data:`VARIANTS`.
        variant_names: Which variants to run. Defaults to all of them.
    """
    variants = variants or VARIANTS
    names = variant_names or list(variants.keys())

    results: list[VariantResult] = []
    for name in names:
        config = variants[name]
        row = VariantResult(engine=engine.name, variant=name)
        for path, reference in documents:
            try:
                with_image = preprocess(Image.open(path).convert("RGB"), config)
                result = engine.recognize(with_image)
                row.add(result, reference)
            except Exception:  # noqa: BLE001 - one bad page must not kill the run
                row.failures += 1
        results.append(row)
    return results


def _load_documents(
    dataset: Any,
    limit: int,
    kind: str = "lab_report",
    source: str = "scan",
) -> list[tuple[Path, str]]:
    """Build the (image, reference) pairs to benchmark.

    ``source`` is either ``"scan"`` (the degraded image -- what a user
    actually uploads) or ``"clean"`` (the pristine render -- an upper bound).
    """
    pairs: list[tuple[Path, str]] = []
    for item in dataset.limit(limit):
        if source == "scan":
            path = item.scan_for(kind)
        elif source == "clean":
            path = item.clean_for(kind)
        else:
            raise ValueError(f"unknown source: {source}")
        reference = item.ideal_for(kind)
        if path.exists() and reference:
            pairs.append((path, reference))
    return pairs


def run_benchmark(
    dataset: Any,
    engines: list[OcrEngine],
    limit: int = 50,
    kind: str = "lab_report",
    source: str = "scan",
    variant_names: list[str] | None = None,
) -> BenchmarkReport:
    """Run the full benchmark and return a report."""
    documents = _load_documents(dataset, limit, kind=kind, source=source)
    if not documents:
        raise RuntimeError("no documents found to benchmark")

    started = time.perf_counter()
    rows: list[dict[str, Any]] = []
    for engine in engines:
        for variant_result in benchmark_engine(
            engine, documents, variant_names=variant_names
        ):
            rows.append(variant_result.as_row())
    elapsed = time.perf_counter() - started

    report = BenchmarkReport(
        rows=rows,
        config={
            "docs": len(documents),
            "kind": kind,
            "source": source,
            "engines": [e.name for e in engines],
            "variants": variant_names or list(VARIANTS.keys()),
        },
        elapsed_s=elapsed,
    )
    return report
