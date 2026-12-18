#!/usr/bin/env python
"""Run the M2 OCR benchmark and print the comparison table.

Usage::

    python scripts/bench_ocr.py --limit 50 --engines tesseract easyocr
    python scripts/bench_ocr.py --limit 10 --variants raw full --source clean
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meddoc.datagen.dataset import Dataset  # noqa: E402
from meddoc.ocr.base import OcrEngine  # noqa: E402
from meddoc.ocr.benchmark import run_benchmark  # noqa: E402
from meddoc.ocr.easyocr_engine import EasyOcrEngine  # noqa: E402
from meddoc.ocr.tesseract import TesseractEngine  # noqa: E402


def build_engines(names: list[str]) -> list[OcrEngine]:
    engines: list[OcrEngine] = []
    for name in names:
        if name == "tesseract":
            engine = TesseractEngine()
            if not engine.available():
                print("! tesseract binary not found on PATH -- skipping", file=sys.stderr)
                continue
            engines.append(engine)
        elif name == "easyocr":
            engine = EasyOcrEngine()
            if not engine.available():
                print("! easyocr package not installed -- skipping", file=sys.stderr)
                continue
            engines.append(engine)
        else:
            raise SystemExit(f"unknown engine: {name}")
    return engines


def main() -> int:
    parser = argparse.ArgumentParser(description="MedDoc AI OCR benchmark")
    parser.add_argument("--limit", type=int, default=50, help="number of documents")
    parser.add_argument(
        "--engines",
        nargs="+",
        default=["tesseract", "easyocr"],
        choices=["tesseract", "easyocr"],
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["raw", "gray", "full", "binarize"],
        help="preprocessing variants to run",
    )
    parser.add_argument(
        "--kind", default="lab_report", choices=["lab_report", "claim_form"]
    )
    parser.add_argument(
        "--source", default="scan", choices=["scan", "clean"], help="degraded or pristine"
    )
    parser.add_argument(
        "--out",
        default="data/results/ocr_benchmark.json",
        help="where to save the JSON report",
    )
    args = parser.parse_args()

    dataset = Dataset()
    if not dataset.exists():
        raise SystemExit("no dataset found -- run `make data` first")

    engines = build_engines(args.engines)
    if not engines:
        raise SystemExit("no OCR engines available")

    print(f"benchmarking {len(engines)} engine(s) x {len(args.variants)} variant(s)")
    print(f"  kind={args.kind} source={args.source} limit={args.limit}\n")

    report = run_benchmark(
        dataset,
        engines,
        limit=args.limit,
        kind=args.kind,
        source=args.source,
        variant_names=args.variants,
    )

    print(report.to_table())
    print()

    path = report.to_json(args.out)
    print(f"saved -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
