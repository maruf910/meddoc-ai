#!/usr/bin/env python
"""Run the M3 extraction benchmark: regex vs LLM-text vs LLM-vision.

Usage::

    python scripts/bench_extract.py --limit 20
    python scripts/bench_extract.py --limit 20 --no-llm     # regex only

The LLM extractors need ``ANTHROPIC_API_KEY``. Without it the script
still runs the regex baseline and says why the LLM rows are missing.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meddoc.common.config import get_settings  # noqa: E402
from meddoc.datagen.dataset import Dataset  # noqa: E402
from meddoc.extract.benchmark import run_extraction_benchmark  # noqa: E402
from meddoc.extract.llm_extractor import (  # noqa: E402
    LlmTextExtractor,
    LlmVisionExtractor,
)
from meddoc.ocr.tesseract import TesseractEngine  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="MedDoc AI extraction benchmark")
    parser.add_argument("--limit", type=int, default=20, help="number of claims")
    parser.add_argument("--no-llm", action="store_true", help="regex only")
    parser.add_argument(
        "--out", default="data/results/extract_benchmark.json", help="JSON output path"
    )
    args = parser.parse_args()

    dataset = Dataset()
    if not dataset.exists():
        raise SystemExit("no dataset found -- run `make data` first")

    extractors = []
    if not args.no_llm:
        settings = get_settings()
        if not (settings.anthropic_api_key or os.environ.get("ANTHROPIC_API_KEY")):
            print(
                "! ANTHROPIC_API_KEY not set -- running the regex baseline only.\n"
                "  Set the key and re-run to include the LLM extractors.",
                file=sys.stderr,
            )
        else:
            extractors = [LlmTextExtractor(), LlmVisionExtractor()]

    print(f"benchmarking extractors on {args.limit} claims (OCR: tesseract)\n")

    report = run_extraction_benchmark(
        dataset,
        limit=args.limit,
        include_llm=bool(extractors),
        llm_extractors=extractors,
        ocr=TesseractEngine(),
    )

    print(report.to_table())
    print()

    path = report.to_json(args.out)
    print(f"saved -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
