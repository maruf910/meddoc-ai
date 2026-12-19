#!/usr/bin/env python
"""Run the M5 ICD-10 benchmark: three classifiers, one split.

Usage::

    python scripts/bench_icd.py
    python scripts/bench_icd.py --limit 100 --skip-llm
    python scripts/bench_icd.py --out data/results/icd_benchmark.json

The LLM classifier needs ``ANTHROPIC_API_KEY`` and costs money, so it
is skipped with a warning when the key is absent. Every LLM call is
cached on disk, so re-running this script is free after the first run.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meddoc.icd.base import IcdExample  # noqa: E402
from meddoc.icd.benchmark import (  # noqa: E402
    ClassifierResult,
    evaluate_classifier,
    time_predictions,
)
from meddoc.icd.data import load_notes, stratified_split  # noqa: E402
from meddoc.icd.embed import EmbeddingIcdClassifier  # noqa: E402
from meddoc.icd.llm import LlmIcdClassifier  # noqa: E402
from meddoc.icd.tfidf import TfidfIcdClassifier  # noqa: E402


def _print_table(rows: list[ClassifierResult]) -> None:
    header = (
        f"{'classifier':<22} {'macro-F1':>9} {'acc':>7} "
        f"{'p50 ms':>9} {'p95 ms':>9} {'train s':>8} {'cost $':>9}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row.name:<22} {row.macro_f1:>9.4f} {row.accuracy:>7.4f} "
            f"{row.p50_ms:>9.1f} {row.p95_ms:>9.1f} "
            f"{row.train_seconds:>8.2f} {row.cost_usd:>9.4f}"
        )


def _print_confusion(matrix: dict[str, dict[str, int]], codes: list[str]) -> None:
    print()
    print("Confusion matrix (rows = truth, columns = predicted)")
    header = "".join(f"{code:>6}" for code in codes)
    print(f"{'':<8}{header}")
    print("-" * (8 + len(header)))
    for truth in codes:
        cells = "".join(f"{matrix.get(truth, {}).get(pred, 0):>6}" for pred in codes)
        print(f"{truth:<8}{cells}")


def main() -> int:
    parser = argparse.ArgumentParser(description="MedDoc AI ICD-10 benchmark")
    parser.add_argument("--limit", type=int, default=0, help="cap the test fold size")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--skip-llm", action="store_true", help="skip the LLM classifier")
    parser.add_argument("--skip-embed", action="store_true", help="skip the embedding classifier")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/results/icd_benchmark.json"),
        help="where to write the JSON report",
    )
    args = parser.parse_args()

    examples = load_notes()
    train, test = stratified_split(examples, test_size=args.test_size)
    if args.limit:
        # Keep the fold balanced when we cap it.
        per_class = max(1, args.limit // len({e.label for e in test}))
        capped: list[IcdExample] = []
        seen: dict[str, int] = {}
        for example in test:
            count = seen.get(example.label, 0)
            if count < per_class:
                capped.append(example)
                seen[example.label] = count + 1
        test = capped

    print(f"notes: {len(examples)}  train: {len(train)}  test: {len(test)}")
    print(f"classes: {len({e.label for e in test})}")
    print()

    results: list[ClassifierResult] = []

    # --- TF-IDF baseline ----------------------------------------------------
    tfidf = TfidfIcdClassifier().fit(train)
    predictions, latencies, _ = time_predictions(tfidf, [e.text for e in test])
    results.append(
        evaluate_classifier(
            tfidf.name,
            predictions,
            test,
            train_seconds=tfidf.train_seconds,
            per_note_ms=latencies,
            notes="TF-IDF (1-2 grams) + logistic regression. Lexical features.",
        )
    )

    # --- Embeddings ---------------------------------------------------------
    if not args.skip_embed:
        embed = EmbeddingIcdClassifier().fit(train)
        predictions, latencies, _ = time_predictions(embed, [e.text for e in test])
        results.append(
            evaluate_classifier(
                embed.name,
                predictions,
                test,
                train_seconds=embed.train_seconds,
                per_note_ms=latencies,
                notes=(
                    f"all-MiniLM-L6-v2 embeddings ({embed.dimension}d) + logistic "
                    "regression. Semantic features, same head as the baseline."
                ),
            )
        )

    # --- LLM ----------------------------------------------------------------
    if not args.skip_llm:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            print(
                "! ANTHROPIC_API_KEY not set -- skipping the LLM classifier",
                file=sys.stderr,
            )
        else:
            llm = LlmIcdClassifier().fit(train)
            predictions, latencies, cost = time_predictions(llm, [e.text for e in test])
            results.append(
                evaluate_classifier(
                    llm.name,
                    predictions,
                    test,
                    per_note_ms=latencies,
                    cost_usd=cost,
                    trained=False,
                    notes=(
                        "Zero-shot Claude coding. No training data used; "
                        "cost is per note."
                    ),
                )
            )

    _print_table(results)

    codes = sorted({e.label for e in test})
    for row in results:
        print()
        print(f"--- {row.name}: per-code F1 ---")
        for code in codes:
            print(f"  {code}  F1={row.per_code_f1.get(code, 0.0):.4f}")

    if results:
        print()
        _print_confusion(results[0].confusion, codes)

    payload = {
        "config": {
            "n_notes": len(examples),
            "n_train": len(train),
            "n_test": len(test),
            "test_size": args.test_size,
            "seed": 20260314,
        },
        "results": [r.to_dict() for r in results],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print()
    print(f"wrote {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
