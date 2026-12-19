"""Run the end-to-end pipeline over the dataset.

This is the M7 deliverable: real scans in, real decisions out, with
the timings and costs that M8's comparison table needs.

Usage::

    .venv/bin/python scripts/run_pipeline.py --extractor regex --limit 20
    .venv/bin/python scripts/run_pipeline.py --extractor llm-text --limit 20
    .venv/bin/python scripts/run_pipeline.py --out data/results/pipeline_regex.json

The script compares the decisions against the ground truth -- but
note the separation: the *pipeline* never reads the expected
decision. The comparison happens here, after the fact, in the
evaluation harness's place.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from meddoc.datagen.schemas import DocumentTruth
from meddoc.pipeline import ClaimsPipeline, PipelineConfig, discover_pairs


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = int(round((pct / 100) * (len(ordered) - 1)))
    return ordered[index]


def _table(rows: list[tuple[str, object]], headers: tuple[str, str]) -> None:
    cells = [(str(a), str(b)) for a, b in rows]
    width_a = max([len(headers[0]), *(len(a) for a, _ in cells)]) if cells else len(headers[0])
    width_b = max([len(headers[1]), *(len(b) for _, b in cells)]) if cells else len(headers[1])
    print(f"{headers[0]:<{width_a}}  {headers[1]:>{width_b}}")
    print(f"{'-' * width_a}  {'-' * width_b}")
    for left, right in cells:
        print(f"{left:<{width_a}}  {right:>{width_b}}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the end-to-end pipeline.")
    parser.add_argument(
        "--extractor",
        default="regex",
        choices=["regex", "llm-text", "llm-vision"],
        help="which extraction stage to use",
    )
    parser.add_argument("--ocr", default="tesseract", choices=["tesseract", "easyocr"])
    parser.add_argument("--limit", type=int, default=None, help="only run the first N claims")
    parser.add_argument("--no-icd", action="store_true", help="skip the ICD-10 stage")
    parser.add_argument("--no-policy", action="store_true", help="skip the policy stage")
    parser.add_argument("--truth-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None, help="write the results JSON here")
    parser.add_argument(
        "--show",
        type=str,
        default=None,
        help="print the full reasoning for one claim id",
    )
    args = parser.parse_args(argv)

    pairs = discover_pairs(args.truth_dir)
    if args.limit is not None:
        pairs = pairs[: args.limit]
    if not pairs:
        print("no scans found; run `make data`")
        return 1

    config = PipelineConfig(
        ocr_engine=args.ocr,
        extractor=args.extractor,
        use_icd=not args.no_icd,
        use_policy=not args.no_policy,
    )
    pipeline = ClaimsPipeline(config)

    print("=" * 70)
    print(f"M7 pipeline -- {len(pairs)} claims")
    print(f"  ocr: {args.ocr}   extractor: {args.extractor}")
    print(f"  icd: {'off' if args.no_icd else 'on'}   policy: {'off' if args.no_policy else 'on'}")
    print("=" * 70)

    results = pipeline.run_batch(pairs)

    # --- compare against the ground truth (after the fact) ----------------
    truth_dir = args.truth_dir or Path("data/truth")
    confusion: Counter = Counter()
    decisions: Counter = Counter()
    total_ms: list[float] = []
    ocr_ms: list[float] = []
    extract_ms: list[float] = []
    icd_ms: list[float] = []
    costs: list[float] = []
    ocr_confidences: list[float] = []
    rule_hits: Counter = Counter()

    for result in results:
        decisions[result.decision.decision] += 1
        total_ms.append(result.decision.timing.total_ms)
        ocr_ms.append(result.decision.timing.ocr_ms)
        extract_ms.append(result.decision.timing.extract_ms)
        icd_ms.append(result.decision.timing.icd_ms)
        costs.append(result.decision.timing.cost_usd)
        if result.decision.ocr_confidence is not None:
            ocr_confidences.append(result.decision.ocr_confidence)
        for finding in result.decision.findings:
            rule_hits[finding.rule_id] += 1

        truth_path = truth_dir / f"{result.claim_id}.json"
        if truth_path.exists():
            truth = DocumentTruth.model_validate(json.loads(truth_path.read_text(encoding="utf-8")))
            confusion[(truth.expected_decision, result.decision.decision)] += 1

    correct = sum(c for (e, a), c in confusion.items() if e == a)
    judged = sum(confusion.values())

    print("\nDecisions")
    _table(sorted(decisions.items()), ("decision", "count"))

    print("\nRule hits")
    _table(sorted(rule_hits.items(), key=lambda kv: -kv[1]), ("rule_id", "count"))

    if confusion:
        print("\nDecision confusion (expected -> actual)")
        _table(
            sorted(
                ((f"{e} -> {a}", str(c)) for (e, a), c in confusion.items()),
                key=lambda kv: -int(kv[1]),
            ),
            ("expected -> actual", "count"),
        )
        print(f"\nDecision accuracy: {correct / judged:.4f}  ({correct}/{judged})")

    print("\nLatency")
    _table(
        [
            ("ocr", f"{statistics.mean(ocr_ms):.0f} ms"),
            ("extract", f"{statistics.mean(extract_ms):.0f} ms"),
            ("icd", f"{statistics.mean(icd_ms):.0f} ms"),
            ("total p50", f"{_percentile(total_ms, 50):.0f} ms"),
            ("total p95", f"{_percentile(total_ms, 95):.0f} ms"),
        ],
        ("stage", "mean / percentile"),
    )

    if ocr_confidences:
        print(f"\nmean OCR confidence: {statistics.mean(ocr_confidences):.4f}")
    if any(costs):
        print(f"total cost: ${sum(costs):.4f}  (${sum(costs) / max(len(costs), 1):.6f}/claim)")

    if args.show:
        print(f"\nReasoning for {args.show}")
        print("-" * 70)
        for result in results:
            if result.claim_id != args.show:
                continue
            decision = result.decision
            print(f"decision: {decision.decision}")
            print(f"reason:   {decision.reason}")
            print(f"extractor: {decision.extractor}")
            print(
                f"icd: {decision.icd10_code} "
                f"(conf {decision.icd10_confidence}, margin {decision.icd10_margin})"
            )
            print(f"ocr confidence: {decision.ocr_confidence}")
            print("\nfindings:")
            for finding in decision.findings:
                print(f"  [{finding.severity.label}] {finding.rule_id}: {finding.message}")
                for citation in finding.detail.get("citations", []) or []:
                    print(f"      cite: {citation}")
            if decision.warnings:
                print("\nwarnings:")
                for warning in decision.warnings:
                    print(f"  {warning}")
            break
        else:
            print(f"  (no claim {args.show} in this run)")

    if args.out:
        payload = {
            "extractor": args.extractor,
            "ocr": args.ocr,
            "n_claims": len(results),
            "decisions": dict(decisions),
            "rule_hits": dict(rule_hits),
            "accuracy": round(correct / judged, 4) if confusion else None,
            "confusion": {f"{e}->{a}": c for (e, a), c in sorted(confusion.items())},
            "latency_ms": {
                "ocr_mean": round(statistics.mean(ocr_ms), 1),
                "extract_mean": round(statistics.mean(extract_ms), 1),
                "icd_mean": round(statistics.mean(icd_ms), 1),
                "total_p50": round(_percentile(total_ms, 50), 1),
                "total_p95": round(_percentile(total_ms, 95), 1),
            },
            "cost_usd": round(sum(costs), 6),
            "mean_ocr_confidence": round(statistics.mean(ocr_confidences), 4)
            if ocr_confidences
            else None,
            "results": [r.to_dict() for r in results],
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nwrote {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
