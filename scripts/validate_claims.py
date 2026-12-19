"""Run the rule engine over the dataset and print the results.

Usage::

    .venv/bin/python scripts/validate_claims.py
    .venv/bin/python scripts/validate_claims.py --policy
    .venv/bin/python scripts/validate_claims.py --limit 20 --show C-0003

With ``--policy`` the script runs the engine twice -- once without the
policy stage (the M4 ruleset alone) and once with it (M6) -- and
prints the delta. That comparison is the point of M6: the coverage
rules can only fire when something has looked the policy up.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from meddoc.rag.stage import PolicyStage
from meddoc.validate.validator import validate_dataset


def _print_table(rows: list[tuple[str, object]], headers: tuple[str, str]) -> None:
    """Print a two-column table. Values may be ints; they get stringified."""
    cells = [(str(a), str(b)) for a, b in rows]
    width_a = max([len(headers[0]), *(len(a) for a, _ in cells)]) if cells else len(headers[0])
    width_b = max([len(headers[1]), *(len(b) for _, b in cells)]) if cells else len(headers[1])
    print(f"{headers[0]:<{width_a}}  {headers[1]:>{width_b}}")
    print(f"{'-' * width_a}  {'-' * width_b}")
    for left, right in cells:
        print(f"{left:<{width_a}}  {right:>{width_b}}")


def _print_summary(title: str, summary, payload: dict) -> None:
    print(f"\n{title}")
    _print_table(sorted(summary.decisions.items()), ("decision", "count"))
    print("\n  rule hits")
    _print_table(
        sorted(summary.rule_hits.items(), key=lambda kv: -kv[1]),
        ("rule_id", "count"),
    )
    print("\n  decision confusion (expected -> actual)")
    _print_table(
        sorted(
            ((f"{e} -> {a}", str(c)) for (e, a), c in summary.confusion.items()),
            key=lambda kv: -int(kv[1]),
        ),
        ("expected -> actual", "count"),
    )
    print(f"\n  decision accuracy: {payload['accuracy']:.4f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate claims with the rule engine.")
    parser.add_argument("--limit", type=int, default=None, help="only validate the first N claims")
    parser.add_argument(
        "--truth-dir", type=Path, default=None, help="directory of ground-truth JSON files"
    )
    parser.add_argument(
        "--policy",
        action="store_true",
        help="enable the M6 policy stage and print the before/after comparison",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=None,
        help="policy corpus JSON (defaults to data/policies/corpus.json)",
    )
    parser.add_argument("--show", type=str, default=None, help="print the findings for one claim id")
    parser.add_argument("--out", type=Path, default=None, help="write the summary JSON here")
    args = parser.parse_args(argv)

    print("=" * 62)
    print("Claim validation")
    print("=" * 62)

    baseline = validate_dataset(truth_dir=args.truth_dir, limit=args.limit)
    baseline_payload = baseline.to_dict()
    _print_summary("M4 ruleset (no policy stage)", baseline, baseline_payload)

    payload = baseline_payload
    summary = baseline

    if args.policy:
        stage = (
            PolicyStage.from_corpus_path(args.corpus)
            if args.corpus
            else PolicyStage.default()
        )
        summary = validate_dataset(
            truth_dir=args.truth_dir, limit=args.limit, policy_stage=stage
        )
        payload = summary.to_dict()
        _print_summary("M6 ruleset (with the policy stage)", summary, payload)

        print("\n" + "-" * 62)
        print("Delta")
        print("-" * 62)
        rules = sorted(set(baseline.rule_hits) | set(summary.rule_hits))
        rows = [
            (
                rule,
                f"{baseline.rule_hits.get(rule, 0)} -> {summary.rule_hits.get(rule, 0)}",
            )
            for rule in rules
        ]
        _print_table(rows, ("rule_id", "before -> after"))
        print(
            f"\naccuracy {baseline_payload['accuracy']:.4f} -> {payload['accuracy']:.4f}"
        )

    if args.show:
        print(f"\nFindings for {args.show}")
        print("-" * 62)
        for report in summary.reports:
            if report.claim_id == args.show:
                print(report.summary())
                for finding in report.findings:
                    print(f"  [{finding.severity.label}] {finding.rule_id}: {finding.message}")
                    for citation in finding.detail.get("citations", []):
                        print(f"      cite: {citation}")
                break
        else:
            print(f"  (no claim {args.show} in this run)")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nwrote {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
