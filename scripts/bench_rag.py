"""Benchmark the policy retrieval layer (M6).

Three questions, three sections:

1. **Does the parser read the corpus correctly?** A list that is
   truncated is a list that is silently wrong, so we check the
   parsed facts against the catalogue that generated them.
2. **Does the decision match the policy?** We build a labelled probe
   set from the catalogue -- one item per coverage state per
   diagnosis -- and measure the accuracy of the lookup.
3. **Does semantic search find the right section?** We ask
   free-text questions and check the top hit is the section a human
   would pick.

Usage::

    .venv/bin/python scripts/bench_rag.py
    .venv/bin/python scripts/bench_rag.py --embed --out data/results/rag_benchmark.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from meddoc.datagen.catalog import DIAGNOSES
from meddoc.rag.index import PolicyIndex

# Free-text questions, and the section each one should land on.
# "Section" is matched by a distinctive phrase from that section.
PROBES: list[tuple[str, str]] = [
    ("is HbA1c covered for a diabetic member?", "Covered Investigations"),
    ("which outpatient investigations are covered without prior authorisation?", "Covered Investigations"),
    ("is MRI Brain excluded for type 2 diabetes?", "Exclusions"),
    ("what items are payable only by the member?", "Exclusions"),
    ("what does a claim form have to state?", "General Requirements"),
    ("which results must reach the clinician within one hour?", "Critical Values"),
    ("how often can a member repeat the same test?", "Covered Investigations"),
    ("when is a claim referred for manual review?", "General Requirements"),
]


def _table(rows: list[tuple[str, object]], headers: tuple[str, str]) -> None:
    cells = [(str(a), str(b)) for a, b in rows]
    width_a = max([len(headers[0]), *(len(a) for a, _ in cells)]) if cells else len(headers[0])
    width_b = max([len(headers[1]), *(len(b) for _, b in cells)]) if cells else len(headers[1])
    print(f"{headers[0]:<{width_a}}  {headers[1]:>{width_b}}")
    print(f"{'-' * width_a}  {'-' * width_b}")
    for left, right in cells:
        print(f"{left:<{width_a}}  {right:>{width_b}}")


def check_parser(index: PolicyIndex) -> dict:
    """Every parsed list must match the catalogue exactly."""
    problems: list[str] = []
    covered_total = 0
    excluded_total = 0

    for diagnosis in DIAGNOSES:
        covered = [f for f in index.facts if f.icd10_code == diagnosis.code and f.kind == "covered"]
        excluded = [f for f in index.facts if f.icd10_code == diagnosis.code and f.kind == "excluded"]
        if not covered:
            problems.append(f"{diagnosis.code}: no covered fact")
            continue
        if not excluded:
            problems.append(f"{diagnosis.code}: no excluded fact")
            continue

        covered_total += len(covered[0].tests)
        excluded_total += len(excluded[0].tests)

        if set(covered[0].tests) != set(diagnosis.typical_tests):
            missing = set(diagnosis.typical_tests) - set(covered[0].tests)
            extra = set(covered[0].tests) - set(diagnosis.typical_tests)
            problems.append(
                f"{diagnosis.code} covered: missing={sorted(missing)} extra={sorted(extra)}"
            )
        if set(excluded[0].tests) != set(diagnosis.excluded_tests):
            missing = set(diagnosis.excluded_tests) - set(excluded[0].tests)
            extra = set(excluded[0].tests) - set(diagnosis.excluded_tests)
            problems.append(
                f"{diagnosis.code} excluded: missing={sorted(missing)} extra={sorted(extra)}"
            )

    return {
        "n_diagnoses": len(DIAGNOSES),
        "covered_facts_parsed": covered_total,
        "excluded_facts_parsed": excluded_total,
        "problems": problems,
        "ok": not problems,
    }


def check_decisions(index: PolicyIndex) -> dict:
    """Every probe item must get the coverage state the policy says."""
    from meddoc.datagen.catalog import LAB_TESTS_BY_NAME

    expected: list[tuple[str, str, str]] = []
    for diagnosis in DIAGNOSES:
        for name in diagnosis.typical_tests:
            test = LAB_TESTS_BY_NAME.get(name)
            code = test.code if test else f"PROC-{name.upper().replace(' ', '-')}"
            expected.append((diagnosis.code, code, name, "covered"))
        for name in diagnosis.excluded_tests:
            test = LAB_TESTS_BY_NAME.get(name)
            code = test.code if test else f"PROC-{name.upper().replace(' ', '-')}"
            expected.append((diagnosis.code, code, name, "excluded"))

    correct = 0
    confusion: dict[str, int] = {}
    wrong: list[str] = []

    for icd_code, item_code, name, want in expected:
        decision = index.coverage_for(icd_code, item_code, name)
        key = f"{want}->{decision.status}"
        confusion[key] = confusion.get(key, 0) + 1
        if decision.status == want:
            correct += 1
        else:
            wrong.append(f"{icd_code} {name}: want {want}, got {decision.status}")

    total = len(expected)
    return {
        "n_probes": total,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "confusion": dict(sorted(confusion.items())),
        "wrong": wrong[:10],
    }


def check_latency(index: PolicyIndex, repeats: int = 200) -> dict:
    """How long does one coverage lookup take?"""
    probes = [("E11", "LAB-HBA1C", "HbA1c"), ("I10", "LAB-CBC", "Complete Blood Count")]

    start = time.perf_counter()
    for _ in range(repeats):
        for icd, code, name in probes:
            index.coverage_for(icd, code, name)
    elapsed = time.perf_counter() - start
    per_call_ms = (elapsed / (repeats * len(probes))) * 1000
    return {
        "n_calls": repeats * len(probes),
        "total_seconds": round(elapsed, 4),
        "ms_per_lookup": round(per_call_ms, 4),
        "lookups_per_second": round((repeats * len(probes)) / elapsed, 1),
    }


def check_search(index: PolicyIndex, k: int = 3) -> dict:
    """Does semantic search land on the right section?"""
    hits = 0
    rows: list[tuple[str, object]] = []

    for query, expected in PROBES:
        found = index.search(query, k=k)
        top = found[0].chunk.section if found else "(nothing)"
        ok = expected.lower() in top.lower()
        hits += int(ok)
        rows.append(
            (
                query[:44],
                f"{'OK ' if ok else 'MISS'} -> {top[:44]}",
            )
        )

    return {
        "n_probes": len(PROBES),
        "accuracy": round(hits / len(PROBES), 4),
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark the policy retrieval layer.")
    parser.add_argument(
        "--corpus", type=Path, default=Path("data/policies/corpus.json"), help="policy corpus JSON"
    )
    parser.add_argument(
        "--embed",
        action="store_true",
        help="build sentence-transformer embeddings (needs sentence-transformers installed)",
    )
    parser.add_argument("--out", type=Path, default=None, help="write the results JSON here")
    args = parser.parse_args(argv)

    if not args.corpus.exists():
        print(f"corpus not found: {args.corpus}  (run `make data`)")
        return 1

    print("=" * 70)
    print("M6 policy retrieval benchmark")
    print("=" * 70)

    build_start = time.perf_counter()
    index = PolicyIndex.from_path(args.corpus, embed=args.embed)
    build_seconds = time.perf_counter() - build_start
    print(f"\ncorpus: {args.corpus}")
    print(
        f"chunks: {len(index.chunks)}  facts: {len(index.facts)}  "
        f"build: {build_seconds:.2f}s  embedded: {bool(index._embeddings)}"
    )

    kinds: dict[str, int] = {}
    for fact in index.facts:
        kinds[fact.kind] = kinds.get(fact.kind, 0) + 1
    print(f"fact kinds: {kinds}")

    print("\n--- 1. parser check (parsed lists vs the catalogue) ---")
    parser_result = check_parser(index)
    print(f"diagnoses: {parser_result['n_diagnoses']}")
    print(f"covered names parsed: {parser_result['covered_facts_parsed']}")
    print(f"excluded names parsed: {parser_result['excluded_facts_parsed']}")
    if parser_result["ok"]:
        print("all lists match the catalogue exactly")
    else:
        for problem in parser_result["problems"]:
            print(f"  MISMATCH {problem}")

    print("\n--- 2. decision accuracy (covered vs excluded) ---")
    decision_result = check_decisions(index)
    print(f"probes: {decision_result['n_probes']}")
    print(f"accuracy: {decision_result['accuracy']:.4f}")
    _table(
        sorted(decision_result["confusion"].items()),
        ("want -> got", "count"),
    )
    for wrong in decision_result["wrong"]:
        print(f"  WRONG {wrong}")

    print("\n--- 3. latency (structured lookup) ---")
    latency = check_latency(index)
    print(f"calls: {latency['n_calls']}")
    print(f"per lookup: {latency['ms_per_lookup']:.4f} ms")
    print(f"throughput: {latency['lookups_per_second']:.0f} lookups/s")

    print("\n--- 4. semantic search (top-3 section) ---")
    search_result = check_search(index)
    print(f"accuracy: {search_result['accuracy']:.4f}")
    _table(search_result["rows"], ("query", "top hit"))

    payload = {
        "corpus": str(args.corpus),
        "n_chunks": len(index.chunks),
        "n_facts": len(index.facts),
        "embedded": bool(index._embeddings),
        "build_seconds": round(build_seconds, 3),
        "parser": parser_result,
        "decisions": decision_result,
        "latency": latency,
        "search": {k: v for k, v in search_result.items() if k != "rows"},
    }

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nwrote {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
