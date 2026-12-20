"""M8: the evaluation harness -- one table that compares whole pipelines.

Run it::

    python -m meddoc.eval.benchmark                  # offline rows + LLM rows if a key is set
    python -m meddoc.eval.benchmark --limit 20       # quick run
    python -m meddoc.eval.benchmark --with-easyocr   # add the slow EasyOCR row

What it answers
---------------
"Which pipeline should we put in production?" is never answered by one
number. A pipeline that is 2% more accurate but 50x more expensive, or
that approves a fraudulent claim it should have flagged, is not better.
So every row reports the same set of measurements, on the *same claims*:

========================  =====================================================
column                    what it measures, and why it is there
========================  =====================================================
Decision accuracy         share of claims where APPROVE/REJECT/REVIEW matches
                          the ground truth. The business metric.
Decision macro-F1         the same, but every class counts equally. Only 3 of
                          100 claims should be rejected; accuracy alone would
                          hide a pipeline that never rejects anything.
Unsafe approvals          claims that should have been REJECT or REVIEW but
                          were APPROVED. In healthcare claims this is the
                          expensive error (paying a claim you should not), so
                          it gets its own column. Lower is better; 0 is the goal.
Field F1                  micro-F1 of the extracted fields (patient, MRN,
                          dates, every lab value, every billed amount) against
                          the truth. Measures the document-intelligence stage
                          in isolation from the rules.
ICD accuracy              the ICD-10 code the pipeline acted on vs the truth.
OCR CER                   character error rate of the OCR engine, taken from
                          the M2 OCR benchmark (lab reports, full preprocessing).
p50 latency               median seconds per claim, both documents.
$ / 1k claims             LLM spend per thousand claims at list price (cache
                          hits are counted at what they would have cost).
Failure rate              share of claims where a stage reported an error and
                          the pipeline had to degrade (e.g. an LLM timeout).
========================  =====================================================

The single most important design rule: **the pipeline never sees the truth.**
The harness runs the pipeline, *then* compares. Nothing in ``meddoc.pipeline``
imports a truth file's expected decision.

Outputs
-------
* ``data/results/benchmark.json`` -- every number, machine-readable
* ``docs/BENCHMARK.md``             -- the comparison table + confusion matrices
* ``docs/figures/*.png``            -- confusion matrix per pipeline, accuracy vs cost
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from meddoc.common.config import get_settings
from meddoc.datagen.schemas import DocumentTruth
from meddoc.eval.metrics import accuracy, confusion_matrix, macro_f1
from meddoc.extract.evaluate import ExtractorScorecard, score_extraction
from meddoc.ocr.cache import CachedOcrEngine
from meddoc.pipeline import ClaimsPipeline, PipelineConfig, PipelineResult, discover_pairs

DECISIONS = ["APPROVE", "REVIEW", "REJECT"]


# --- what a "pipeline variant" is ------------------------------------------------


@dataclass(frozen=True)
class Variant:
    """One row of the comparison table: an OCR engine + an extractor + a model."""

    name: str
    ocr: str
    extractor: str
    model: str | None = None  # only for the LLM extractors

    @property
    def needs_llm(self) -> bool:
        return self.extractor.startswith("llm")


def default_variants(with_easyocr: bool = False) -> list[Variant]:
    settings = get_settings()
    variants = [Variant("Tesseract + regex", "tesseract", "regex")]
    if with_easyocr:
        variants.append(Variant("EasyOCR + regex", "easyocr", "regex"))
    variants += [
        Variant("Tesseract + Haiku (text)", "tesseract", "llm-text", settings.fast_model),
        Variant("Tesseract + Sonnet (text)", "tesseract", "llm-text", settings.default_model),
        Variant("Vision Haiku", "tesseract", "llm-vision", settings.fast_model),
        Variant("Vision Sonnet", "tesseract", "llm-vision", settings.default_model),
    ]
    return variants


# --- one row's measurements ------------------------------------------------------


@dataclass
class VariantReport:
    variant: Variant
    status: str = "ok"  # ok | skipped: <why>
    n: int = 0
    decision_accuracy: float | None = None
    decision_macro_f1: float | None = None
    unsafe_approvals: int | None = None
    field_f1: float | None = None
    icd_accuracy: float | None = None
    ocr_cer: float | None = None
    p50_s: float | None = None
    p95_s: float | None = None
    usd_per_1k: float | None = None
    failure_rate: float | None = None
    confusion: dict[str, dict[str, int]] = field(default_factory=dict)
    wrong: list[dict[str, str]] = field(default_factory=list)
    wall_s: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.variant.name,
            "ocr": self.variant.ocr,
            "extractor": self.variant.extractor,
            "model": self.variant.model,
            "status": self.status,
            "n": self.n,
            "decision_accuracy": self.decision_accuracy,
            "decision_macro_f1": self.decision_macro_f1,
            "unsafe_approvals": self.unsafe_approvals,
            "field_f1": self.field_f1,
            "icd_accuracy": self.icd_accuracy,
            "ocr_cer": self.ocr_cer,
            "p50_s": self.p50_s,
            "p95_s": self.p95_s,
            "usd_per_1k": self.usd_per_1k,
            "failure_rate": self.failure_rate,
            "confusion": self.confusion,
            "wrong": self.wrong,
            "wall_s": round(self.wall_s, 1),
        }


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    return ordered[int(round((pct / 100) * (len(ordered) - 1)))]


def _ocr_cer(engine: str) -> float | None:
    """CER for an engine from the M2 benchmark file, if it has been run."""
    path = get_settings().data_dir / "results" / "ocr_benchmark.json"
    if not path.exists():
        return None
    rows = json.loads(path.read_text(encoding="utf-8")).get("rows", [])
    for row in rows:
        if row.get("engine") == engine and row.get("variant") == "full":
            return row.get("cer")
    return None


def _claim_seconds(result: PipelineResult) -> float:
    """Per-claim latency, with OCR at its *measured* cost.

    The OCR disk cache makes a re-run's OCR take ~1 ms. The cached
    OcrResult still carries the latency the engine measured when it
    really ran, so we swap that back in: the table reports what a
    fresh document costs, not what a re-run costs.
    """
    timing = result.decision.timing
    measured_ocr = sum(o.latency_ms for o in (result.lab_ocr, result.claim_ocr) if o)
    return max(timing.total_ms - timing.ocr_ms + measured_ocr, 0.0) / 1000


def load_truth(claim_id: str) -> DocumentTruth | None:
    path = get_settings().truth_dir / f"{claim_id}.json"
    if not path.exists():
        return None
    return DocumentTruth.model_validate(json.loads(path.read_text(encoding="utf-8")))


# --- scoring: compare pipeline output against the truth ----------------------------


def score_results(
    variant: Variant, results: list[PipelineResult], truths: dict[str, DocumentTruth]
) -> VariantReport:
    """Turn a list of pipeline results into one row of the table."""
    report = VariantReport(variant=variant, n=len(results))
    y_true: list[str] = []
    y_pred: list[str] = []
    icd_true: list[str | None] = []
    icd_pred: list[str | None] = []
    card = ExtractorScorecard(name=variant.name)
    totals: list[float] = []
    costs: list[float] = []
    failures = 0

    for result in results:
        truth = truths.get(result.claim_id or "")
        if truth is None:
            continue
        actual = result.decision.decision
        y_true.append(truth.expected_decision)
        y_pred.append(actual)
        if truth.expected_decision != actual:
            report.wrong.append(
                {
                    "claim_id": result.claim_id or "?",
                    "expected": truth.expected_decision,
                    "actual": actual,
                    "reason": result.decision.reason,
                }
            )
        icd_true.append(truth.expected_icd10)
        icd_pred.append(result.decision.icd10_code)
        if result.lab is not None and result.claim is not None:
            score_extraction(card, result.lab, result.claim, truth)
        totals.append(_claim_seconds(result))
        costs.append(result.decision.timing.cost_usd)
        if result.warnings:
            failures += 1

    if not y_true:
        report.status = "skipped: no ground truth found"
        return report

    report.decision_accuracy = round(accuracy(y_true, y_pred), 4)
    report.decision_macro_f1 = round(macro_f1(y_true, y_pred), 4)
    report.unsafe_approvals = sum(
        1 for t, p in zip(y_true, y_pred, strict=True) if t != "APPROVE" and p == "APPROVE"
    )
    report.confusion = confusion_matrix(y_true, y_pred, labels=DECISIONS)
    report.field_f1 = round(card.micro_f1, 4) if card.documents else None
    scored_icd = [(t, p) for t, p in zip(icd_true, icd_pred, strict=True) if t]
    if scored_icd:
        report.icd_accuracy = round(sum(1 for t, p in scored_icd if t == p) / len(scored_icd), 4)
    report.ocr_cer = _ocr_cer(variant.ocr)
    report.p50_s = round(_percentile(totals, 50), 3)
    report.p95_s = round(_percentile(totals, 95), 3)
    report.usd_per_1k = round(statistics.mean(costs) * 1000, 3) if costs else 0.0
    report.failure_rate = round(failures / len(results), 4)
    return report


# --- running ------------------------------------------------------------------------


def build_pipeline(variant: Variant) -> ClaimsPipeline:
    """A pipeline for one variant, with OCR served from the disk cache."""
    config = PipelineConfig(ocr_engine=variant.ocr, extractor=variant.extractor)
    ocr = CachedOcrEngine(ClaimsPipeline._build_ocr(variant.ocr))
    extractor = None
    if variant.extractor == "llm-text":
        from meddoc.extract.llm_extractor import LlmTextExtractor

        extractor = LlmTextExtractor(model=variant.model)
    elif variant.extractor == "llm-vision":
        from meddoc.extract.llm_extractor import LlmVisionExtractor

        extractor = LlmVisionExtractor(model=variant.model)
    return ClaimsPipeline(config, ocr_engine=ocr, extractor=extractor)


def run_variant(
    variant: Variant,
    pairs: list[tuple[Path, Path, str]],
    truths: dict[str, DocumentTruth],
    *,
    verbose: bool = True,
) -> VariantReport:
    if variant.needs_llm and not get_settings().anthropic_api_key:
        return VariantReport(variant=variant, status="skipped: needs ANTHROPIC_API_KEY in .env")

    started = time.perf_counter()
    pipeline = build_pipeline(variant)
    results: list[PipelineResult] = []
    for index, (lab, claim, claim_id) in enumerate(pairs, start=1):
        results.extend(pipeline.run_batch([(lab, claim, claim_id)]))
        if verbose and (index % 10 == 0 or index == len(pairs)):
            print(f"    {variant.name}: {index}/{len(pairs)} claims", flush=True)
    report = score_results(variant, results, truths)
    report.wall_s = time.perf_counter() - started
    return report


# --- reporting ----------------------------------------------------------------------


def _fmt(value: Any, kind: str = "num") -> str:
    if value is None:
        return "—"
    if kind == "pct":
        return f"{value:.1%}"
    if kind == "usd":
        return f"${value:,.2f}"
    if kind == "s":
        return f"{value:.2f} s"
    if kind == "int":
        return str(value)
    return f"{value:.3f}"


def markdown_table(reports: list[VariantReport]) -> str:
    header = (
        "| Pipeline | N | Decision acc. | Decision macro-F1 | Unsafe approvals | "
        "Field F1 | ICD acc. | OCR CER | p50 latency | $ / 1k claims | Failure rate |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    lines = []
    for r in reports:
        if r.status != "ok":
            lines.append(f"| {r.variant.name} | {r.status} |" + " |" * 9)
            continue
        lines.append(
            f"| {r.variant.name} | {r.n} | {_fmt(r.decision_accuracy, 'pct')} | "
            f"{_fmt(r.decision_macro_f1)} | {_fmt(r.unsafe_approvals, 'int')} | "
            f"{_fmt(r.field_f1)} | {_fmt(r.icd_accuracy, 'pct')} | {_fmt(r.ocr_cer)} | "
            f"{_fmt(r.p50_s, 's')} | {_fmt(r.usd_per_1k, 'usd')} | "
            f"{_fmt(r.failure_rate, 'pct')} |"
        )
    return header + "\n".join(lines) + "\n"


def _confusion_markdown(r: VariantReport) -> str:
    out = ["| expected \\ actual | " + " | ".join(DECISIONS) + " |",
           "|---|" + "---|" * len(DECISIONS)]
    for t in DECISIONS:
        row = r.confusion.get(t, {})
        out.append(f"| **{t}** | " + " | ".join(str(row.get(p, 0)) for p in DECISIONS) + " |")
    return "\n".join(out)


def write_figures(reports: list[VariantReport], out_dir: Path) -> list[Path]:
    """Confusion-matrix heatmaps and an accuracy-vs-cost scatter."""
    import matplotlib

    matplotlib.use("Agg")  # no display needed
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    done = [r for r in reports if r.status == "ok"]

    for r in done:
        matrix = [[r.confusion.get(t, {}).get(p, 0) for p in DECISIONS] for t in DECISIONS]
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
        ax.imshow(matrix, cmap="Blues")
        ax.set_xticks(range(3), DECISIONS)
        ax.set_yticks(range(3), DECISIONS)
        ax.set_xlabel("predicted")
        ax.set_ylabel("expected")
        ax.set_title(r.variant.name, fontsize=10)
        peak = max(max(row) for row in matrix) or 1
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                ax.text(j, i, str(value), ha="center", va="center",
                        color="white" if value > peak / 2 else "black")
        fig.tight_layout()
        slug = r.variant.name.lower().replace(" + ", "_").replace(" ", "_")
        slug = "".join(ch for ch in slug if ch.isalnum() or ch == "_")
        path = out_dir / f"confusion_{slug}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(path)

    if done:
        fig, ax = plt.subplots(figsize=(6, 4))
        for r in done:
            cost = max(r.usd_per_1k or 0.0, 0.01)  # log scale cannot show $0
            ax.scatter(cost, r.decision_accuracy or 0, s=60)
            ax.annotate(r.variant.name, (cost, r.decision_accuracy or 0),
                        textcoords="offset points", xytext=(6, 4), fontsize=8)
        ax.set_xscale("log")
        ax.set_xlabel("$ per 1,000 claims (log; $0 shown at $0.01)")
        ax.set_ylabel("decision accuracy")
        ax.set_title("Accuracy vs cost")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        path = out_dir / "accuracy_vs_cost.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(path)
    return written


def write_report(reports: list[VariantReport], docs_dir: Path) -> Path:
    figures = write_figures(reports, docs_dir / "figures")
    parts = [
        "# Benchmark report (M8)\n",
        "Generated by `python -m meddoc.eval.benchmark`. Every row runs the *same* claims "
        "through the *same* downstream stages (ICD-10, policy, rules, decision); only the "
        "OCR engine, extractor and model change.\n",
        markdown_table(reports),
        "\n**How to read it.** *Unsafe approvals* are claims that should have been "
        "rejected or reviewed but were approved: the costliest mistake for an insurer. "
        "*$ / 1k claims* is list price for the LLM calls (OCR is local and free). "
        "*OCR CER* comes from the M2 OCR benchmark.\n",
    ]
    if any(p.name == "accuracy_vs_cost.png" for p in figures):
        parts.append("\n![Accuracy vs cost](figures/accuracy_vs_cost.png)\n")
    for r in reports:
        if r.status != "ok":
            continue
        parts.append(f"\n## {r.variant.name}\n")
        parts.append(_confusion_markdown(r) + "\n")
        if r.wrong:
            parts.append("\nMisses (first 10):\n")
            for w in r.wrong[:10]:
                parts.append(
                    f"- `{w['claim_id']}` expected **{w['expected']}**, got "
                    f"**{w['actual']}**: {w['reason']}\n"
                )
    path = docs_dir / "BENCHMARK.md"
    docs_dir.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


# --- entry point --------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare whole pipelines (M8).")
    parser.add_argument("--limit", type=int, default=None, help="only the first N claims")
    parser.add_argument("--with-easyocr", action="store_true", help="add the slow EasyOCR row")
    parser.add_argument("--offline", action="store_true", help="skip every LLM row")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    settings = get_settings()
    pairs = discover_pairs()
    if args.limit:
        pairs = pairs[: args.limit]
    if not pairs:
        print("no scans found; run `make data` first")
        return 1
    truths = {cid: t for _, _, cid in pairs if (t := load_truth(cid)) is not None}

    variants = default_variants(with_easyocr=args.with_easyocr)
    if args.offline:
        variants = [v for v in variants if not v.needs_llm]

    print(f"Benchmarking {len(variants)} pipelines on {len(pairs)} claims\n")
    reports = []
    for variant in variants:
        print(f"  -> {variant.name}")
        report = run_variant(variant, pairs, truths)
        if report.status != "ok":
            print(f"    {report.status}")
        reports.append(report)

    print()
    print(markdown_table(reports))

    out = args.out or settings.data_dir / "results" / "benchmark.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"n_claims": len(pairs), "rows": [r.as_dict() for r in reports]}, indent=2),
        encoding="utf-8",
    )
    report_path = write_report(reports, settings.repo_root / "docs")
    print(f"wrote {out}\nwrote {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
