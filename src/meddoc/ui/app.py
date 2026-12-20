"""M9: the demo UI.

Run it::

    streamlit run src/meddoc/ui/app.py
    # or: python demo.py   (from the repo root, or press Run in your IDE)

Three tabs:

1. **Adjudicate a claim** -- pick a sample claim (or upload two scans),
   pick the OCR engine and the extractor, and watch every stage's output:
   what OCR read, what was extracted, the ICD-10 code, the rules that
   fired, the policy citation, and the final decision.
2. **Benchmarks** -- the M8 comparison table and the per-stage benchmarks
   (OCR, extraction, ICD-10, policy retrieval) from ``data/results``.
3. **How it works** -- the architecture, in one picture.

Streamlit re-runs this whole script top to bottom on every click. That
is why the expensive objects (the pipeline) are cached in
``meddoc.service.get_pipeline`` and results are kept in
``st.session_state``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Make `import meddoc` work when this file is run directly by Streamlit
# from a fresh checkout that was not `pip install -e`'d.
_SRC = Path(__file__).resolve().parents[2]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from meddoc import service  # noqa: E402
from meddoc.common.config import get_settings  # noqa: E402

st.set_page_config(page_title="MedDoc AI", page_icon="🩺", layout="wide")

DECISION_STYLE = {
    "APPROVE": ("✅", "green"),
    "REVIEW": ("🟠", "orange"),
    "REJECT": ("⛔", "red"),
}
SEVERITY_ICON = {"INFO": "ℹ️", "WARN": "⚠️", "REJECT": "⛔"}


# --- sidebar ---------------------------------------------------------------------


def sidebar() -> tuple[str, str]:
    st.sidebar.title("🩺 MedDoc AI")
    st.sidebar.caption(
        "Scanned medical documents → OCR → document intelligence → ICD-10 → "
        "insurance policy check → APPROVE / REJECT / REVIEW"
    )
    ocr = st.sidebar.selectbox(
        "OCR engine",
        service.OCR_ENGINES,
        help="Tesseract: classic LSTM OCR, ~1 s/page. EasyOCR: deep-learning "
        "(CRAFT detector + CRNN recogniser), ~15 s/page on CPU.",
    )
    llm_ok = service.llm_available()
    extractor_labels = {
        "regex": "regex (rules, free, offline)",
        "llm-text": "LLM on OCR text (Claude)",
        "llm-vision": "LLM reads the image (Claude vision)",
    }
    options = service.EXTRACTORS if llm_ok else ["regex"]
    extractor = st.sidebar.selectbox(
        "Extractor (document intelligence)",
        options,
        format_func=lambda k: extractor_labels[k],
    )
    if not llm_ok:
        st.sidebar.info(
            "LLM extractors are off: add `ANTHROPIC_API_KEY` to `.env` to enable them."
        )
    return ocr, extractor


# --- tab 1: adjudicate -----------------------------------------------------------


def pick_documents() -> tuple[Path | None, Path | None, str | None, dict | None]:
    """Returns (lab image, claim image, claim id, sample info)."""
    source = st.radio("Documents", ["Sample claim from the dataset", "Upload my own scans"],
                      horizontal=True)
    if source.startswith("Sample"):
        samples = service.list_samples()
        if not samples:
            st.error("No sample scans found. Run `make data` first.")
            return None, None, None, None
        interesting = [s for s in samples if s.expected_decision != "APPROVE"]
        only_flagged = st.checkbox(
            f"Only show claims with an injected problem ({len(interesting)})", value=False
        )
        pool = interesting if only_flagged else samples

        def label(s: service.Sample) -> str:
            extra = f" · {', '.join(s.anomalies)}" if s.anomalies else ""
            return f"{s.claim_id} · expected {s.expected_decision}{extra}"

        sample = st.selectbox("Claim", pool, format_func=label)
        info = {"expected": sample.expected_decision, "anomalies": sample.anomalies,
                "notes": sample.notes}
        return sample.lab_image, sample.claim_image, sample.claim_id, info

    col1, col2 = st.columns(2)
    lab_file = col1.file_uploader("Lab report (PNG/JPG/PDF)", type=["png", "jpg", "jpeg", "pdf"])
    claim_file = col2.file_uploader("Claim form (PNG/JPG/PDF)", type=["png", "jpg", "jpeg", "pdf"])
    if not (lab_file and claim_file):
        st.info("Upload both documents. Try the files in `data/scans/` "
                "(e.g. `lab_0005.png` with `claim_0005.png`).")
        return None, None, None, None
    workdir = get_settings().repo_root / ".cache" / "uploads"
    workdir.mkdir(parents=True, exist_ok=True)
    lab = service.to_image_file(lab_file.getvalue(), "lab_" + lab_file.name, workdir)
    claim = service.to_image_file(claim_file.getvalue(), "claim_" + claim_file.name, workdir)
    return lab, claim, None, None


def measured_ms(result: dict) -> tuple[float, float]:
    """(OCR ms, total ms) with OCR at the latency it was *measured* at.

    OCR results are cached on disk, so a repeat run of the same scan takes
    ~1 ms of OCR. Each cached result keeps the latency the engine really
    took, and we show that, so the numbers stay honest for a fresh scan.
    """
    t = result["decision"]["timing"]
    ocr_ms = sum(o["latency_ms"] for o in result["ocr"].values())
    return ocr_ms, t["total_ms"] - t["ocr_ms"] + ocr_ms


def show_decision(result: dict, info: dict | None) -> None:
    d = result["decision"]
    icon, color = DECISION_STYLE.get(d["decision"], ("❔", "gray"))
    st.markdown(f"## {icon} :{color}[{d['decision']}]")
    st.markdown(f"**Reason:** {d['reason']}")
    if info and info.get("expected"):
        match = info["expected"] == d["decision"]
        st.caption(
            f"Ground truth for this synthetic claim: **{info['expected']}** "
            f"{'— matches ✓' if match else '— does NOT match ✗'}"
            + (f" · injected: {', '.join(info['anomalies'])}" if info["anomalies"] else "")
        )

    t = d["timing"]
    cols = st.columns(5)
    cols[0].metric("OCR confidence", f"{(d['ocr_confidence'] or 0):.0%}")
    cols[1].metric("ICD-10", d["icd10_code"] or "—",
                   f"conf {d['icd10_confidence']:.2f}" if d["icd10_confidence"] else None)
    cols[2].metric("Findings", len(d["findings"]))
    cols[3].metric("Total time", f"{measured_ms(result)[1] / 1000:.2f} s",
                   help="OCR at its measured latency, even when served from the cache.")
    cost = t["cost_usd"]
    cols[4].metric("LLM cost", "free" if not cost else f"{cost * 100:.2f}¢",
                   help="List price of the LLM calls for this claim (regex is free).")


def show_findings(result: dict) -> None:
    d = result["decision"]
    if not d["findings"]:
        st.success("No rule fired: every check passed.")
    for f in d["findings"]:
        icon = SEVERITY_ICON.get(f["severity"], "•")
        with st.expander(f"{icon} {f['severity']} · `{f['rule_id']}` — {f['message']}",
                         expanded=f["severity"] == "REJECT"):
            cites = f["detail"].get("citations") if isinstance(f["detail"], dict) else None
            if cites:
                st.markdown("**Policy citation**")
                for c in cites:
                    st.markdown(f"> {c}")
            st.json(f["detail"], expanded=False)
    if d["citations"]:
        st.markdown("#### Policy citations")
        for c in d["citations"]:
            st.markdown(f"> {c}")
    if d["warnings"]:
        st.warning("Stage warnings (the pipeline degraded instead of crashing):\n\n- "
                   + "\n- ".join(d["warnings"]))


def show_extraction(result: dict) -> None:
    lab, claim = result.get("lab") or {}, result.get("claim") or {}
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Claim form")
        header = {k: claim.get(k) for k in
                  ("claim_id", "claim_date", "patient", "member_id", "provider",
                   "diagnosis_text", "icd10_code", "total_amount")}
        st.table(pd.DataFrame(header.items(), columns=["field", "value"]).astype(str))
        items = claim.get("billed_items") or []
        if items:
            st.markdown("Billed items")
            st.dataframe(pd.DataFrame(items).drop(columns=["box"], errors="ignore"),
                         hide_index=True, use_container_width=True)
        if claim.get("missing_fields"):
            st.warning(f"Missing: {', '.join(claim['missing_fields'])}")
    with c2:
        st.markdown("#### Lab report")
        header = {k: lab.get(k) for k in ("patient", "mrn", "report_date", "provider")}
        st.table(pd.DataFrame(header.items(), columns=["field", "value"]).astype(str))
        rows = lab.get("results") or []
        if rows:
            st.markdown("Results")
            st.dataframe(pd.DataFrame(rows).drop(columns=["box"], errors="ignore"),
                         hide_index=True, use_container_width=True)
        if lab.get("missing_fields"):
            st.warning(f"Missing: {', '.join(lab['missing_fields'])}")

    icd = result.get("icd")
    if icd:
        st.markdown("#### ICD-10 coding")
        alts = ", ".join(f"{c} ({p:.2f})" for c, p in icd["alternatives"])
        st.markdown(
            f"Diagnosis text **“{claim.get('diagnosis_text')}”** → **{icd['code']}** "
            f"(confidence {icd['confidence']:.2f}, margin {icd['margin']:.2f}; "
            f"runners-up: {alts or '—'})"
        )
        st.caption("A low margin between the top two codes is routed to a human: "
                   "the model is not sure *which* code, even if it is sure it is *a* code.")


def show_ocr(result: dict, lab_img: Path, claim_img: Path) -> None:
    c1, c2 = st.columns(2)
    for col, key, img in ((c1, "claim", claim_img), (c2, "lab", lab_img)):
        o = result["ocr"].get(key)
        with col:
            st.markdown(f"#### {key.title()} — what the OCR read")
            st.image(str(img), use_container_width=True)
            if o:
                st.caption(f"{o['engine']} · mean confidence {o['mean_confidence']:.0%} · "
                           f"{o['latency_ms']:.0f} ms")
                st.code(o["text"], language=None)
                if o["low_confidence_words"]:
                    st.caption("Low-confidence words (<60%): "
                               + " · ".join(o["low_confidence_words"]))


def show_timing(result: dict) -> None:
    t = result["decision"]["timing"]
    df = pd.DataFrame(
        {"stage": ["OCR", "Extraction", "ICD-10", "Policy", "Validation"],
         "ms": [measured_ms(result)[0], t["extract_ms"], t["icd_ms"], t["policy_ms"], t["validate_ms"]]}
    )
    st.bar_chart(df, x="stage", y="ms", horizontal=True)
    st.caption("OCR dominates. That is why OCR results are cached on disk and why "
               "the LLM client caches every answer.")


def tab_adjudicate(ocr: str, extractor: str) -> None:
    lab, claim, claim_id, info = pick_documents()
    if lab is None or claim is None:
        return
    if st.button("▶ Run the pipeline", type="primary"):
        with st.spinner(f"OCR ({ocr}) → {extractor} → ICD-10 → policy → rules → decision…"):
            try:
                st.session_state["result"] = service.adjudicate(
                    lab, claim, ocr=ocr, extractor=extractor, claim_id=claim_id
                )
                st.session_state["result_docs"] = (lab, claim, info)
            except Exception as exc:  # noqa: BLE001 -- show, don't crash the UI
                st.error(f"Pipeline failed: {exc}")
                return
    result = st.session_state.get("result")
    if not result:
        return
    lab, claim, info = st.session_state["result_docs"]
    show_decision(result, info)
    t1, t2, t3, t4, t5 = st.tabs(
        ["Findings & policy", "Extracted data", "OCR", "Timing", "Raw JSON"]
    )
    with t1:
        show_findings(result)
    with t2:
        show_extraction(result)
    with t3:
        show_ocr(result, lab, claim)
    with t4:
        show_timing(result)
    with t5:
        st.json(result, expanded=False)


# --- tab 2: benchmarks -----------------------------------------------------------


def _load(name: str) -> dict | None:
    path = get_settings().data_dir / "results" / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def tab_benchmarks() -> None:
    st.markdown("### End-to-end pipelines (M8)")
    bench = _load("benchmark.json")
    if bench:
        rows = [
            {
                "pipeline": r["name"],
                "status": r["status"],
                "N": r["n"],
                "decision acc.": r["decision_accuracy"],
                "decision macro-F1": r["decision_macro_f1"],
                "unsafe approvals": r["unsafe_approvals"],
                "field F1": r["field_f1"],
                "ICD acc.": r["icd_accuracy"],
                "OCR CER": r["ocr_cer"],
                "p50 s": r["p50_s"],
                "$ / 1k claims": r["usd_per_1k"],
                "failure rate": r["failure_rate"],
            }
            for r in bench["rows"]
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        fig = get_settings().repo_root / "docs" / "figures" / "accuracy_vs_cost.png"
        figs = sorted((get_settings().repo_root / "docs" / "figures").glob("confusion_*.png"))
        cols = st.columns(max(len(figs), 1) + (1 if fig.exists() else 0))
        for col, f in zip(cols, figs, strict=False):
            col.image(str(f))
        if fig.exists():
            cols[-1].image(str(fig))
    else:
        st.info("Run `python -m meddoc.eval.benchmark` to fill this table.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### OCR engines (M2) — lab reports")
        ocr = _load("ocr_benchmark.json")
        if ocr:
            st.dataframe(pd.DataFrame(ocr["rows"]), hide_index=True, use_container_width=True)
            st.caption("CER = character error rate (edit distance / reference length). "
                       "'full' = with deskew + denoise preprocessing.")
        st.markdown("### Extraction (M3)")
        ext = _load("extract_benchmark_regex.json")
        if ext:
            st.dataframe(pd.DataFrame(ext["rows"]), hide_index=True, use_container_width=True)
    with c2:
        st.markdown("### ICD-10 classifiers (M5)")
        icd = _load("icd_benchmark.json")
        if icd:
            st.dataframe(
                pd.DataFrame(
                    [{k: r.get(k) for k in ("name", "accuracy", "macro_f1", "cost_usd")}
                     for r in icd["results"]]
                ),
                hide_index=True, use_container_width=True,
            )
            st.caption(f"{icd['config']['n_test']} held-out notes, the same split for "
                       "every classifier.")
        st.markdown("### Policy retrieval (M6)")
        rag = _load("rag_benchmark.json")
        if rag:
            st.write({"coverage decision accuracy": rag["decisions"]["accuracy"],
                      "semantic search accuracy": rag["search"]["accuracy"],
                      "ms per lookup": rag["latency"]["ms_per_lookup"]})


# --- tab 3: how it works ------------------------------------------------------


ARCHITECTURE = """
```
 claim form + lab report (scan / PDF)
              │
              ▼
   OCR                 Tesseract | EasyOCR        → text + word boxes + confidence
              ▼
   Extraction          regex | LLM(text) | LLM(vision)  → typed fields (Pydantic)
              ▼
   ICD-10 coding       codebook match on the diagnosis text (+ 3 ML classifiers benchmarked)
              ▼
   Policy lookup       structured facts → covered / excluded / unknown + citation (RAG)
              ▼
   Validation rules    patient match, dates, totals, critical lab values, coverage …
              ▼
   Decision engine     APPROVE | REJECT | REVIEW  (can raise to REVIEW, never lower)
```
"""


def tab_how() -> None:
    st.markdown(ARCHITECTURE)
    st.markdown(
        """
**Three ideas carry the design**

1. **Every stage is swappable behind one interface.** The benchmark changes one stage
   (OCR engine, extractor, model) and keeps everything else identical, so a difference
   in the table is caused by that stage.
2. **Uncertainty routes to a human.** Low OCR confidence, a small ICD margin, a missing
   field or a policy the system cannot find all become **REVIEW**, never a silent APPROVE.
3. **The pipeline never sees the answer key.** Ground truth is read only by the
   evaluation harness, after the fact.

See `docs/STUDY_GUIDE.md` for a file-by-file tour mapped to interview topics.
"""
    )


def main() -> None:
    ocr, extractor = sidebar()
    st.title("MedDoc AI — medical claim adjudication")
    t1, t2, t3 = st.tabs(["Adjudicate a claim", "Benchmarks", "How it works"])
    with t1:
        tab_adjudicate(ocr, extractor)
    with t2:
        tab_benchmarks()
    with t3:
        tab_how()


main()
