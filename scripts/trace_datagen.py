"""A guided tour of the M1 data generator, with real output.

Run it:
    python scripts/trace_datagen.py

Shows the whole chain: catalog -> anomaly injection -> PDF render ->
degradation -> ground truth. Every step prints what it produced.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402

from meddoc.datagen import degrade as deg  # noqa: E402
from meddoc.datagen.catalog import DIAGNOSES, LAB_TESTS_BY_NAME  # noqa: E402
from meddoc.datagen.generate import Generator, GeneratorConfig  # noqa: E402
from meddoc.datagen.render import render_lab_report  # noqa: E402


def banner(text: str) -> None:
    print(f"\n{'=' * 70}\n  {text}\n{'=' * 70}")


def main() -> int:
    out = REPO_ROOT / ".cache" / "trace_datagen"

    # ---------------------------------------------------------------- step 1
    banner("STEP 1  The catalog is the source of truth")
    print("""
Every diagnosis knows its typical tests, its excluded tests, and the
aliases a doctor actually writes. The generator, the ICD-10 classifier,
the policy RAG and the decision engine all read from this one file, so
they can never disagree about what "HbA1c" is.
""")
    for diagnosis in DIAGNOSES[:3]:
        print(f"  {diagnosis.code}  {diagnosis.label}")
        print(f"       aliases : {', '.join(diagnosis.aliases)}")
        print(f"       typical : {', '.join(diagnosis.typical_tests)}")
        print(f"       excluded: {', '.join(diagnosis.excluded_tests)}")
    print(f"  ... {len(DIAGNOSES)} diagnoses, {len(LAB_TESTS_BY_NAME)} lab tests total")

    # ---------------------------------------------------------------- step 2
    banner("STEP 2  Build one claim")
    print("""
A claim = a lab report + a claim form that share a patient, a date and
a provider. The lab tests are chosen mostly from the diagnosis's typical
set, so the data is clinically coherent rather than random.
""")
    generator = Generator(GeneratorConfig(n_claims=1, seed=20260314, data_dir=out))
    truth = generator._build_claim(0)  # noqa: SLF001
    lab, claim = truth.lab_report, truth.claim_form

    print(f"  claim_id    : {truth.claim_id}")
    print(f"  patient     : {lab.patient}")
    print(f"  mrn         : {lab.mrn}")
    print(f"  date        : {lab.report_date}")
    print(f"  provider    : {lab.provider}")
    print(f"  layout      : {lab.layout}")
    print(f"  diagnosis   : {claim.diagnosis_text}  -> {claim.icd10_code}")
    print(f"  lab results : {len(lab.results)}")
    for result in lab.results[:5]:
        print(f"      {result.test:<28} {result.value:>8} {result.unit:<8} {result.flag}")
    print(f"  billed items: {len(claim.billed_items)}")
    for item in claim.billed_items:
        print(f"      {item.code:<14} {item.name:<28} {item.amount:>8.2f}")

    # ---------------------------------------------------------------- step 3
    banner("STEP 3  Anomaly injection: the defect IS the label")
    print("""
Ground truth is never hand-labelled. We inject a defect, and the defect
determines the expected decision -- so the two can never contradict.
""")
    print(f"  anomalies         : {[a.kind for a in truth.anomalies]}")
    print(f"  expected decision : {truth.expected_decision}")
    print(f"  expected coverage : {truth.expected_coverage}")

    # Show what an injected defect looks like.
    print("\n  Forcing each anomaly type and the decision it implies:")
    from meddoc.datagen.catalog import DIAGNOSES_BY_CODE  # noqa: PLC0415

    for kind in ("patient_mismatch", "missing_field", "unsupported_test", "critical_value"):
        demo = generator._build_claim(0)  # noqa: SLF001
        demo.anomalies.clear()
        demo.expected_decision = "APPROVE"
        demo.expected_coverage = True
        generator._inject_anomaly(demo, DIAGNOSES_BY_CODE["E11"], np.random.default_rng(1))  # noqa: SLF001
        print(f"    {kind:<22} -> {demo.expected_decision}")

    # ---------------------------------------------------------------- step 4
    banner("STEP 4  Render the PDF")
    print("""
The renderer draws the document AND returns the exact text a perfect OCR
pass should read back. Both come from the same constants, so the ground
truth can never drift from the page -- which is what keeps CER honest.
""")
    pdf_dir = out / "pdf"
    rendered = render_lab_report(lab, pdf_dir / "lab_demo.pdf")
    print(f"  pdf written  : {rendered.pdf_path.name}")
    print("  ideal text   :")
    for line in rendered.text.splitlines()[:12]:
        print(f"      {line}")

    # ---------------------------------------------------------------- step 5
    banner("STEP 5  Degrade it into a scan")
    print("""
Rotation, blur, noise, contrast, JPEG. Each factor was calibrated in
isolation against Tesseract CER -- noise dominates, rotation and blur are
nearly free for Tesseract. So noise carries most of the severity.
""")
    from pdf2image import convert_from_path  # noqa: PLC0415

    images = convert_from_path(str(rendered.pdf_path), dpi=150)
    clean = images[0]
    print(f"  clean raster : {clean.size}")

    for profile in (deg.profile_moderate, deg.profile_harsh):
        degraded = deg.degrade(clean, profile, np.random.default_rng(3))
        print(
            f"  {profile.name:<10} rot={profile.rotation_deg:>4.1f}deg "
            f"blur={profile.blur_kernel} noise=σ{profile.noise_sigma:<5} "
            f"contrast={profile.contrast:.2f} jpeg=q{profile.jpeg_quality:<3} "
            f"-> {degraded.size}"
        )

    # ---------------------------------------------------------------- step 6
    banner("STEP 6  The full dataset")
    print("""
One seed produces the entire corpus, byte-identically. `make data`
runs exactly this.
""")
    generator2 = Generator(
        GeneratorConfig(n_claims=100, seed=20260314, n_notes=2000, scan_severity=0.7, data_dir=out)
    )
    summary = generator2.run()
    for key, value in summary.items():
        print(f"  {key:22}: {value}")

    print("\n" + "=" * 70)
    print("  Next: M2 puts Tesseract and EasyOCR behind one interface and")
    print("  measures CER for each. That is where these scans get used.")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
