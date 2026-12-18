"""Validate a generated dataset and report its quality metrics.

Run after `make data`:

    python scripts/validate_dataset.py            # summary only
    python scripts/validate_dataset.py --ocr      # also measure CER (slow)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from meddoc.datagen.dataset import Dataset  # noqa: E402
from meddoc.eval.metrics import character_error_rate, word_error_rate  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate the MedDoc AI dataset.")
    parser.add_argument("--root", type=Path, default=None, help="dataset root directory")
    parser.add_argument("--ocr", action="store_true", help="also measure OCR CER (slow)")
    parser.add_argument("--limit", type=int, default=25, help="how many docs to OCR")
    args = parser.parse_args()

    dataset = Dataset(args.root)
    if not dataset.exists():
        print("No dataset found. Run `make data` first.")
        return 1

    summary = dataset.summary()
    print("=" * 62)
    print("DATASET SUMMARY")
    print("=" * 62)
    for key, value in summary.items():
        print(f"  {key:22}: {value}")

    items = list(dataset)
    print(f"\n  claims loaded        : {len(items)}")
    print(f"  policy docs          : {len(dataset.policies())}")
    print(f"  icd10 notes          : {len(dataset.notes())}")

    # --- ground-truth consistency ---
    problems: list[str] = []
    decisions: dict[str, int] = {}
    for item in items:
        truth = item.truth
        decisions[truth.expected_decision] = decisions.get(truth.expected_decision, 0) + 1
        kinds = {a.kind for a in truth.anomalies}
        if truth.expected_decision == "APPROVE" and kinds:
            problems.append(f"{item.claim_id}: APPROVE but has anomalies {kinds}")
        if truth.expected_decision == "REJECT" and not (
            kinds & {"unsupported_test", "coverage_exclusion"}
        ):
            problems.append(f"{item.claim_id}: REJECT without an exclusion anomaly")
        if truth.expected_decision == "REVIEW" and not kinds:
            problems.append(f"{item.claim_id}: REVIEW without an anomaly")
        for kind in ("lab_report", "claim_form"):
            if not item.ideal_for(kind):
                problems.append(f"{item.claim_id}: missing ideal text for {kind}")

    print(f"\n  decisions            : {decisions}")
    print(f"  ground-truth problems: {len(problems)}")
    for problem in problems[:10]:
        print(f"    ! {problem}")

    # --- OCR quality (optional) ---
    if args.ocr:
        print("\n" + "=" * 62)
        print("OCR QUALITY (Tesseract, born-digital PDF vs degraded scan)")
        print("=" * 62)
        import pytesseract
        from PIL import Image

        pdf_cers: list[float] = []
        scan_cers: list[float] = []
        scan_wers: list[float] = []

        subset = items[: args.limit]
        for item in subset:
            for kind in ("lab_report", "claim_form"):
                ideal = item.ideal_for(kind)

                # Born-digital path: text straight out of the PDF.
                try:
                    import pdfplumber

                    with pdfplumber.open(item.pdf_for(kind)) as pdf:
                        text = "\n".join(p.extract_text() or "" for p in pdf.pages)
                    pdf_cers.append(character_error_rate(ideal, text))
                except Exception as exc:  # noqa: BLE001
                    print(f"    ! pdfplumber failed on {item.claim_id}/{kind}: {exc}")

                # Scan path: degraded image -> OCR.
                scan = item.scan_for(kind)
                if scan.exists():
                    ocr_text = pytesseract.image_to_string(Image.open(scan))
                    scan_cers.append(character_error_rate(ideal, ocr_text))
                    scan_wers.append(word_error_rate(ideal, ocr_text))

        if pdf_cers:
            print(f"  PDF  path CER (n={len(pdf_cers):3}) : {sum(pdf_cers) / len(pdf_cers):.4f}")
        if scan_cers:
            print(f"  scan path CER (n={len(scan_cers):3}) : {sum(scan_cers) / len(scan_cers):.4f}")
            print(f"  scan path WER (n={len(scan_wers):3}) : {sum(scan_wers) / len(scan_wers):.4f}")

    print(
        "\n"
        + ("VALIDATION PASSED" if not problems else f"VALIDATION FOUND {len(problems)} PROBLEMS")
    )
    return 0 if not problems else 2


if __name__ == "__main__":
    raise SystemExit(main())
