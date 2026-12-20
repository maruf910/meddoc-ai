"""One file to press Run on in PyCharm / VS Code.

    python demo.py            # opens the Streamlit demo in your browser
    python demo.py cli        # runs 3 sample claims in the terminal, prints the reasoning
    python demo.py api        # starts the REST API on http://127.0.0.1:8000/docs
    python demo.py bench      # offline benchmark on 20 claims (fills docs/BENCHMARK.md)
    python demo.py test       # runs the test suite

Use the project's virtual environment as the IDE interpreter
(``.venv/bin/python``), or these imports will fail.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def run_ui() -> int:
    app = ROOT / "src" / "meddoc" / "ui" / "app.py"
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app)], cwd=ROOT)


def run_api() -> int:
    return subprocess.call(
        [sys.executable, "-m", "uvicorn", "meddoc.api.main:app", "--reload",
         "--app-dir", str(ROOT / "src")],
        cwd=ROOT,
    )


def run_cli() -> int:
    """The pipeline with no UI: easiest to step through with a debugger.

    Put a breakpoint inside ``ClaimsPipeline.run_claim`` (src/meddoc/pipeline.py)
    and run this in debug mode to watch a claim move through every stage.
    """
    from meddoc import service

    # One claim of each kind: a clean one, one a human should review, one to reject.
    samples = service.list_samples()
    picks = []
    for wanted in ("APPROVE", "REVIEW", "REJECT"):
        match = next((s for s in samples if s.expected_decision == wanted), None)
        if match:
            picks.append(match.claim_id)

    for claim_id in picks:
        sample = service.get_sample(claim_id)
        result = service.adjudicate(sample.lab_image, sample.claim_image, claim_id=claim_id)
        d = result["decision"]
        print("=" * 72)
        print(f"{claim_id}: {d['decision']}   (expected {sample.expected_decision})")
        print(f"  reason : {d['reason']}")
        print(f"  ICD-10 : {d['icd10_code']} (confidence {d['icd10_confidence']})")
        print(f"  OCR    : mean confidence {d['ocr_confidence']:.2f}")
        for f in d["findings"]:
            print(f"  [{f['severity']}] {f['rule_id']}: {f['message']}")
        for c in d["citations"]:
            print(f"  cite: {c}")
    return 0


def run_bench() -> int:
    from meddoc.eval.benchmark import main

    return main(["--limit", "20"])


def run_tests() -> int:
    return subprocess.call([sys.executable, "-m", "pytest"], cwd=ROOT)


COMMANDS = {"ui": run_ui, "api": run_api, "cli": run_cli, "bench": run_bench, "test": run_tests}

if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "ui"
    if command not in COMMANDS:
        print(__doc__)
        raise SystemExit(2)
    raise SystemExit(COMMANDS[command]())
