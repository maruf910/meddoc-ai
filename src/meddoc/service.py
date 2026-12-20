"""The thin layer that the UI (Streamlit) and the API (FastAPI) share.

Why a separate module? The UI and the API must give the *same answer*
for the same documents. If each built its own pipeline, they would
drift apart the first time someone changed a default. So both call
:func:`adjudicate` here, and this module calls :class:`ClaimsPipeline`.

    Streamlit UI ─┐
                  ├─▶ service.adjudicate() ─▶ ClaimsPipeline.run_claim()
    FastAPI     ──┘

It also does the three chores that do not belong in the pipeline:

* keeps one pipeline per configuration alive (building one loads the
  OCR engine, the ICD codebook and the policy index: seconds, not ms);
* turns an uploaded PDF into an image the OCR engine can read;
* turns the result into plain JSON-able dicts, including the raw OCR
  text so a reviewer can see exactly what the machine read.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from meddoc.common.config import get_settings
from meddoc.pipeline import ClaimsPipeline, PipelineConfig, PipelineResult, discover_pairs

OCR_ENGINES = ["tesseract", "easyocr"]
EXTRACTORS = ["regex", "llm-text", "llm-vision"]


@dataclass(frozen=True)
class Sample:
    """One claim from the synthetic dataset: two scans plus the ground truth."""

    claim_id: str
    lab_image: Path
    claim_image: Path
    expected_decision: str | None
    anomalies: list[str]
    notes: str


def llm_available() -> bool:
    """True when an Anthropic API key is configured in .env."""
    return bool(get_settings().anthropic_api_key)


@lru_cache(maxsize=8)
def get_pipeline(ocr: str = "tesseract", extractor: str = "regex") -> ClaimsPipeline:
    """One long-lived pipeline per (OCR engine, extractor), OCR disk-cached."""
    from meddoc.ocr.cache import CachedOcrEngine

    if ocr not in OCR_ENGINES:
        raise ValueError(f"unknown OCR engine {ocr!r}; choose from {OCR_ENGINES}")
    if extractor not in EXTRACTORS:
        raise ValueError(f"unknown extractor {extractor!r}; choose from {EXTRACTORS}")
    if extractor.startswith("llm") and not llm_available():
        raise RuntimeError(
            "The LLM extractors need ANTHROPIC_API_KEY in .env (see .env.example)."
        )
    engine = CachedOcrEngine(ClaimsPipeline._build_ocr(ocr))
    pipeline = ClaimsPipeline(PipelineConfig(ocr_engine=ocr, extractor=extractor), ocr_engine=engine)
    # Warm up the lazy stages now, so the first claim's latency measures
    # the claim and not the one-off loading of the ICD codebook and policy index.
    pipeline._ensure_icd()
    pipeline._ensure_policy()
    return pipeline


def list_samples() -> list[Sample]:
    """Every claim in the dataset that has both scans on disk."""
    truth_dir = get_settings().truth_dir
    samples = []
    for lab, claim, claim_id in discover_pairs():
        if not (lab.exists() and claim.exists()):
            continue
        truth = json.loads((truth_dir / f"{claim_id}.json").read_text(encoding="utf-8"))
        samples.append(
            Sample(
                claim_id=claim_id,
                lab_image=lab,
                claim_image=claim,
                expected_decision=truth.get("expected_decision"),
                anomalies=[a.get("kind", "?") for a in truth.get("anomalies", [])],
                notes=truth.get("notes", ""),
            )
        )
    return samples


def get_sample(claim_id: str) -> Sample:
    for sample in list_samples():
        if sample.claim_id == claim_id:
            return sample
    raise KeyError(f"no sample claim {claim_id!r}")


def to_image_file(data: bytes, filename: str, workdir: Path) -> Path:
    """Write an upload to disk; a PDF becomes a PNG of its first page.

    Scanned PDFs are just images in a wrapper, and the OCR engines read
    images. (Born-digital PDFs could skip OCR entirely with pdfplumber,
    see ``ocr/pdf.py``; the demo keeps one path for simplicity.)
    """
    suffix = Path(filename).suffix.lower() or ".png"
    path = workdir / f"upload_{abs(hash(filename))}{suffix}"
    path.write_bytes(data)
    if suffix == ".pdf":
        from pdf2image import convert_from_path

        page = convert_from_path(str(path), dpi=200, first_page=1, last_page=1)[0]
        png = path.with_suffix(".png")
        page.save(png)
        return png
    return path


def adjudicate(
    lab_image: Path | str,
    claim_image: Path | str,
    *,
    ocr: str = "tesseract",
    extractor: str = "regex",
    claim_id: str | None = None,
) -> dict[str, Any]:
    """Run one claim and return everything as a JSON-able dict."""
    pipeline = get_pipeline(ocr, extractor)
    result = pipeline.run_claim(lab_image, claim_image, claim_id=claim_id)
    return result_to_dict(result)


def adjudicate_bytes(
    lab: tuple[bytes, str],
    claim: tuple[bytes, str],
    *,
    ocr: str = "tesseract",
    extractor: str = "regex",
) -> dict[str, Any]:
    """Same as :func:`adjudicate`, for uploaded files ``(bytes, filename)``."""
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        lab_path = to_image_file(lab[0], "lab_" + lab[1], workdir)
        claim_path = to_image_file(claim[0], "claim_" + claim[1], workdir)
        return adjudicate(lab_path, claim_path, ocr=ocr, extractor=extractor)


def result_to_dict(result: PipelineResult) -> dict[str, Any]:
    payload = result.to_dict()
    payload["ocr"] = {
        name: {
            "engine": o.engine,
            "text": o.text,
            "mean_confidence": round(o.mean_confidence, 4),
            "latency_ms": o.latency_ms,
            "low_confidence_words": [w.text for w in o.low_confidence_words][:40],
        }
        for name, o in (("lab", result.lab_ocr), ("claim", result.claim_ocr))
        if o is not None
    }
    return payload


__all__ = [
    "EXTRACTORS",
    "OCR_ENGINES",
    "Sample",
    "adjudicate",
    "adjudicate_bytes",
    "get_pipeline",
    "get_sample",
    "list_samples",
    "llm_available",
]
