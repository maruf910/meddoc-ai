"""The end-to-end pipeline.

    scan ──▶ OCR ──▶ extraction ──▶ ICD-10 ──▶ policy ──▶ validation ──▶ decision

Every stage is swappable, and the stages talk to each other through
plain data -- no stage knows what the next one does. That is the same
seam a Spring Boot pipeline uses: a stage is a component with an
interface, and swapping the OCR engine or the extractor does not touch
anything downstream.

Two properties make the pipeline trustworthy
---------------------------------------------

**A stage failure degrades, it does not abort.** If the LLM extractor
times out, the claim still gets a decision -- REVIEW, with the error
recorded. If the ICD classifier fails to produce a code, the claim
still gets adjudicated on the rules that do not need one. This is not
optimism; it is the requirement. A claims processor cannot have a
batch of 10,000 documents where one API hiccup stops the run.

**The pipeline never sees the ground truth.** It reads scans and
produces decisions. The truth files are read only by the evaluation
harness, which is the only thing allowed to compare the two. If the
pipeline could read the expected decision, every number in the
README would be meaningless.

Where the extractor varies
--------------------------
The extractor is the one stage with a real quality/cost trade-off, so
it is a first-class option:

* ``regex`` -- deterministic, free, milliseconds. Loses on unusual
  layouts and OCR noise.
* ``llm-text`` -- costs money per document, reads damaged layouts
  better. The cache means a re-run is free.
* ``llm-vision`` -- sends the image itself. The most robust and the
  most expensive.

Everything downstream is identical. That is what makes the M8
comparison meaningful: the only variable is the extractor.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from meddoc.common.config import get_settings
from meddoc.decision.engine import DecisionEngine, DecisionResult, StageTiming
from meddoc.extract.schemas import ExtractedClaim, ExtractedLab
from meddoc.icd.base import IcdClassifier, IcdPrediction
from meddoc.ocr.base import OcrEngine, OcrResult
from meddoc.rag.stage import PolicyStage
from meddoc.validate.engine import RuleEngine
from meddoc.validate.schemas import ValidationContext

logger = logging.getLogger(__name__)


# --- the extractor contract --------------------------------------------------


class Extractor(Protocol):
    """The interface the pipeline needs from an extraction stage.

    Note it returns ``(extraction, error)`` rather than raising. That
    is deliberate: extraction failure is an expected operational
    outcome, not an exception, and the pipeline has to keep going.
    """

    name: str

    def extract_lab(
        self, ocr: OcrResult, image: Path | None = None
    ) -> tuple[ExtractedLab, str | None]: ...

    def extract_claim(
        self, ocr: OcrResult, image: Path | None = None
    ) -> tuple[ExtractedClaim, str | None]: ...


class RegexExtractorAdapter:
    """Wraps the M3 regex extractor in the pipeline's extractor contract.

    The regex functions are free functions with a different signature,
    so this adapter is what lets the pipeline treat them as one more
    swappable stage rather than special-casing them.
    """

    name = "regex"

    def extract_lab(
        self, ocr: OcrResult, image: Path | None = None
    ) -> tuple[ExtractedLab, str | None]:
        from meddoc.extract.regex_extractor import extract_lab

        return extract_lab(ocr), None

    def extract_claim(
        self, ocr: OcrResult, image: Path | None = None
    ) -> tuple[ExtractedClaim, str | None]:
        from meddoc.extract.regex_extractor import extract_claim

        return extract_claim(ocr), None


# --- pipeline configuration ---------------------------------------------------


@dataclass
class PipelineConfig:
    """Which stages to run, and with what.

    Every stage can be switched off, because "what does the system do
    without the policy lookup?" is a question the evaluation harness
    has to be able to ask.
    """

    ocr_engine: str = "tesseract"
    extractor: str = "regex"
    use_icd: bool = True
    use_policy: bool = True


# --- per-claim result --------------------------------------------------------


@dataclass
class PipelineResult:
    """Everything the pipeline produced for one claim.

    The stages' intermediate outputs are kept, because when a decision
    is wrong the first question is always "which stage went wrong?".
    """

    claim_id: str | None
    decision: DecisionResult
    lab: ExtractedLab | None = None
    claim: ExtractedClaim | None = None
    icd: IcdPrediction | None = None
    ocr: OcrResult | None = None
    lab_ocr: OcrResult | None = None
    claim_ocr: OcrResult | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "decision": self.decision.to_dict(),
            "lab": self.lab.as_dict() if self.lab else None,
            "claim": self.claim.as_dict() if self.claim else None,
            "icd": self.icd.to_dict() if self.icd else None,
            "warnings": self.warnings,
        }


# --- the pipeline -------------------------------------------------------------


class ClaimsPipeline:
    """Runs one claim, or a batch of them, through every stage.

    The pipeline holds the *expensive* things -- the OCR engine, the
    trained ICD classifier, the policy index -- because building them
    per claim would dominate the runtime. The same reasoning applies
    to the LLM client's disk cache.
    """

    def __init__(
        self,
        config: PipelineConfig | None = None,
        *,
        ocr_engine: OcrEngine | None = None,
        extractor: Extractor | None = None,
        icd_classifier: IcdClassifier | None = None,
        policy_stage: PolicyStage | None = None,
        rule_engine: RuleEngine | None = None,
        decision_engine: DecisionEngine | None = None,
    ) -> None:
        self.config = config or PipelineConfig()
        self.ocr_engine = ocr_engine or self._build_ocr(self.config.ocr_engine)
        self.extractor = extractor or self._build_extractor(self.config.extractor)
        self.icd_classifier = icd_classifier
        self.policy_stage = policy_stage
        self.rule_engine = rule_engine or RuleEngine()
        self.decision_engine = decision_engine or DecisionEngine()

        # Lazily built, because both are expensive and both are
        # optional. Building them in __init__ would mean a pipeline
        # that never codes a claim still loads a model.
        self._icd_ready = icd_classifier is not None
        self._policy_ready = policy_stage is not None

    # -- construction ------------------------------------------------------

    @staticmethod
    def _build_ocr(name: str) -> OcrEngine:
        if name == "tesseract":
            from meddoc.ocr.tesseract import TesseractEngine

            return TesseractEngine()
        if name == "easyocr":
            from meddoc.ocr.easyocr_engine import EasyOcrEngine

            return EasyOcrEngine()
        raise ValueError(f"unknown OCR engine: {name!r}")

    @staticmethod
    def _build_extractor(name: str) -> Extractor:
        if name == "regex":
            return RegexExtractorAdapter()
        if name == "llm-text":
            from meddoc.extract.llm_extractor import LlmTextExtractor

            return LlmTextExtractor()
        if name == "llm-vision":
            from meddoc.extract.llm_extractor import LlmVisionExtractor

            return LlmVisionExtractor()
        raise ValueError(f"unknown extractor: {name!r}")

    def _ensure_icd(self) -> IcdClassifier | None:
        """Build the ICD classifier on first use.

        The stage is a *codebook* lookup, not the M5 note classifier:
        the claim form carries a short diagnosis phrase ("T2DM, known
        case"), not a clinical note, and the M5 TF-IDF model -- trained
        on long notes that never name the diagnosis -- gets 0.13-0.42
        confidence on that phrase. Policy Section 6 says to code the
        "code whose description best matches the documented diagnosis
        text", which is a description match, not a note classification.
        """
        if self._icd_ready:
            return self.icd_classifier
        if not self.config.use_icd:
            return None

        from meddoc.icd.codebook import CodebookIcdClassifier

        self.icd_classifier = CodebookIcdClassifier()
        self._icd_ready = True
        return self.icd_classifier

    def _ensure_policy(self) -> PolicyStage | None:
        if self._policy_ready:
            return self.policy_stage
        if not self.config.use_policy:
            return None
        try:
            self.policy_stage = PolicyStage.default()
        except FileNotFoundError:
            logger.warning("policy corpus not found; the coverage rules will stay dormant")
            self.config.use_policy = False
            return None
        self._policy_ready = True
        return self.policy_stage

    def _llm_list_cost(self) -> float:
        """Running LLM cost of the extractor, 0.0 for non-LLM extractors."""
        client = getattr(self.extractor, "client", None)
        usage = getattr(client, "total_usage", None)
        return float(getattr(usage, "list_cost_usd", 0.0) or 0.0)

    # -- one claim ---------------------------------------------------------

    def run_claim(
        self,
        lab_image: Path | str,
        claim_image: Path | str,
        *,
        claim_id: str | None = None,
    ) -> PipelineResult:
        """Run one claim pair through every stage."""
        from PIL import Image

        timing = StageTiming()
        warnings: list[str] = []
        total_start = time.perf_counter()

        lab_path = Path(lab_image)
        claim_path = Path(claim_image)

        # --- OCR ----------------------------------------------------------
        ocr_start = time.perf_counter()
        with Image.open(lab_path) as image:
            lab_ocr = self.ocr_engine.recognize(image.convert("RGB"))
        with Image.open(claim_path) as image:
            claim_ocr = self.ocr_engine.recognize(image.convert("RGB"))
        timing.ocr_ms = (time.perf_counter() - ocr_start) * 1000

        # --- extraction ---------------------------------------------------
        extract_start = time.perf_counter()
        cost_before = self._llm_list_cost()
        lab, lab_error = self.extractor.extract_lab(lab_ocr, lab_path)
        claim, claim_error = self.extractor.extract_claim(claim_ocr, claim_path)
        timing.extract_ms = (time.perf_counter() - extract_start) * 1000
        # The production price of this claim's LLM calls. Cache hits are
        # counted at what they would have cost, so a re-run reports the
        # same $/claim as the first run (see Usage.list_cost_usd).
        timing.cost_usd = self._llm_list_cost() - cost_before
        if lab_error:
            warnings.append(f"lab extraction: {lab_error}")
        if claim_error:
            warnings.append(f"claim extraction: {claim_error}")

        if claim_id is None:
            claim_id = claim.claim_id

        # --- ICD-10 -------------------------------------------------------
        icd: IcdPrediction | None = None
        icd_start = time.perf_counter()
        classifier = self._ensure_icd()
        # Policy Section 6: the code is the one whose description best
        # matches the *documented diagnosis text* -- the line on the
        # claim form, not the lab's findings.
        diagnosis_text = (claim.diagnosis_text or "").strip()
        if classifier is not None and diagnosis_text:
            try:
                icd = classifier.predict(diagnosis_text)
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"icd classification failed: {exc}")
        timing.icd_ms = (time.perf_counter() - icd_start) * 1000

        # The ICD code the pipeline acts on. A confident classifier
        # overrides what the form says; an unsure one does not.
        icd_code = claim.icd10_code
        if icd is not None and icd.is_confident():
            icd_code = icd.code

        # --- policy -------------------------------------------------------
        policy_start = time.perf_counter()
        stage = self._ensure_policy()
        ctx = ValidationContext(
            lab=lab,
            claim=claim,
            icd10_code=icd_code,
            icd10_confidence=icd.confidence if icd else None,
        )
        if stage is not None and icd_code:
            try:
                stage.annotate(ctx)
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"policy lookup failed: {exc}")
        timing.policy_ms = (time.perf_counter() - policy_start) * 1000

        # --- validation ---------------------------------------------------
        validate_start = time.perf_counter()
        report = self.rule_engine.validate(ctx)
        timing.validate_ms = (time.perf_counter() - validate_start) * 1000

        # --- decision -----------------------------------------------------
        confidences = [c for c in (lab_ocr.mean_confidence, claim_ocr.mean_confidence) if c]
        ocr_confidence = sum(confidences) / len(confidences) if confidences else None

        decision = self.decision_engine.decide(
            report,
            icd10_code=icd_code,
            icd10_confidence=icd.confidence if icd else None,
            icd10_margin=icd.margin if icd else None,
            icd10_alternatives=icd.alternatives if icd else None,
            ocr_confidence=ocr_confidence,
            extractor=self.extractor.name,
            timing=timing,
            warnings=warnings,
        )

        timing.total_ms = (time.perf_counter() - total_start) * 1000
        decision.timing = timing

        return PipelineResult(
            claim_id=claim_id,
            decision=decision,
            lab=lab,
            claim=claim,
            icd=icd,
            ocr=lab_ocr,
            lab_ocr=lab_ocr,
            claim_ocr=claim_ocr,
            warnings=warnings,
        )

    # -- a batch -----------------------------------------------------------

    def run_batch(
        self,
        pairs: list[tuple[Path | str, Path | str, str | None]],
    ) -> list[PipelineResult]:
        """Run a batch of claims.

        Batch adjudication is the real workload: thousands of claims a
        night, of which some will be unreadable. A claim that fails
        still gets a REVIEW decision rather than taking the batch
        down.
        """
        results: list[PipelineResult] = []
        for lab_image, claim_image, claim_id in pairs:
            try:
                results.append(self.run_claim(lab_image, claim_image, claim_id=claim_id))
            except Exception as exc:  # noqa: BLE001
                logger.exception("claim %s failed", claim_id)
                results.append(self._failed_result(claim_id, exc))
        return results

    def _failed_result(self, claim_id: str | None, exc: Exception) -> PipelineResult:
        """A pipeline crash still produces a decision.

        The claim goes to REVIEW with the error attached. A crash is a
        bug, but the operational response to a bug is not "stop
        processing claims" -- it is "route this one to a human and
        keep going".
        """
        from meddoc.validate.schemas import Finding, Severity, ValidationReport

        report = ValidationReport(
            claim_id=claim_id,
            decision="REVIEW",
            findings=[
                Finding(
                    rule_id="pipeline_error",
                    severity=Severity.WARN,
                    subject="both",
                    message=f"The pipeline could not process this claim: {exc}",
                )
            ],
        )
        decision = self.decision_engine.decide(
            report,
            warnings=[f"pipeline_error: {exc}"],
        )
        return PipelineResult(
            claim_id=claim_id,
            decision=decision,
            warnings=[f"pipeline_error: {exc}"],
        )


def discover_pairs(truth_dir: Path | None = None) -> list[tuple[Path, Path, str]]:
    """Find the (lab scan, claim scan, claim id) triples on disk.

    We read the truth files only for their *file references* -- the
    paths to the images and the claim id. No expected decision is
    read here; that stays with the evaluation harness.
    """
    settings = get_settings()
    truth_dir = truth_dir or settings.truth_dir
    scans_dir = settings.scans_dir

    pairs: list[tuple[Path, Path, str]] = []
    for path in sorted(truth_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        scans = payload.get("scan_files") or {}
        lab_name = scans.get("lab_report")
        claim_name = scans.get("claim_form")
        if not lab_name or not claim_name:
            continue
        pairs.append(
            (
                scans_dir / lab_name,
                scans_dir / claim_name,
                payload.get("claim_id", path.stem),
            )
        )
    return pairs


__all__ = [
    "ClaimsPipeline",
    "Extractor",
    "PipelineConfig",
    "PipelineResult",
    "RegexExtractorAdapter",
    "discover_pairs",
]
