"""The LLM extractors: text-based and vision-based.

Two extractors, one prompt family:

* :class:`LlmTextExtractor` sends the **OCR text** to a text LLM.
* :class:`LlmVisionExtractor` sends the **scan image** to a vision LLM.

The comparison between them is the interesting one, and it is not
obvious in advance:

* The text extractor sees the OCR result, so it inherits the OCR's
  errors -- but it sees *cleaned, structured* text, and it costs far less
  (no image tokens).
* The vision extractor sees the page itself, so it can recover fields the
  OCR mangled -- but it costs more and is slower.

The key finding this module is built to produce is that **the vision
extractor's advantage is small on clean scans and large on degraded ones**,
because most OCR damage is in exactly the structured table rows that
regexes depend on.

Both extractors share the same Pydantic output schemas as the regex
extractor (:mod:`meddoc.extract.schemas`), so the evaluator scores them
identically.

Why the LLM gets a schema and a "null means absent" rule
---------------------------------------------------------
A medical extractor must be able to say "I could not read this field".
So the schema makes every field optional, and the prompt says so
explicitly. Without that instruction, models hallucinate plausible
values -- which is the single most dangerous failure mode in this
pipeline, and the one the schema alone does not prevent.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from meddoc.common.llm_client import LLMClient, LLMError
from meddoc.extract.schemas import (
    ExtractedBilledItem,
    ExtractedClaim,
    ExtractedLab,
    ExtractedLabResult,
)
from meddoc.ocr.base import OcrResult

# --- prompts ---------------------------------------------------------------

LAB_SYSTEM = """\
You extract structured data from a scanned medical laboratory report.

Rules:
- Return ONLY values that appear in the text. Never guess, never infer.
- If a field is not present or not readable, use null. A null is always
  better than a plausible guess.
- Keep the test name exactly as written on the report.
- The "value" is the text of the measurement as printed (for example
  "83", "13.4", or "Negative"). Do not convert it to a number.
- The "unit" is the unit as printed, or null if the report shows none.
- The "flag" is the H/L/N/CRIT marker, or null if there is none.
"""

CLAIM_SYSTEM = """\
You extract structured data from a scanned outpatient insurance claim form.

Rules:
- Return ONLY values that appear in the text. Never guess, never infer.
- If a field is not present or not readable, use null. A null is always
  better than a plausible guess.
- For each billed item, keep the code exactly as written.
- The "amount" is the number as printed (without thousands separators).
- The "diagnosis_text" is the diagnosis exactly as written on the form.
"""

LAB_PROMPT = """\
Extract every field from this laboratory report text.

Return JSON with this shape:
{
  "patient": string or null,
  "mrn": string or null,
  "report_date": "YYYY-MM-DD" or null,
  "provider": string or null,
  "results": [
    {"test": string, "value": string or null, "unit": string or null, "flag": string or null}
  ]
}

The OCR text may contain column rules ("|"), stray punctuation, and
merged lines. Extract what the text means, not what it looks like.

Text:
---
{text}
---
"""

CLAIM_PROMPT = """\
Extract every field from this claim form text.

Return JSON with this shape:
{
  "claim_id": string or null,
  "claim_date": "YYYY-MM-DD" or null,
  "patient": string or null,
  "member_id": string or null,
  "provider": string or null,
  "diagnosis_text": string or null,
  "total_amount": number or null,
  "billed_items": [
    {"code": string, "name": string, "amount": number}
  ]
}

The OCR text may contain column rules ("|"), stray punctuation, and
merged lines. Extract what the text means, not what it looks like.

Text:
---
{text}
---
"""

VISION_LAB_PROMPT = """\
Extract every field from this scanned laboratory report image.

Return JSON with this shape:
{
  "patient": string or null,
  "mrn": string or null,
  "report_date": "YYYY-MM-DD" or null,
  "provider": string or null,
  "results": [
    {"test": string, "value": string or null, "unit": string or null, "flag": string or null}
  ]
}

Use null for anything you cannot read clearly. Never guess a measurement.

Look at the image itself rather than trusting any pre-extracted text --
the scan may be rotated, noisy, or low contrast.
"""

VISION_CLAIM_PROMPT = """\
Extract every field from this scanned insurance claim form image.

Return JSON with this shape:
{
  "claim_id": string or null,
  "claim_date": "YYYY-MM-DD" or null,
  "patient": string or null,
  "member_id": string or null,
  "provider": string or null,
  "diagnosis_text": string or null,
  "total_amount": number or null,
  "billed_items": [
    {"code": string, "name": string, "amount": number}
  ]
}

Use null for anything you cannot read clearly. Never guess an amount.
"""


# --- payload models (what the LLM must return) -----------------------------


class LabPayload(BaseModel):
    """The raw JSON shape we ask the LLM for, before we enrich it.

    The list members are typed loosely (``Any``) on purpose. If one
    result row is malformed, we want to *skip that row*, not fail the
    whole extraction and send the document to human review. The strict
    typing lives one layer down, in
    :class:`~meddoc.extract.schemas.ExtractedLabResult`.
    """

    patient: str | None = None
    mrn: str | None = None
    report_date: str | None = None
    provider: str | None = None
    results: list[Any] = Field(default_factory=list)


class ClaimPayload(BaseModel):
    """The raw JSON shape we ask the LLM for, before we enrich it."""

    claim_id: str | None = None
    claim_date: str | None = None
    patient: str | None = None
    member_id: str | None = None
    provider: str | None = None
    diagnosis_text: str | None = None
    total_amount: float | None = None
    billed_items: list[Any] = Field(default_factory=list)


# --- helpers ---------------------------------------------------------------


def _fill(template: str, text: str) -> str:
    """Substitute the document text into a prompt template.

    We use ``str.replace`` rather than ``str.format`` on purpose: the
    prompts contain literal JSON braces (``{"patient": ...}``), and
    ``format`` would try to interpret them as field names and raise
    ``KeyError``. This is the kind of bug that only shows up when the
    prompt is actually sent.
    """
    return template.replace("{text}", text)


def _clean(value: Any) -> str | None:
    """Normalise a string-ish LLM value: strip, drop empties, drop "null"."""
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"null", "none", "n/a", "na", "unknown"}:
        return None
    return text


def _encode_image(path: Path | str) -> str:
    """Base64-encode an image for a vision request."""
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")


def _media_type(path: Path | str) -> str:
    suffix = Path(path).suffix.lower()
    return {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }.get(suffix, "image/png")


# --- extractors ------------------------------------------------------------


class BaseLlmExtractor:
    """Shared plumbing for the LLM extractors."""

    name = "llm"

    def __init__(
        self,
        client: LLMClient | None = None,
        model: str | None = None,
        max_tokens: int = 2048,
    ) -> None:
        self.client = client or LLMClient()
        self.model = model
        self.max_tokens = max_tokens

    # -- to be implemented by subclasses ---------------------------------
    def _lab_request(self, ocr: OcrResult, image: Path | None) -> Any:
        raise NotImplementedError

    def _claim_request(self, ocr: OcrResult, image: Path | None) -> Any:
        raise NotImplementedError

    # -- public API ------------------------------------------------------
    def extract_lab(
        self, ocr: OcrResult, image: Path | str | None = None
    ) -> tuple[ExtractedLab, str | None]:
        """Extract a lab report. Returns ``(lab, error)``."""
        image_path = Path(image) if image else None
        try:
            payload, error = self._lab_request(ocr, image_path)
        except LLMError as exc:
            return (
                ExtractedLab(extractor=self.name, missing_fields=["*llm_error"]),
                f"llm_error: {exc}",
            )
        if payload is None:
            return (
                ExtractedLab(extractor=self.name, missing_fields=["*llm_error"]),
                error or "unknown error",
            )
        return self._lab_from_payload(payload), None

    def extract_claim(
        self, ocr: OcrResult, image: Path | str | None = None
    ) -> tuple[ExtractedClaim, str | None]:
        """Extract a claim form. Returns ``(claim, error)``."""
        image_path = Path(image) if image else None
        try:
            payload, error = self._claim_request(ocr, image_path)
        except LLMError as exc:
            return (
                ExtractedClaim(extractor=self.name, missing_fields=["*llm_error"]),
                f"llm_error: {exc}",
            )
        if payload is None:
            return (
                ExtractedClaim(extractor=self.name, missing_fields=["*llm_error"]),
                error or "unknown error",
            )
        return self._claim_from_payload(payload), None

    # -- payload -> schema ------------------------------------------------
    def _lab_from_payload(self, payload: Any) -> ExtractedLab:
        lab = ExtractedLab(extractor=self.name)
        lab.patient = _clean(payload.patient)
        lab.mrn = _clean(payload.mrn)
        lab.provider = _clean(payload.provider)

        date_value = _clean(payload.report_date)
        if date_value:
            from datetime import datetime

            for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%m/%d/%Y"):
                try:
                    lab.report_date = datetime.strptime(date_value, fmt).date()
                    break
                except ValueError:
                    continue

        for row in payload.results or []:
            if not isinstance(row, dict):
                continue
            test = _clean(row.get("test"))
            if not test:
                continue
            lab.results.append(
                ExtractedLabResult(
                    test=test,
                    value=_clean(row.get("value")),
                    unit=_clean(row.get("unit")),
                    flag=_clean(row.get("flag")),
                )
            )

        for name, value in (
            ("patient", lab.patient),
            ("mrn", lab.mrn),
            ("report_date", lab.report_date),
            ("provider", lab.provider),
        ):
            if value is None:
                lab.missing_fields.append(name)
        if not lab.results:
            lab.missing_fields.append("results")
        return lab

    def _claim_from_payload(self, payload: Any) -> ExtractedClaim:
        claim = ExtractedClaim(extractor=self.name)
        claim.claim_id = _clean(payload.claim_id)
        claim.patient = _clean(payload.patient)
        claim.member_id = _clean(payload.member_id)
        claim.provider = _clean(payload.provider)
        claim.diagnosis_text = _clean(payload.diagnosis_text)

        date_value = _clean(payload.claim_date)
        if date_value:
            from datetime import datetime

            for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%m/%d/%Y"):
                try:
                    claim.claim_date = datetime.strptime(date_value, fmt).date()
                    break
                except ValueError:
                    continue

        amount = payload.total_amount
        if amount is not None:
            try:
                claim.total_amount = float(amount)
            except (TypeError, ValueError):
                claim.total_amount = None

        for row in payload.billed_items or []:
            if not isinstance(row, dict):
                continue
            code = _clean(row.get("code"))
            if not code:
                continue
            row_amount = row.get("amount")
            try:
                parsed_amount = float(row_amount) if row_amount is not None else None
            except (TypeError, ValueError):
                parsed_amount = None
            claim.billed_items.append(
                ExtractedBilledItem(
                    code=code,
                    name=_clean(row.get("name")),
                    amount=parsed_amount,
                )
            )

        for name, value in (
            ("claim_id", claim.claim_id),
            ("claim_date", claim.claim_date),
            ("patient", claim.patient),
            ("member_id", claim.member_id),
            ("provider", claim.provider),
            ("diagnosis_text", claim.diagnosis_text),
        ):
            if value is None:
                claim.missing_fields.append(name)
        if not claim.billed_items:
            claim.missing_fields.append("billed_items")
        return claim


class LlmTextExtractor(BaseLlmExtractor):
    """Sends the OCR text to a text LLM."""

    name = "llm-text"

    def _lab_request(self, ocr: OcrResult, image: Path | None) -> Any:
        payload, error = self.client.complete_json(
            _fill(LAB_PROMPT, ocr.text),
            schema=LabPayload,
            system=LAB_SYSTEM,
            model=self.model,
            max_tokens=self.max_tokens,
        )
        return payload, error

    def _claim_request(self, ocr: OcrResult, image: Path | None) -> Any:
        payload, error = self.client.complete_json(
            _fill(CLAIM_PROMPT, ocr.text),
            schema=ClaimPayload,
            system=CLAIM_SYSTEM,
            model=self.model,
            max_tokens=self.max_tokens,
        )
        return payload, error


class LlmVisionExtractor(BaseLlmExtractor):
    """Sends the scan image to a vision LLM."""

    name = "llm-vision"

    def __init__(
        self,
        client: LLMClient | None = None,
        model: str | None = None,
        max_tokens: int = 2048,
        media_type: str = "image/png",
    ) -> None:
        super().__init__(client=client, model=model, max_tokens=max_tokens)
        self.media_type = media_type

    def _image_part(self, image: Path) -> dict[str, Any]:
        return {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": self.media_type,
                "data": _encode_image(image),
            },
        }

    def _lab_request(self, ocr: OcrResult, image: Path | None) -> Any:
        if image is None:
            return None, "vision extractor needs an image path"
        payload, error = self.client.complete_json(
            VISION_LAB_PROMPT,
            schema=LabPayload,
            system=LAB_SYSTEM,
            images=[self._image_part(image)],
            model=self.model,
            max_tokens=self.max_tokens,
        )
        return payload, error

    def _claim_request(self, ocr: OcrResult, image: Path | None) -> Any:
        if image is None:
            return None, "vision extractor needs an image path"
        payload, error = self.client.complete_json(
            VISION_CLAIM_PROMPT,
            schema=ClaimPayload,
            system=CLAIM_SYSTEM,
            images=[self._image_part(image)],
            model=self.model,
            max_tokens=self.max_tokens,
        )
        return payload, error
