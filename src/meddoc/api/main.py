"""M9: a REST API over the pipeline.

Run it::

    uvicorn meddoc.api.main:app --reload        # then open http://127.0.0.1:8000/docs

FastAPI generates the interactive docs page at ``/docs`` from the type
hints below, so you can try every endpoint from the browser, including
uploading two scans.

Endpoints
---------
GET  /health                     liveness + whether the LLM extractors are usable
GET  /samples                    the synthetic claims you can run without uploading
POST /adjudicate/sample/{id}     run one sample claim
POST /adjudicate                 upload a lab report + a claim form (PNG/JPG/PDF)

Design notes worth saying out loud in an interview
--------------------------------------------------
* The API is a thin shell: all logic lives in ``meddoc.service`` and the
  pipeline, so the Streamlit UI and this API cannot disagree.
* Handlers are plain ``def`` (not ``async def``): OCR is CPU-bound and
  blocking. FastAPI runs ``def`` handlers in a thread pool, so one slow
  scan does not freeze the event loop for every other request.
* Errors are mapped to HTTP codes on purpose: an unknown sample is 404,
  an LLM extractor without a key is 400 (the caller asked for something
  this deployment cannot do), a pipeline crash is 500.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from meddoc import service

app = FastAPI(
    title="MedDoc AI",
    description=(
        "Scanned medical documents in; APPROVE / REJECT / REVIEW out, "
        "with the reason and the policy citation."
    ),
    version="0.1.0",
)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "llm_available": service.llm_available(),
        "ocr_engines": service.OCR_ENGINES,
        "extractors": service.EXTRACTORS,
    }


@app.get("/samples")
def samples() -> list[dict[str, Any]]:
    return [
        {
            "claim_id": s.claim_id,
            "expected_decision": s.expected_decision,
            "anomalies": s.anomalies,
        }
        for s in service.list_samples()
    ]


def _run(fn: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
    try:
        return fn(*args, **kwargs)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/adjudicate/sample/{claim_id}")
def adjudicate_sample(
    claim_id: str, ocr: str = "tesseract", extractor: str = "regex"
) -> dict[str, Any]:
    sample = _run(service.get_sample, claim_id)
    result = _run(
        service.adjudicate,
        sample.lab_image,
        sample.claim_image,
        ocr=ocr,
        extractor=extractor,
        claim_id=claim_id,
    )
    result["expected_decision"] = sample.expected_decision
    return result


@app.post("/adjudicate")
def adjudicate_upload(
    lab_report: Annotated[UploadFile, File(description="Lab report scan (PNG/JPG/PDF)")],
    claim_form: Annotated[UploadFile, File(description="Claim form scan (PNG/JPG/PDF)")],
    ocr: Annotated[str, Form()] = "tesseract",
    extractor: Annotated[str, Form()] = "regex",
) -> dict[str, Any]:
    lab = (lab_report.file.read(), lab_report.filename or "lab.png")
    claim = (claim_form.file.read(), claim_form.filename or "claim.png")
    return _run(service.adjudicate_bytes, lab, claim, ocr=ocr, extractor=extractor)
