.PHONY: help install dev test lint fmt typecheck data validate-data pipeline eval eval-offline ui api all clean cache-stats cache-demo trace-llm trace-datagen validate-claims bench-icd bench-rag

PY ?= .venv/bin/python
PIP ?= .venv/bin/pip

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install:  ## Install runtime dependencies
	$(PIP) install -r requirements.txt

dev: install  ## Install runtime + dev dependencies
	$(PIP) install -e ".[dev]" || $(PIP) install pytest ruff python-dotenv tenacity anthropic pydantic

test:  ## Run the test suite
	$(PY) -m pytest

lint:  ## Lint with ruff
	$(PY) -m ruff check src tests

fmt:  ## Auto-format with ruff
	$(PY) -m ruff format src tests
	$(PY) -m ruff check --fix src tests

typecheck:  ## Type-check with mypy (optional)
	$(PY) -m mypy src/meddoc || true

data:  ## Generate synthetic claims, lab reports and policies (M1+)
	$(PY) -m meddoc.datagen.generate

validate-data:  ## Check dataset consistency and report OCR quality
	$(PY) scripts/validate_dataset.py --ocr

bench-ocr:  ## Benchmark OCR engines and print the CER/WER table (M2)
	$(PY) scripts/bench_ocr.py --limit 50 --engines tesseract easyocr

bench-ocr-fast:  ## Quick OCR benchmark on 10 documents, Tesseract only
	$(PY) scripts/bench_ocr.py --limit 10 --engines tesseract --variants raw full

bench-extract:  ## Compare extractors (regex vs LLM) on field-level F1 (M3)
	$(PY) scripts/bench_extract.py --limit 30

validate-claims:  ## Run the rule engine over the dataset
	$(PY) scripts/validate_claims.py --out data/results/validation_summary.json

validate-claims-policy:  ## Run the rule engine with the M6 policy stage, before/after
	$(PY) scripts/validate_claims.py --policy --out data/results/validation_summary.json

bench-icd:  ## Compare the ICD-10 classifiers on one split (M5)
	$(PY) scripts/bench_icd.py --out data/results/icd_benchmark.json

bench-rag:  ## Benchmark the policy retrieval layer (M6)
	$(PY) scripts/bench_rag.py --embed --out data/results/rag_benchmark.json

pipeline:  ## Run the end-to-end pipeline (M7+)
	$(PY) scripts/run_pipeline.py --extractor regex --out data/results/pipeline_regex.json

eval:  ## Compare whole pipelines on the same claims -> docs/BENCHMARK.md (M8)
	$(PY) -m meddoc.eval.benchmark

eval-offline:  ## M8 table without the LLM rows
	$(PY) -m meddoc.eval.benchmark --offline

ui:  ## Streamlit demo (M9)
	$(PY) -m streamlit run src/meddoc/ui/app.py

api:  ## REST API on http://127.0.0.1:8000/docs (M9)
	$(PY) -m uvicorn meddoc.api.main:app --reload --app-dir src

all: data pipeline eval  ## Full reproducible run

cache-stats:  ## Show LLM cache size and usage
	@du -sh .cache/llm 2>/dev/null || echo "no cache yet"

cache-demo:  ## Demonstrate the LLM cache (works offline via a stub transport)
	$(PY) scripts/m0_cache_demo.py

trace-llm:  ## Step-by-step tour of the LLM client (offline-safe)
	$(PY) scripts/trace_llm_client.py

trace-datagen:  ## Step-by-step tour of the data generator
	$(PY) scripts/trace_datagen.py

clean:  ## Remove caches and build artifacts
	rm -rf .pytest_cache .ruff_cache .mypy_cache **/__pycache__ ./*.egg-info
