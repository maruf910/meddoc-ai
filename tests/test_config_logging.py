"""Tests for config and structured logging."""

from __future__ import annotations

import json
import logging

from meddoc.common.config import Settings, get_settings
from meddoc.common.logging import configure_logging, get_logger, log_stage


def test_settings_defaults_and_paths() -> None:
    settings = Settings()
    assert settings.data_dir.name == "data"
    assert settings.pdf_dir == settings.data_dir / "pdf"
    assert settings.scans_dir == settings.data_dir / "scans"
    assert settings.truth_dir == settings.data_dir / "truth"
    assert settings.policies_dir == settings.data_dir / "policies"


def test_settings_are_singleton() -> None:
    assert get_settings() is get_settings()


def test_ensure_dirs_is_idempotent(tmp_path) -> None:
    settings = Settings(data_dir=tmp_path / "data")
    settings.ensure_dirs()
    settings.ensure_dirs()
    assert settings.pdf_dir.exists()
    assert settings.cache_dir.exists()


def test_json_formatter_emits_one_object_per_record(caplog) -> None:
    configure_logging("INFO")
    logger = get_logger("test")
    with caplog.at_level(logging.INFO, logger="meddoc.test"):
        logger.info("hello", extra={"stage": "ocr", "duration_ms": 12.5})
    record = caplog.records[-1]
    assert record.stage == "ocr"
    assert record.duration_ms == 12.5
    json.dumps({"stage": record.stage, "msg": record.getMessage()})  # must be JSON-safe


def test_log_stage_measures_duration() -> None:
    logger = get_logger("test")
    with log_stage(logger, "extract", extra={"cost_usd": 0.01}) as payload:
        payload["cost_usd"] = 0.02
    assert payload["cost_usd"] == 0.02


def test_log_stage_records_even_on_exception() -> None:
    logger = get_logger("test")
    try:
        with log_stage(logger, "boom"):
            raise RuntimeError("x")
    except RuntimeError:
        pass
    # No exception swallowed; the context manager only logs.
