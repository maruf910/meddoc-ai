"""Structured logging with per-stage latency and cost fields.

Design notes
------------
* One JSON line per log record -> machine-parseable for the benchmark runs.
* ``log_stage`` is a context manager that emits the stage name, wall-clock
  duration in ms, and (optionally) the USD cost of the work done inside it.
* Never log PHI: callers must pass identifiers/hashes, not patient data.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from meddoc.common.config import get_settings

LOGGER_NAME = "meddoc"

_RESERVED = set(logging.LogRecord("", 0, "", 0, "", None, None).__dict__.keys()) | {
    "message",
    "asctime",
    "taskName",
}


class JsonFormatter(logging.Formatter):
    """Render a log record as a single JSON object."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _RESERVED:
                payload[key] = value
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str | None = None) -> None:
    """Install the JSON formatter on the root logger. Safe to call twice."""
    settings = get_settings()
    root = logging.getLogger()
    root.setLevel((level or settings.log_level).upper())
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    # Replace our own handler rather than stacking duplicates.
    for existing in list(root.handlers):
        if getattr(existing, "_meddoc", False):
            root.removeHandler(existing)
    handler._meddoc = True  # type: ignore[attr-defined]
    root.addHandler(handler)


def get_logger(name: str | None = None) -> logging.Logger:
    """Get a child of the ``meddoc`` logger."""
    return logging.getLogger(f"{LOGGER_NAME}.{name}" if name else LOGGER_NAME)


@contextmanager
def log_stage(
    logger: logging.Logger,
    stage: str,
    *,
    extra: dict[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    """Time a pipeline stage and log its duration.

    Yields a mutable dict; put ``{"cost_usd": 0.003}`` into it and the value is
    attached to the emitted record automatically.
    """
    payload: dict[str, Any] = dict(extra or {})
    started = time.perf_counter()
    try:
        yield payload
    finally:
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        fields = {"stage": stage, "duration_ms": elapsed_ms, **payload}
        logger.info("stage complete", extra=fields)
