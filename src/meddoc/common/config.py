"""Central configuration.

Everything environment-driven is read here once, so the rest of the codebase
never touches ``os.environ`` directly. Values come from (in priority order):
explicit constructor args > environment variables > defaults.

The ``.env`` file is loaded at import time via python-dotenv if present.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Repo root = src/meddoc/common/config.py -> up 3 levels
REPO_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(REPO_ROOT / ".env")


def _env(key: str, default: str) -> str:
    value = os.environ.get(key)
    return value if value not in (None, "") else default


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings."""

    # --- paths -------------------------------------------------------------
    repo_root: Path = REPO_ROOT
    data_dir: Path = field(default_factory=lambda: REPO_ROOT / "data")
    cache_dir: Path = field(default_factory=lambda: REPO_ROOT / ".cache" / "llm")

    # --- LLM ---------------------------------------------------------------
    anthropic_api_key: str = field(default_factory=lambda: _env("ANTHROPIC_API_KEY", ""))
    default_model: str = field(
        default_factory=lambda: _env("MEDDOC_LLM_MODEL", "claude-sonnet-5-5")
    )
    fast_model: str = field(
        default_factory=lambda: _env("MEDDOC_LLM_FAST_MODEL", "claude-haiku-5-5")
    )
    llm_timeout_s: float = 120.0
    llm_max_retries: int = 3

    # --- logging -----------------------------------------------------------
    log_level: str = field(default_factory=lambda: _env("MEDDOC_LOG_LEVEL", "INFO"))

    @property
    def pdf_dir(self) -> Path:
        return self.data_dir / "pdf"

    @property
    def scans_dir(self) -> Path:
        return self.data_dir / "scans"

    @property
    def truth_dir(self) -> Path:
        return self.data_dir / "truth"

    @property
    def policies_dir(self) -> Path:
        return self.data_dir / "policies"

    def ensure_dirs(self) -> None:
        """Create every directory the pipeline writes to. Idempotent."""
        for path in (
            self.data_dir,
            self.pdf_dir,
            self.scans_dir,
            self.truth_dir,
            self.policies_dir,
            self.cache_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


_settings: Settings | None = None


def get_settings() -> Settings:
    """Return the process-wide settings singleton."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
