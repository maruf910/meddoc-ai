"""A single wrapper around the Anthropic API.

Every LLM call in MedDoc AI goes through :class:`LLMClient`. It gives us five
things the raw SDK does not give us for free:

1. **Disk cache** — keyed by a hash of (model, system, messages, max_tokens,
   temperature, image bytes). Re-running a benchmark costs $0.
2. **Retries with exponential backoff** (via ``tenacity``) on transient errors.
3. **Cost accounting** — token usage -> USD, per call and cumulative.
4. **Timeouts** — every call is bounded so a hung request cannot wedge a worker.
5. **Structured output** — ask for JSON, parse it, validate with Pydantic, and
   retry once with the validation error attached. Failure -> ``None`` so the
   caller can route the document to human review instead of crashing.

Cost table (USD per million tokens) is kept local so benchmarks are
reproducible without a network round-trip to a pricing endpoint.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from meddoc.common.config import get_settings
from meddoc.common.logging import get_logger

logger = get_logger("llm")

# --- pricing (USD per 1M tokens) -------------------------------------------
# Source: https://platform.claude.com/docs/en/about-claude/pricing (checked 2026-12-20).
# Order matters: prefix matching returns the FIRST hit, so the more specific
# id ("claude-sonnet-5-5") must come before the shorter one ("claude-sonnet-5").
# Haiku 5.5 prices are for prompts up to 100k tokens (every prompt here is).
MODEL_PRICING: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-opus-5": (5.0, 25.0),
    "claude-sonnet-5": (2.0, 10.0),
    "claude-opus-4": (5.0, 25.0),
    "claude-sonnet-4": (3.0, 15.0),
    "claude-haiku-4": (1.0, 5.0),
}
DEFAULT_PRICING = (2.0, 10.0)


def price_for(model: str) -> tuple[float, float]:
    """Return (input_usd_per_1m, output_usd_per_1m) for a model id."""
    for prefix, prices in MODEL_PRICING.items():
        if model.startswith(prefix):
            return prices
    return DEFAULT_PRICING


class LLMError(RuntimeError):
    """Raised when a call fails after all retries."""


class LLMUnavailableError(LLMError):
    """Raised when no API key is configured (offline / test mode)."""


@dataclass
class Usage:
    """Token usage for one or more calls."""

    input_tokens: int = 0
    output_tokens: int = 0
    requests: int = 0
    cache_hits: int = 0
    cost_usd: float = 0.0
    # What the cache hits *would* have cost. Benchmarks report
    # cost_usd + saved_usd as the true per-document price, so a re-run
    # served from cache does not look free.
    saved_usd: float = 0.0

    @property
    def list_cost_usd(self) -> float:
        """Cost as if nothing had been cached: the production price."""
        return self.cost_usd + self.saved_usd

    def as_dict(self) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "requests": self.requests,
            "cache_hits": self.cache_hits,
            "cost_usd": round(self.cost_usd, 8),
            "saved_usd": round(self.saved_usd, 8),
        }


@dataclass
class LLMResponse:
    """Result of a single call."""

    text: str
    model: str
    usage: Usage
    latency_ms: float
    from_cache: bool = False
    stop_reason: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "model": self.model,
            "usage": self.usage.as_dict(),
            "latency_ms": self.latency_ms,
            "from_cache": self.from_cache,
            "stop_reason": self.stop_reason,
        }


@dataclass
class ImagePart:
    """A base64-encoded image to send to a vision model."""

    data: bytes
    media_type: str = "image/png"

    def as_dict(self) -> dict[str, Any]:
        import base64

        return {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": self.media_type,
                "data": base64.b64encode(self.data).decode("ascii"),
            },
        }


def _canonical(obj: Any) -> str:
    """Stable JSON serialization used for cache keys."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def _cache_key(
    model: str,
    system: str | None,
    messages: list[dict[str, Any]],
    max_tokens: int,
    temperature: float,
) -> str:
    digest = hashlib.sha256()
    for part in (
        model,
        system or "",
        _canonical(messages),
        str(max_tokens),
        f"{temperature:.4f}",
    ):
        digest.update(part.encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()


@dataclass
class LLMClient:
    """Cached, retrying, cost-tracked Anthropic client."""

    model: str | None = None
    cache_dir: Path | None = None
    enable_cache: bool = True
    enable_retries: bool = True
    timeout_s: float = 120.0
    max_retries: int = 3
    api_key: str | None = None
    total_usage: Usage = field(default_factory=Usage)

    def __post_init__(self) -> None:
        settings = get_settings()
        self.model = self.model or settings.default_model
        self.cache_dir = Path(self.cache_dir or settings.cache_dir)
        self.timeout_s = self.timeout_s or settings.llm_timeout_s
        self.max_retries = self.max_retries or settings.llm_max_retries
        if self.api_key is None:
            self.api_key = settings.anthropic_api_key or os.environ.get("ANTHROPIC_API_KEY")
        self._client: Any = None

    # --- plumbing ----------------------------------------------------------

    @property
    def client(self) -> Any:
        """Lazily construct the Anthropic SDK client."""
        if self._client is None:
            if not self.api_key:
                raise LLMUnavailableError(
                    "ANTHROPIC_API_KEY is not set. Put it in .env (see .env.example)."
                )
            from anthropic import Anthropic

            self._client = Anthropic(api_key=self.api_key, timeout=self.timeout_s)
        return self._client

    def _cache_path(self, key: str) -> Path:
        # Shard by first 2 hex chars so no directory holds 100k files.
        shard = self.cache_dir / key[:2]  # type: ignore[operator]
        shard.mkdir(parents=True, exist_ok=True)
        return shard / f"{key}.json"

    def _read_cache(self, key: str) -> LLMResponse | None:
        if not self.enable_cache:
            return None
        path = self._cache_path(key)
        if not path.exists():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            # A corrupt cache entry should never break a run: treat as a miss.
            logger.warning("llm cache entry unreadable, treating as miss", extra={"key": key})
            return None
        usage = Usage(**raw["usage"])
        self.total_usage.cache_hits += 1
        self.total_usage.saved_usd += usage.cost_usd
        self.total_usage.requests += 1
        return LLMResponse(
            text=raw["text"],
            model=raw["model"],
            usage=usage,
            latency_ms=raw.get("latency_ms", 0.0),
            from_cache=True,
            stop_reason=raw.get("stop_reason"),
        )

    def _write_cache(self, key: str, response: LLMResponse) -> None:
        if not self.enable_cache:
            return
        path = self._cache_path(key)
        payload = response.as_dict()
        # Cache the *text* only; usage is recomputed on a hit but must not be
        # double-counted into cost, so store the real usage for reporting.
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, path)

    @staticmethod
    def _cost(model: str, input_tokens: int, output_tokens: int) -> float:
        in_price, out_price = price_for(model)
        return (input_tokens * in_price + output_tokens * out_price) / 1_000_000

    # --- public API --------------------------------------------------------

    def complete(
        self,
        prompt: str | None = None,
        *,
        messages: Iterable[dict[str, Any]] | None = None,
        system: str | None = None,
        images: Iterable[ImagePart] | None = None,
        model: str | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.0,
    ) -> LLMResponse:
        """Single-turn completion (optionally with images).

        Returns an :class:`LLMResponse`. Raises :class:`LLMError` when the
        call cannot be completed after retries.
        """
        model = model or self.model or "claude-sonnet-5-5"
        image_list = list(images or [])
        if messages is None:
            if prompt is None:
                raise ValueError("provide either `prompt` or `messages`")
            content: list[dict[str, Any]] = []
            for part in image_list:
                content.append(part.as_dict())
            content.append({"type": "text", "text": prompt})
            messages = [{"role": "user", "content": content}]
        else:
            messages = list(messages)

        key = _cache_key(model, system, messages, max_tokens, temperature)
        cached = self._read_cache(key)
        if cached is not None:
            logger.info(
                "llm cache hit",
                extra={"stage": "llm", "model": model, "cache_hit": True},
            )
            return cached

        response = self._call_with_retries(
            model=model,
            system=system,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        self._write_cache(key, response)
        return response

    def _call_with_retries(
        self,
        *,
        model: str,
        system: str | None,
        messages: list[dict[str, Any]],
        max_tokens: int,
        temperature: float,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if system:
            kwargs["system"] = system

        started = time.perf_counter()
        retryer = retry(
            stop=stop_after_attempt(self.max_retries),
            wait=wait_exponential(multiplier=1, min=1, max=20),
            retry=retry_if_exception(_is_retryable),
            reraise=True,
        )
        try:
            raw = retryer(self._api_call)(**kwargs)
        except LLMUnavailableError:
            raise
        except Exception as exc:  # noqa: BLE001 - re-raised as LLMError
            raise LLMError(f"LLM call to {model} failed: {exc}") from exc

        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        usage_data = getattr(raw, "usage", None)
        input_tokens = int(getattr(usage_data, "input_tokens", 0) or 0)
        output_tokens = int(getattr(usage_data, "output_tokens", 0) or 0)
        cost = self._cost(model, input_tokens, output_tokens)

        usage = Usage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            requests=1,
            cache_hits=0,
            cost_usd=cost,
        )
        self.total_usage.input_tokens += input_tokens
        self.total_usage.output_tokens += output_tokens
        self.total_usage.requests += 1
        self.total_usage.cost_usd += cost

        logger.info(
            "llm call",
            extra={
                "stage": "llm",
                "model": model,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cost_usd": round(cost, 8),
                "latency_ms": latency_ms,
                "cache_hit": False,
            },
        )

        text_parts = [block.text for block in raw.content if getattr(block, "type", None) == "text"]
        return LLMResponse(
            text="".join(text_parts),
            model=model,
            usage=usage,
            latency_ms=latency_ms,
            from_cache=False,
            stop_reason=getattr(raw, "stop_reason", None),
        )

    def _api_call(self, **kwargs: Any) -> Any:
        return self.client.messages.create(**kwargs)

    def complete_json(
        self,
        prompt: str | None = None,
        *,
        schema: Any = None,
        messages: Iterable[dict[str, Any]] | None = None,
        system: str | None = None,
        images: Iterable[ImagePart] | None = None,
        model: str | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.0,
        max_validation_retries: int = 1,
    ) -> tuple[Any | None, str | None]:
        """Complete and return a validated object.

        ``schema`` is a Pydantic model class. Returns ``(obj, None)`` on
        success or ``(None, error_message)`` on failure. The second validation
        attempt includes the validation error in the prompt so the model can
        self-correct. After that, the caller is expected to route the document
        to human review.
        """
        base_system = system or ""
        json_instruction = (
            "\n\nRespond with a single JSON object and nothing else. "
            "No prose, no markdown fences, no explanation."
        )
        last_error: str | None = None

        for attempt in range(max_validation_retries + 1):
            attempt_system = base_system + json_instruction
            attempt_prompt = prompt
            if attempt == 0:
                msgs = messages
            else:
                msgs = None
                attempt_prompt = self._append_validation_error(prompt, messages, last_error)

            try:
                response = self.complete(
                    attempt_prompt,
                    messages=msgs,
                    system=attempt_system,
                    images=images if attempt == 0 else None,
                    model=model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
            except LLMError as exc:
                return None, f"llm_error: {exc}"

            parsed, parse_error = _parse_json(response.text)
            if parse_error:
                last_error = parse_error
                continue
            if schema is None:
                return parsed, None

            try:
                return schema.model_validate(parsed), None
            except Exception as exc:  # noqa: BLE001 - pydantic ValidationError
                last_error = f"schema validation failed: {exc}"
                logger.warning(
                    "llm output failed schema validation",
                    extra={"stage": "llm", "attempt": attempt, "error": last_error[:500]},
                )

        return None, last_error or "unknown error"

    @staticmethod
    def _append_validation_error(
        prompt: str | None,
        messages: Iterable[dict[str, Any]] | None,
        error: str | None,
    ) -> str:
        base = prompt if prompt is not None else _canonical(list(messages or []))
        return (
            f"{base}\n\n"
            "Your previous response was rejected by a schema validator. "
            f"Validation error:\n{error}\n\n"
            "Return a corrected JSON object only."
        )

    def stats(self) -> dict[str, Any]:
        """Cumulative usage across every call made by this client."""
        return self.total_usage.as_dict()


def _is_retryable(exc: Exception) -> bool:
    """True for transient errors worth retrying."""
    name = type(exc).__name__
    if name in {
        "APIConnectionError",
        "APITimeoutError",
        "InternalServerError",
        "RateLimitError",
        "ServiceUnavailableError",
        "OverloadedError",
    }:
        return True
    # Anthropic SDK errors expose a status code; 408/409/429/5xx are transient.
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status in {408, 409, 429} or status >= 500
    return False


def _parse_json(text: str) -> tuple[Any | None, str | None]:
    """Parse JSON from a model response, tolerating markdown fences."""
    if not text or not text.strip():
        return None, "empty response"
    candidate = text.strip()
    if "```" in candidate:
        # Strip the first fenced block, whatever the language tag is.
        parts = candidate.split("```")
        if len(parts) >= 2:
            block = parts[1]
            if block.lstrip().startswith("json"):
                block = block.lstrip()[4:]
            candidate = block.strip()
    try:
        return json.loads(candidate), None
    except json.JSONDecodeError as exc:
        # Last resort: grab the outermost {...} span.
        start, end = candidate.find("{"), candidate.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(candidate[start : end + 1]), None
            except json.JSONDecodeError:
                pass
        return None, f"invalid JSON: {exc}"
