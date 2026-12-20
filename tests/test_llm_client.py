"""Tests for the LLM client: caching, cost accounting, retries, JSON parsing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, Field

from meddoc.common.llm_client import (
    LLMClient,
    LLMError,
    LLMUnavailableError,
    Usage,
    _parse_json,
    price_for,
)


class _FakeMessage:
    def __init__(self, text: str) -> None:
        self.content = [type("Block", (), {"type": "text", "text": text})()]
        self.usage = type("U", (), {"input_tokens": 1000, "output_tokens": 500})()
        self.stop_reason = "end_turn"


class _FakeSDK:
    """Minimal stand-in for the Anthropic SDK client."""

    def __init__(self, text: str = '{"ok": true}', fail_times: int = 0) -> None:
        self.text = text
        self.fail_times = fail_times
        self.calls: list[dict[str, Any]] = []
        self.messages = self

    def create(self, **kwargs: Any) -> _FakeMessage:
        self.calls.append(kwargs)
        if len(self.calls) <= self.fail_times:
            raise _TransientError("boom")
        return _FakeMessage(self.text)


class _TransientError(Exception):
    """Named to mimic a retryable SDK error class."""

    status_code = 503


class _PermanentError(Exception):
    status_code = 400


def _client(cache_dir: Path, **kwargs: Any) -> LLMClient:
    client = LLMClient(
        cache_dir=cache_dir,
        model="claude-sonnet-5-5",
        api_key="test-key",
        **kwargs,
    )
    return client


@pytest.fixture
def cache_dir(tmp_path: Path) -> Path:
    """A fresh, isolated cache directory per test."""
    path = tmp_path / "llm_cache"
    path.mkdir(parents=True, exist_ok=True)
    return path


def test_price_for_known_and_unknown_models() -> None:
    assert price_for("claude-haiku-5-5") == (0.10, 0.50)
    assert price_for("claude-sonnet-5-5") == (2.0, 10.0)
    assert price_for("claude-opus-5-5") == (4.0, 20.0)
    # The longer id must win over its prefix ("claude-opus-5" is $5/$25).
    assert price_for("claude-opus-5") == (5.0, 25.0)
    # Unknown model falls back to the default tier rather than crashing.
    assert price_for("some-unknown-model") == (2.0, 10.0)


def test_cost_calculation() -> None:
    client = LLMClient(api_key="k")
    # 1000 input @ $2/1M = $0.002 ; 500 output @ $10/1M = $0.005
    cost = client._cost("claude-sonnet-5-5", 1000, 500)
    assert cost == pytest.approx(0.002 + 0.005)


def test_call_populates_usage_and_cost(cache_dir: Path) -> None:
    client = _client(cache_dir)
    client._client = _FakeSDK()
    response = client.complete("hello")
    assert response.text == '{"ok": true}'
    assert response.usage.input_tokens == 1000
    assert response.usage.output_tokens == 500
    assert response.usage.cost_usd == pytest.approx(0.007)
    assert client.total_usage.requests == 1


def test_second_call_is_served_from_disk_cache(cache_dir: Path) -> None:
    """The key acceptance criterion for M0: a repeated call is free."""
    client = _client(cache_dir)
    sdk = _FakeSDK()
    client._client = sdk

    first = client.complete("hello")
    assert first.from_cache is False
    assert len(sdk.calls) == 1

    second = client.complete("hello")
    assert second.from_cache is True
    assert second.text == first.text
    # No second network call was made.
    assert len(sdk.calls) == 1
    assert client.total_usage.cache_hits == 1


def test_cache_key_changes_with_prompt_and_model(cache_dir: Path) -> None:
    client = _client(cache_dir)
    sdk = _FakeSDK()
    client._client = sdk

    client.complete("prompt A")
    client.complete("prompt B")
    client.complete("prompt A", model="claude-haiku-5-5")
    assert len(sdk.calls) == 3


def test_cache_survives_a_new_client_instance(cache_dir: Path) -> None:
    """Cache is on disk, so a fresh process reuses it."""
    first_client = _client(cache_dir)
    first_client._client = _FakeSDK()
    first_client.complete("persist me")

    second_client = _client(cache_dir)
    second_client._client = _FakeSDK()
    response = second_client.complete("persist me")
    assert response.from_cache is True


def test_corrupt_cache_entry_is_treated_as_a_miss(cache_dir: Path) -> None:
    client = _client(cache_dir)
    sdk = _FakeSDK()
    client._client = sdk
    client.complete("hello")

    # Corrupt every cache file.
    for path in cache_dir.rglob("*.json"):
        path.write_text("{not valid json", encoding="utf-8")

    response = client.complete("hello")
    assert response.from_cache is False
    assert len(sdk.calls) == 2


def test_transient_errors_are_retried(cache_dir: Path) -> None:
    client = _client(cache_dir, max_retries=3)
    sdk = _FakeSDK(fail_times=2)
    client._client = sdk

    response = client.complete("retry me")
    assert response.text == '{"ok": true}'
    assert len(sdk.calls) == 3


def test_permanent_errors_are_not_retried(cache_dir: Path) -> None:
    client = _client(cache_dir, max_retries=3)
    sdk = _FakeSDK()

    def _always_fail(**kwargs: Any) -> Any:
        sdk.calls.append(kwargs)
        raise _PermanentError("bad request")

    sdk.create = _always_fail
    client._client = sdk

    with pytest.raises(LLMError):
        client.complete("fail fast")
    assert len(sdk.calls) == 1


def test_missing_api_key_raises_clear_error(cache_dir: Path) -> None:
    client = LLMClient(api_key="", cache_dir=cache_dir)
    with pytest.raises(LLMUnavailableError):
        _ = client.client


class _Extraction(BaseModel):
    mrn: str = Field(min_length=3)
    values: list[float] = Field(default_factory=list)


def test_complete_json_returns_validated_object(cache_dir: Path) -> None:
    client = _client(cache_dir)
    client._client = _FakeSDK('{"mrn": "MRN123", "values": [1.5, 2.5]}')
    obj, error = client.complete_json("extract this", schema=_Extraction)
    assert error is None
    assert obj is not None
    assert obj.mrn == "MRN123"


def test_complete_json_retries_once_with_the_validation_error(cache_dir: Path) -> None:
    client = _client(cache_dir)
    sdk = _FakeSDK('{"mrn": "X"}')  # too short -> fails min_length
    client._client = sdk

    obj, error = client.complete_json("extract this", schema=_Extraction)
    assert obj is None
    assert error is not None and "validation" in error.lower()
    assert len(sdk.calls) == 2
    # The retry prompt must mention the validation error so the model can fix it.
    retry_prompt = sdk.calls[1]["messages"][0]["content"][-1]["text"]
    assert "rejected by a schema validator" in retry_prompt


def test_complete_json_returns_error_instead_of_raising(cache_dir: Path) -> None:
    client = _client(cache_dir)
    client._client = _FakeSDK("not json at all")
    obj, error = client.complete_json("extract this", schema=_Extraction)
    assert obj is None
    assert error is not None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"a": 1}', {"a": 1}),
        ('```json\n{"a": 2}\n```', {"a": 2}),
        ('```\n{"a": 3}\n```', {"a": 3}),
        ('Here you go: {"a": 4} done', {"a": 4}),
        ("[1, 2, 3]", [1, 2, 3]),
    ],
)
def test_parse_json_tolerates_fences_and_prose(raw: str, expected: Any) -> None:
    parsed, error = _parse_json(raw)
    assert error is None
    assert parsed == expected


def test_parse_json_reports_empty_and_invalid() -> None:
    parsed, error = _parse_json("")
    assert parsed is None and error == "empty response"
    parsed, error = _parse_json("definitely not json")
    assert parsed is None and "invalid JSON" in error


def test_usage_dataclass_roundtrip() -> None:
    usage = Usage(input_tokens=10, output_tokens=20, requests=1, cache_hits=0, cost_usd=0.5)
    assert usage.as_dict()["cost_usd"] == 0.5
    assert json.dumps(usage.as_dict())
