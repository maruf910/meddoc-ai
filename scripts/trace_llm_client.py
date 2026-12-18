"""A guided tour of LLMClient, step by step, with real output.

Run it:
    python scripts/trace_llm_client.py

Every stage prints what it did and what it cost. This is the file to read
if you want to understand how the LLM wrapper actually behaves.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from meddoc.common.llm_client import (  # noqa: E402
    ImagePart,
    LLMClient,
    _cache_key,
)


def banner(text: str) -> None:
    print(f"\n{'=' * 70}\n  {text}\n{'=' * 70}")


class _StubBlock:
    def __init__(self, text: str) -> None:
        self.type = "text"
        self.text = text


class _StubMessage:
    def __init__(self, text: str) -> None:
        self.content = [_StubBlock(text)]
        self.usage = type("U", (), {"input_tokens": 412, "output_tokens": 58})()
        self.stop_reason = "end_turn"


class _StubSDK:
    """Offline transport. Same code path, no network, no API key needed."""

    def __init__(self) -> None:
        self.calls = 0
        self.messages = self

    def create(self, **kwargs: object) -> _StubMessage:
        self.calls += 1
        time.sleep(0.2)  # pretend network latency
        return _StubMessage(
            '{"claim_id": "C-0001", "patient": "Ahmed Khan", "mrn": "MRN482913", '
            '"date": "2026-03-14", "results": [{"test": "HbA1c", "value": 7.8}]}'
        )


def main() -> int:
    # ---------------------------------------------------------------- step 1
    banner("STEP 1  Build a client")
    print("""
LLMClient holds the config and the running totals. The Anthropic SDK
client is built lazily, so constructing this costs nothing and raises
nothing if you have no API key yet.
""")
    client = LLMClient(cache_dir=REPO_ROOT / ".cache" / "trace")
    print(f"  model           : {client.model}")
    print(f"  cache dir       : {client.cache_dir}")
    print(f"  api key present : {bool(client.api_key)}")

    # ---------------------------------------------------------------- step 2
    banner("STEP 2  Compute the cache key")
    print("""
The key is a SHA256 over everything that can change the answer:
model, system prompt, messages, max_tokens, temperature.

Change ANY of them and you get a different key -> cache miss -> a fresh
API call. Leave them all alone and you get a hit -> free.
""")
    key_a = _cache_key(
        "claude-sonnet-5-5",
        "You extract fields.",
        [{"role": "user", "content": [{"type": "text", "text": "extract"}]}],
        2048,
        0.0,
    )
    key_b = _cache_key(
        "claude-sonnet-5-5",
        "You extract fields.",
        [{"role": "user", "content": [{"type": "text", "text": "extract"}]}],
        2048,
        0.0,
    )
    key_c = _cache_key(
        "claude-haiku-5-5",  # <- only the model changed
        "You extract fields.",
        [{"role": "user", "content": [{"type": "text", "text": "extract"}]}],
        2048,
        0.0,
    )
    print(f"  same inputs  -> {key_a[:16]}...")
    print(f"  same inputs  -> {key_b[:16]}...   equal? {key_a == key_b}")
    print(f"  other model  -> {key_c[:16]}...   equal? {key_a == key_c}")

    # ---------------------------------------------------------------- step 3
    banner("STEP 3  First call (cache MISS -> real API call)")
    print("""
complete() checks the cache, misses, calls the API through the retry
wrapper, records the token usage and cost, then writes the result to disk.
""")
    client._client = _StubSDK()
    prompt = "Extract the claim fields as JSON. Use null if a field is missing."
    t0 = time.perf_counter()
    r1 = client.complete(prompt, max_tokens=512)
    wall1 = (time.perf_counter() - t0) * 1000

    print(f"  response.text  : {r1.text[:70]}...")
    print(f"  from_cache     : {r1.from_cache}")
    print(f"  input tokens   : {r1.usage.input_tokens}")
    print(f"  output tokens  : {r1.usage.output_tokens}")
    print(f"  cost (USD)     : ${r1.usage.cost_usd:.8f}")
    print(f"  wall time      : {wall1:.1f} ms")
    print(f"  network calls  : {client._client.calls}")

    # ---------------------------------------------------------------- step 4
    banner("STEP 4  Second call, same input (cache HIT)")
    print("""
Identical request -> identical key -> served from disk.
No network call, no tokens, no cost. This is what makes the M8 benchmark
reproducible: running 6 pipeline variants over the same documents costs
the same as running one.
""")
    t0 = time.perf_counter()
    r2 = client.complete(prompt, max_tokens=512)
    wall2 = (time.perf_counter() - t0) * 1000

    print(f"  from_cache     : {r2.from_cache}")
    print(f"  wall time      : {wall2:.1f} ms   (was {wall1:.1f} ms)")
    print(f"  network calls  : {client._client.calls}   <- unchanged")
    print(f"  speedup        : {wall1 / max(wall2, 0.001):.0f}x")

    # ---------------------------------------------------------------- step 5
    banner("STEP 5  Cumulative accounting")
    print("""
The client tracks every call so the benchmark can report cost per
1,000 documents without a separate meter.
""")
    for key, value in client.stats().items():
        print(f"  {key:16}: {value}")

    # ---------------------------------------------------------------- step 6
    banner("STEP 6  Structured output with Pydantic validation")
    print("""
complete_json() asks for JSON, parses it, validates it against a schema,
and if validation fails it re-asks ONCE with the validation error
attached so the model can fix itself. After that it returns (None, error)
so the caller can route the document to a human reviewer.
""")
    from pydantic import BaseModel, Field  # noqa: PLC0415

    class Extraction(BaseModel):
        claim_id: str = Field(min_length=3)
        mrn: str = Field(min_length=3)
        results: list[dict] = Field(default_factory=list)

    obj, error = client.complete_json(
        "Extract the claim fields.", schema=Extraction, max_tokens=512
    )
    print(f"  parsed   : {obj}")
    print(f"  error    : {error}")

    # ---------------------------------------------------------------- step 7
    banner("STEP 7  Vision input (for the vision-LLM extractor)")
    print("""
The same client handles images. The image bytes are base64-encoded into
an Anthropic content block, so text and vision go through one code path
and one cost meter.
""")
    image = ImagePart(data=b"\\x89PNG\\r\\n\\x1a\\n" + b"\\x00" * 64, media_type="image/png")
    print(f"  image part   : {image.as_dict()['type']}, media_type={image.media_type}")
    print("  (base64 payload truncated for display)")

    print("\n" + "=" * 70)
    print("  That's the whole LLM wrapper. Every later stage calls these methods.")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
