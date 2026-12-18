"""M0 acceptance demo: prove the LLM cache works.

Run with a real key to see a live call + a cache hit:

    export ANTHROPIC_API_KEY=...
    python scripts/m0_cache_demo.py

Without a key it falls back to a stub transport so you can still watch the
cache/retry/cost machinery work offline.
"""

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from meddoc.common.llm_client import LLMClient  # noqa: E402
from meddoc.common.logging import configure_logging  # noqa: E402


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
    """Offline stand-in that still exercises cache + cost accounting."""

    def __init__(self) -> None:
        self.calls = 0
        self.messages = self

    def create(self, **kwargs: object) -> _StubMessage:
        self.calls += 1
        time.sleep(0.15)  # pretend network latency
        return _StubMessage('{"claim_id": "C-0001", "patient": "Ahmed Khan", "mrn": "MRN482913"}')


def main() -> int:
    configure_logging("INFO")
    # Use a dedicated demo cache so the run always starts from a clean miss and
    # demonstrates the miss -> hit transition every time.
    demo_cache = REPO_ROOT / ".cache" / "demo"
    if demo_cache.exists():
        shutil.rmtree(demo_cache)
    client = LLMClient(cache_dir=demo_cache)

    if not client.api_key:
        print("! ANTHROPIC_API_KEY not set -> using offline stub transport\n")
        client._client = _StubSDK()

    prompt = "Extract the claim fields as JSON. Return null if a field is missing."

    print("--- call 1 ---")
    t0 = time.perf_counter()
    r1 = client.complete(prompt, max_tokens=512)
    print(f"text       : {r1.text}")
    print(f"from_cache : {r1.from_cache}")
    print(f"latency_ms : {r1.latency_ms}")
    print(f"cost_usd   : {r1.usage.cost_usd:.8f}")
    print(f"wall_ms    : {(time.perf_counter() - t0) * 1000:.1f}")

    print("\n--- call 2 (same input) ---")
    t0 = time.perf_counter()
    r2 = client.complete(prompt, max_tokens=512)
    print(f"from_cache : {r2.from_cache}")
    print(f"latency_ms : {r2.latency_ms}")
    print(f"wall_ms    : {(time.perf_counter() - t0) * 1000:.1f}")

    print("\n--- cumulative stats ---")
    for key, value in client.stats().items():
        print(f"{key:16}: {value}")

    calls = getattr(getattr(client, "_client", None), "calls", None)
    if calls is not None:
        print(f"\nnetwork calls made: {calls} (expected 1)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
