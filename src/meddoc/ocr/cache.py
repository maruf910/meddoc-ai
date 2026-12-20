"""A disk cache in front of any OCR engine.

Why this exists
---------------
OCR is the slow stage: Tesseract takes ~0.7 s a page and EasyOCR ~14 s
on a CPU. The evaluation harness runs the *same* scans through several
extractors (regex, LLM-text, LLM-vision), and the extractor is the only
thing that changes. Re-running OCR for every variant would measure
nothing new and cost minutes per run.

So the cache key is ``(engine name, sha256 of the pixels)``. Same engine
and same image means the same OCR output, every time: OCR here is
deterministic. A cached result keeps the latency it was *measured*
with, so latency numbers in the benchmark stay honest after a cache
hit (we report the cost of OCR, not the cost of reading a pickle).

This is the same idea as the LLM client's cache (``common/llm_client.py``):
cache anything expensive and deterministic, key it by everything that
can change the answer.
"""

from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

from PIL import Image

from meddoc.common.config import get_settings
from meddoc.ocr.base import OcrEngine, OcrResult, OcrWord


class CachedOcrEngine(OcrEngine):
    """Wraps an engine; serves repeated pages from ``.cache/ocr``."""

    def __init__(self, inner: OcrEngine, cache_dir: Path | None = None) -> None:
        super().__init__(lang=inner.lang)
        self.inner = inner
        self.name = inner.name
        root = cache_dir or (get_settings().repo_root / ".cache" / "ocr")
        self.cache_dir = root / inner.name
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _key(image: Image.Image) -> str:
        digest = hashlib.sha256()
        digest.update(f"{image.mode}{image.size}".encode())
        digest.update(image.tobytes())
        return digest.hexdigest()

    def recognize(self, image: Image.Image) -> OcrResult:
        path = self.cache_dir / f"{self._key(image)}.pkl"
        if path.exists():
            try:
                with path.open("rb") as handle:
                    result: OcrResult = pickle.load(handle)
                self.hits += 1
                return result
            except (OSError, pickle.UnpicklingError, EOFError, AttributeError):
                pass  # a corrupt entry is a miss, never a crash
        self.misses += 1
        result = self.inner.recognize(image)
        with path.open("wb") as handle:
            pickle.dump(result, handle)
        return result

    def _recognize(self, image: Image.Image) -> tuple[str, list[OcrWord]]:
        # Never called: recognize() is overridden. Required by the ABC.
        return self.inner._recognize(image)


__all__ = ["CachedOcrEngine"]
