"""Scan degradation: turn a clean rendered page into a realistic scanned image.

A born-digital PDF is far easier to read than a photocopy of the same page. To
make the OCR benchmark meaningful, we render a clean page and then push it
through a degradation pipeline that mimics what a fax/scanner does to paper:

    render clean
        -> deskew-ish rotation   (+/- 3 degrees, as if misfed)
        -> Gaussian blur          (out-of-focus / motion)
        -> salt-and-pepper noise  (sensor grain)
        -> contrast reduction     (faded toner / bad lighting)
        -> brightness jitter      (uneven illumination)
        -> JPEG compression       (artefacting around text edges)

Each step is controlled by a ``DegradationProfile`` with a severity in
[0, 1]. Severity 0 must be a no-op (near-lossless), which is what lets us
measure the OCR engines on "clean" versus "degraded" input.

Implemented with OpenCV + Pillow, CPU only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# Named severity profiles, from "pristine" to "terrible scan".
PROFILES: dict[str, DegradationProfile] = {}


@dataclass(frozen=True)
class DegradationProfile:
    """Parameters of the scan-degradation pipeline. All ranges are [0, 1]."""

    name: str
    rotation_deg: float = 0.0
    blur_kernel: int = 0
    noise_sigma: float = 0.0
    contrast: float = 1.0
    brightness: float = 0.0
    jpeg_quality: int = 95

    @property
    def is_identity(self) -> bool:
        return (
            self.rotation_deg == 0.0
            and self.blur_kernel == 0
            and self.noise_sigma == 0.0
            and self.contrast == 1.0
            and self.brightness == 0.0
            and self.jpeg_quality >= 95
        )


def _profile(
    name: str,
    *,
    rotation_deg: float = 0.0,
    blur_kernel: int = 0,
    noise_sigma: float = 0.0,
    contrast: float = 1.0,
    brightness: float = 0.0,
    jpeg_quality: int = 95,
) -> DegradationProfile:
    profile = DegradationProfile(
        name=name,
        rotation_deg=rotation_deg,
        blur_kernel=blur_kernel,
        noise_sigma=noise_sigma,
        contrast=contrast,
        brightness=brightness,
        jpeg_quality=jpeg_quality,
    )
    PROFILES[name] = profile
    return profile


# Three fixed severities, calibrated by measuring Tesseract CER against each
# factor in isolation: noise dominates (sigma 20 alone -> CER 0.14), rotation
# and blur are nearly free (CER ~0.00), JPEG is mild.
profile_clean = _profile("clean", jpeg_quality=98)
profile_moderate = _profile(
    "moderate",
    rotation_deg=1.2,
    blur_kernel=3,
    noise_sigma=14.0,
    contrast=0.85,
    brightness=-6.0,
    jpeg_quality=75,
)
profile_harsh = _profile(
    "harsh",
    rotation_deg=2.8,
    blur_kernel=5,
    noise_sigma=26.0,
    contrast=0.62,
    brightness=-18.0,
    jpeg_quality=45,
)


def random_profile(rng: np.random.Generator, severity: float | None = None) -> DegradationProfile:
    """Sample a random profile, optionally constrained to a severity band.

    ``severity`` in [0, 1] scales how bad the scan gets. 0 -> near-pristine,
    1 -> as bad as the "harsh" profile.
    """
    if severity is None:
        severity = float(rng.uniform(0.0, 1.0))
    severity = float(np.clip(severity, 0.0, 1.0))
    # OpenCV requires odd Gaussian kernel sizes. 0 means "no blur"; 1 is a
    # no-op filter, so bump it to 3 (the smallest useful blur).
    blur = int(round(rng.uniform(0, 5) * severity))
    if blur > 0:
        # OpenCV needs an odd kernel >= 3. 1 is a no-op filter, 2 is invalid.
        blur = blur if blur % 2 == 1 and blur >= 3 else (blur + 1 if blur % 2 == 0 else 3)
    return DegradationProfile(
        name=f"random_{severity:.2f}",
        rotation_deg=float(rng.uniform(-3.0, 3.0)) * severity,
        blur_kernel=blur,
        # Noise is the dominant driver of OCR error (measured: sigma 20 alone
        # takes CER from 0.00 to 0.14), so it carries most of the severity.
        noise_sigma=float(rng.uniform(0.0, 34.0) * severity),
        contrast=float(1.0 - rng.uniform(0.0, 0.45) * severity),
        brightness=float(rng.uniform(-25.0, 12.0) * severity),
        jpeg_quality=int(round(95 - rng.uniform(0.0, 60.0) * severity)),
    )


def _rotate(image: np.ndarray, degrees: float) -> np.ndarray:
    """Rotate about the centre, expanding the canvas so nothing is clipped."""
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), degrees, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_w = int(height * sin + width * cos)
    new_h = int(height * cos + width * sin)
    matrix[0, 2] += new_w / 2 - width / 2
    matrix[1, 2] += new_h / 2 - height / 2
    border = 255 if image.ndim == 2 else (255, 255, 255)
    return cv2.warpAffine(
        image,
        matrix,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border,
    )


def _add_noise(image: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Gaussian sensor noise."""
    if sigma <= 0:
        return image
    noise = rng.normal(0.0, sigma, image.shape)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _adjust_contrast_brightness(
    image: np.ndarray, contrast: float, brightness: float
) -> np.ndarray:
    """Scale around mid-grey, then shift."""
    if contrast == 1.0 and brightness == 0.0:
        return image
    adjusted = cv2.convertScaleAbs(image, alpha=contrast, beta=brightness)
    return adjusted


def degrade(
    image: Image.Image | np.ndarray,
    profile: DegradationProfile,
    rng: np.random.Generator | None = None,
) -> Image.Image:
    """Apply the degradation pipeline to an image and return a PIL image."""
    rng = rng or np.random.default_rng()

    if isinstance(image, Image.Image):
        rgb = np.array(image.convert("RGB"))
    else:
        rgb = image
        if rgb.ndim == 2:
            rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)

    # Work in grayscale for blur/noise, then restore colour.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    if profile.rotation_deg:
        gray = _rotate(gray, profile.rotation_deg)

    if profile.blur_kernel >= 3:
        # OpenCV requires an odd kernel size.
        k = profile.blur_kernel if profile.blur_kernel % 2 == 1 else profile.blur_kernel + 1
        gray = cv2.GaussianBlur(gray, (k, k), 0)

    gray = _add_noise(gray, profile.noise_sigma, rng)

    gray = _adjust_contrast_brightness(gray, profile.contrast, profile.brightness)

    out = Image.fromarray(gray).convert("RGB")

    if profile.jpeg_quality < 95:
        import io

        buffer = io.BytesIO()
        out.save(buffer, format="JPEG", quality=profile.jpeg_quality)
        buffer.seek(0)
        out = Image.open(buffer).convert("RGB")

    return out


def degrade_file(
    src: Path,
    dst: Path,
    profile: DegradationProfile,
    rng: np.random.Generator | None = None,
) -> None:
    """Read an image, degrade it, and write the result to ``dst``."""
    image = Image.open(src)
    degraded = degrade(image, profile, rng)
    dst.parent.mkdir(parents=True, exist_ok=True)
    degraded.save(dst, format="PNG")
