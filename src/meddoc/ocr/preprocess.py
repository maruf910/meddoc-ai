"""Image preprocessing for OCR.

Degraded scans have three problems that hurt OCR engines, and each has a
standard OpenCV fix:

1. **Uneven illumination / low contrast** -> adaptive thresholding.
   A global threshold breaks on a page with a shadow on one side; an
   *adaptive* threshold computes a local threshold per neighbourhood, so it
   handles a gradient across the page.

2. **Skew** -> deskew by estimating the dominant text angle.
   Small rotations (the kind a scanner produces) are mostly handled by OCR
   engines themselves, but larger ones are not.

3. **Speckle noise** -> median filtering, which removes salt-and-pepper
   noise while keeping character edges sharper than a mean blur.

Every step here is optional and individually toggleable, because the right
preprocessing differs per engine: Tesseract has its own binarisation and
prefers a clean grayscale page, while EasyOCR (a neural network) is usually
*worse* on hard-binarised images because it was trained on natural
photographs.

The M2 benchmark measures preprocessing as a variant, precisely because
"preprocessing always helps" is not true.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class PreprocessConfig:
    """Which preprocessing steps to apply, and how."""

    grayscale: bool = True
    deskew: bool = True
    denoise: bool = True
    # 0 = off, 255 = maximum. None means "no thresholding".
    adaptive_threshold: int | None = None
    # Upscale small images; OCR engines do better with larger glyphs.
    min_height: int = 0

    @property
    def is_identity(self) -> bool:
        return (
            not self.grayscale
            and not self.deskew
            and not self.denoise
            and self.adaptive_threshold is None
            and self.min_height == 0
        )


# Named configurations used by the benchmark.
CONFIG_RAW = PreprocessConfig(grayscale=False, deskew=False, denoise=False)
CONFIG_GRAY = PreprocessConfig(grayscale=True, deskew=False, denoise=False)
CONFIG_FULL = PreprocessConfig(grayscale=True, deskew=True, denoise=True)
CONFIG_BINARIZE = PreprocessConfig(
    grayscale=True, deskew=True, denoise=True, adaptive_threshold=255
)


def to_grayscale(image: Image.Image | np.ndarray) -> np.ndarray:
    """Convert to a single-channel uint8 array."""
    if isinstance(image, Image.Image):
        array = np.array(image.convert("L"))
    else:
        array = image
        if array.ndim == 3:
            array = cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)
    return array


def estimate_skew(gray: np.ndarray, max_angle: float = 15.0) -> float:
    """Estimate the dominant text angle in degrees.

    Uses the projection-profile method: rotate the image over a range of
    angles and pick the one that makes the horizontal projection most
    "peaky" (text lines align into sharp horizontal bands).
    """
    # Downscale for speed; the angle estimate does not need full resolution.
    scale = 800.0 / max(gray.shape)
    if scale < 1.0:
        small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        small = gray

    # Threshold so the projection reflects ink, not paper.
    _, binary = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)

    best_angle = 0.0
    best_score = -1.0
    for angle in np.arange(-max_angle, max_angle + 0.5, 0.5):
        matrix = cv2.getRotationMatrix2D(
            (small.shape[1] / 2, small.shape[0] / 2), angle, 1.0
        )
        rotated = cv2.warpAffine(
            binary, matrix, (small.shape[1], small.shape[0]), flags=cv2.INTER_NEAREST
        )
        # Sum of squared row sums: sharp text lines -> large squared peaks.
        profile = rotated.sum(axis=1, dtype=np.float64)
        score = float(np.square(profile).sum())
        # Tie-break toward 0 degrees. A blank page produces an identical
        # score at every angle, and without this the loop would keep the
        # first angle it tried (-max_angle) instead of "no skew".
        if score > best_score or (
            score == best_score and abs(angle) < abs(best_angle)
        ):
            best_score = score
            best_angle = float(angle)

    return best_angle


def deskew(image: Image.Image | np.ndarray, max_angle: float = 15.0) -> np.ndarray:
    """Rotate the image so text lines are horizontal."""
    gray = to_grayscale(image)
    angle = estimate_skew(gray, max_angle=max_angle)
    if abs(angle) < 0.1:
        return gray

    height, width = gray.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    return cv2.warpAffine(
        gray,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def denoise(image: Image.Image | np.ndarray) -> np.ndarray:
    """Median filter: removes speckle, keeps character edges."""
    gray = to_grayscale(image)
    return cv2.medianBlur(gray, 3)


def adaptive_binarize(gray: np.ndarray, block_size: int = 31, c: int = 12) -> np.ndarray:
    """Local thresholding, so uneven lighting does not break the page."""
    # The window must be odd and larger than a character.
    if block_size % 2 == 0:
        block_size += 1
    return cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        c,
    )


def upscale_to_min_height(gray: np.ndarray, min_height: int) -> np.ndarray:
    """Scale up so the page height is at least ``min_height`` pixels."""
    if min_height <= 0 or gray.shape[0] >= min_height:
        return gray
    scale = min_height / gray.shape[0]
    return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


def preprocess(
    image: Image.Image | np.ndarray,
    config: PreprocessConfig = CONFIG_FULL,
) -> Image.Image:
    """Run the configured preprocessing steps and return a PIL image."""
    array = np.array(image.convert("RGB")) if isinstance(image, Image.Image) else image

    if config.deskew:
        array = deskew(array)
    elif config.grayscale:
        array = to_grayscale(array)

    if config.denoise:
        array = denoise(array)

    if config.min_height:
        array = upscale_to_min_height(array, config.min_height)

    if config.adaptive_threshold is not None:
        array = adaptive_binarize(to_grayscale(array))

    if array.ndim == 2:
        return Image.fromarray(array).convert("RGB")
    return Image.fromarray(array)


def preprocess_file(
    path: Path | str, config: PreprocessConfig = CONFIG_FULL
) -> Image.Image:
    """Load an image file and preprocess it."""
    with Image.open(path) as image:
        return preprocess(image.convert("RGB"), config)


def load_page_image(path: Path | str, dpi: int = 150) -> Image.Image:
    """Load a page as an image.

    Handles PNG/JPEG directly, and PDFs by rasterising with poppler.
    """
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        from pdf2image import convert_from_path

        images = convert_from_path(str(path), dpi=dpi)
        if not images:
            raise ValueError(f"no page rendered from {path}")
        return images[0].convert("RGB")

    with Image.open(path) as image:
        return image.convert("RGB")
