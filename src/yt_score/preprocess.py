"""Image preprocessing for Audiveris OMR input.

Pipeline: grayscale → auto-invert → upscale 2x → denoise → CLAHE → adaptive threshold.
Also handles composing multiple strips into a single page image.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from yt_score.config import PreprocessConfig

logger = logging.getLogger(__name__)


def preprocess_strip(
    img_path: str | Path,
    output_path: str | Path,
    cfg: PreprocessConfig | None = None,
) -> np.ndarray:
    """Preprocess a single strip image for OMR.

    Returns the preprocessed binary image (black notation on white background).
    """
    cfg = cfg or PreprocessConfig()
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")

    return preprocess_array(img, str(output_path), cfg)


def preprocess_array(
    img: np.ndarray,
    output_path: str | None = None,
    cfg: PreprocessConfig | None = None,
) -> np.ndarray:
    """Preprocess an image array for OMR."""
    cfg = cfg or PreprocessConfig()

    # 1. Grayscale
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()

    # 2. Auto-invert dark backgrounds
    mean_val = float(gray.mean())
    if mean_val < cfg.invert_threshold:
        gray = 255 - gray
        logger.info("Auto-inverted dark background (mean %.0f → %.0f)", mean_val, gray.mean())

    # 3. Upscale
    if cfg.upscale_factor > 1:
        h, w = gray.shape
        gray = cv2.resize(
            gray,
            (w * cfg.upscale_factor, h * cfg.upscale_factor),
            interpolation=cv2.INTER_CUBIC,
        )

    # 4. Denoise (reduce video compression artifacts)
    denoised = cv2.fastNlMeansDenoising(
        gray,
        h=cfg.denoise_h,
        templateWindowSize=cfg.denoise_template_window,
        searchWindowSize=cfg.denoise_search_window,
    )

    # 5. CLAHE
    clahe = cv2.createCLAHE(
        clipLimit=cfg.clahe_clip_limit,
        tileGridSize=(cfg.clahe_tile_size, cfg.clahe_tile_size),
    )
    enhanced = clahe.apply(denoised)

    # 6. Adaptive threshold → binary
    binary = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=cfg.adaptive_block_size,
        C=cfg.adaptive_c,
    )

    if output_path:
        cv2.imwrite(str(output_path), binary)

    return binary


def compose_page(
    strip_paths: list[str | Path] | list[Path],
    output_path: str | Path,
    gap: int = 20,
) -> np.ndarray:
    """Stack strip images vertically with gaps into a single page.

    Args:
        strip_paths: Ordered list of strip image paths.
        output_path: Where to write the composed page.
        gap: Vertical gap between strips in pixels.

    Returns:
        The composed grayscale page image.
    """
    strips: list[np.ndarray] = []
    max_w = 0

    for p in strip_paths:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            logger.warning("Skipping unreadable strip: %s", p)
            continue
        strips.append(img)
        max_w = max(max_w, img.shape[1])

    if not strips:
        raise ValueError("No valid strips to compose")

    total_h = sum(s.shape[0] for s in strips) + gap * (len(strips) + 1)
    page = np.full((total_h, max_w), 255, dtype=np.uint8)

    y = gap
    for s in strips:
        h, w = s.shape
        x_off = (max_w - w) // 2
        page[y : y + h, x_off : x_off + w] = s
        y += h + gap

    cv2.imwrite(str(output_path), page)
    logger.info("Composed %d strips → %s (%dx%d)", len(strips), output_path, max_w, total_h)
    return page


def preprocess_strips(
    strip_paths: list[str | Path] | list[Path],
    output_dir: str | Path,
    cfg: PreprocessConfig | None = None,
) -> list[Path]:
    """Preprocess multiple strips and return paths to preprocessed images."""
    cfg = cfg or PreprocessConfig()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results: list[Path] = []
    for p in strip_paths:
        p = Path(p)
        out = output_dir / f"pp_{p.name}"
        preprocess_strip(p, out, cfg)
        results.append(out)
        logger.debug("Preprocessed %s → %s", p.name, out.name)

    return results
