"""OpenCV-based notehead shape classifier.

Classifies noteheads into: x (cross), oval, open_circle, diamond, ghost.
Uses shape features computed from the ROI:
- Skeleton endpoint count (x-head ≈ 4+, oval ≈ 0-3)
- Fill ratio (black pixels / area)
- Circularity (for open circles)
- Diagonal energy ratio
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum

import cv2
import numpy as np


from yt_score.audiveris_parser import Bounds, HeadInter, SheetAnalysis
from yt_score.config import ClassifierConfig

logger = logging.getLogger(__name__)


class HeadType(str, Enum):
    """Notehead classification types."""

    X = "x"
    OVAL = "oval"
    OPEN_CIRCLE = "open_circle"
    DIAMOND = "diamond"
    GHOST = "ghost"
    UNKNOWN = "unknown"


@dataclass
class ClassifiedHead:
    """A notehead with both Audiveris structural data and OpenCV classification."""

    # From Audiveris
    head_inter: HeadInter

    # From OpenCV classifier
    head_type: HeadType
    confidence: float

    # Shape features
    fill_ratio: float = 0.0
    endpoints: int = 0
    junctions: int = 0
    circularity: float = 0.0
    diag_ratio: float = 0.0

    @property
    def staff(self) -> int:
        return self.head_inter.staff

    @property
    def pitch(self) -> int:
        return self.head_inter.pitch

    @property
    def bounds(self) -> Bounds:
        return self.head_inter.bounds


def _extract_roi(
    img: np.ndarray,
    bounds: Bounds,
    padding: int = 5,
) -> np.ndarray | None:
    """Extract a padded ROI from the image at the given bounds."""
    h_img, w_img = img.shape[:2]
    x1 = max(0, bounds.x - padding)
    y1 = max(0, bounds.y - padding)
    x2 = min(w_img, bounds.x + bounds.w + padding)
    y2 = min(h_img, bounds.y + bounds.h + padding)

    if x2 <= x1 or y2 <= y1:
        return None

    roi = img[y1:y2, x1:x2]
    if roi.size == 0:
        return None

    return roi


def _compute_features(roi: np.ndarray) -> dict[str, float | int]:
    """Compute shape features for a notehead ROI.

    Args:
        roi: Grayscale ROI image.

    Returns:
        Dict of feature name → value.
    """
    if len(roi.shape) == 3:
        roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    h, w = roi.shape
    _, binary = cv2.threshold(roi, 128, 255, cv2.THRESH_BINARY_INV)

    # Fill ratio
    black_px = int(np.sum(binary > 0))
    total_px = h * w
    fill_ratio = black_px / total_px if total_px > 0 else 0.0

    # Aspect ratio
    aspect_ratio = w / h if h > 0 else 1.0

    # Diagonal energy
    sobel_h = cv2.Sobel(roi, cv2.CV_64F, 1, 0, ksize=3)
    sobel_v = cv2.Sobel(roi, cv2.CV_64F, 0, 1, ksize=3)
    diag_energy = float(np.sum(np.abs(sobel_h + sobel_v)) + np.sum(np.abs(sobel_h - sobel_v)))
    axis_energy = float(np.sum(np.abs(sobel_h)) + np.sum(np.abs(sobel_v)))
    diag_ratio = diag_energy / (axis_energy + 1e-6)

    # Skeleton analysis
    from skimage.morphology import skeletonize

    skel = skeletonize(binary > 0).astype(np.uint8) * 255
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    neighbor_count = cv2.filter2D(skel // 255, -1, kernel)
    endpoints = int(np.sum((skel > 0) & (neighbor_count == 1)))
    junctions = int(np.sum((skel > 0) & (neighbor_count >= 3)))

    # Circularity
    circularity = 0.0
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        perimeter = cv2.arcLength(largest, True)
        if perimeter > 0:
            circularity = 4 * np.pi * area / (perimeter * perimeter)

    return {
        "fill_ratio": round(fill_ratio, 4),
        "aspect_ratio": round(aspect_ratio, 4),
        "diag_ratio": round(diag_ratio, 4),
        "endpoints": endpoints,
        "junctions": junctions,
        "circularity": round(circularity, 4),
    }


def classify_head(
    roi: np.ndarray,
    cfg: ClassifierConfig | None = None,
) -> tuple[HeadType, float, dict[str, float | int]]:
    """Classify a notehead ROI.

    Returns:
        (head_type, confidence, features)
    """
    cfg = cfg or ClassifierConfig()
    features = _compute_features(roi)

    endpoints = features["endpoints"]
    fill = features["fill_ratio"]
    circ = features["circularity"]

    # Rule-based classification with confidence scoring
    # Priority: open_circle > x > diamond > ghost > oval

    # Open circle: high circularity, low fill (hollow)
    if circ > cfg.min_circle_circularity and fill < cfg.max_circle_fill:
        return HeadType.OPEN_CIRCLE, 0.9, features

    # X-notehead: 4+ skeleton endpoints (cross shape)
    if endpoints >= cfg.min_x_endpoints:
        # Confidence scales with endpoint count
        conf = min(0.95, 0.6 + (endpoints - cfg.min_x_endpoints) * 0.1)
        return HeadType.X, conf, features

    # Diamond: low fill, somewhat angular
    if fill < cfg.max_diamond_fill and endpoints >= cfg.min_diamond_endpoints:
        return HeadType.DIAMOND, 0.6, features

    # Default: oval
    conf = min(0.9, 0.5 + (3 - min(endpoints, 3)) * 0.15)
    return HeadType.OVAL, conf, features


def classify_all_heads(
    image: np.ndarray,
    analysis: SheetAnalysis,
    cfg: ClassifierConfig | None = None,
) -> list[ClassifiedHead]:
    """Classify all Audiveris-detected noteheads in the composite image.

    Args:
        image: The composite page image (grayscale or BGR).
        analysis: Parsed Audiveris structural data.
        cfg: Classifier configuration.

    Returns:
        List of ClassifiedHead with type assignments.
    """
    cfg = cfg or ClassifierConfig()
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    results: list[ClassifiedHead] = []
    type_counts: dict[str, int] = {}

    for head in analysis.heads:
        roi = _extract_roi(image, head.bounds, padding=cfg.roi_padding)
        if roi is None:
            results.append(ClassifiedHead(
                head_inter=head,
                head_type=HeadType.UNKNOWN,
                confidence=0.0,
            ))
            continue

        head_type, confidence, features = classify_head(roi, cfg)

        classified = ClassifiedHead(
            head_inter=head,
            head_type=head_type,
            confidence=confidence,
            fill_ratio=features["fill_ratio"],
            endpoints=int(features["endpoints"]),
            junctions=int(features["junctions"]),
            circularity=features["circularity"],
            diag_ratio=features["diag_ratio"],
        )
        results.append(classified)
        type_counts[head_type.value] = type_counts.get(head_type.value, 0) + 1

    logger.info(
        "Classified %d heads: %s",
        len(results),
        ", ".join(f"{k}={v}" for k, v in sorted(type_counts.items())),
    )

    return results
