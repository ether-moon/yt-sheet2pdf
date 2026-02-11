from __future__ import annotations

from typing import Optional, Tuple

import cv2  # type: ignore
import numpy as np

from .config import CursorConfig


def _cursor_mask_hsv(roi_bgr: np.ndarray, mode: str) -> np.ndarray:
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)

    def add_range(lower: Tuple[int, int, int], upper: Tuple[int, int, int]) -> None:
        nonlocal mask
        m = cv2.inRange(hsv, np.array(lower, dtype=np.uint8), np.array(upper, dtype=np.uint8))
        mask = cv2.bitwise_or(mask, m)

    if mode in ("green", "auto"):
        add_range((40, 80, 80), (90, 255, 255))

    if mode in ("red", "auto"):
        add_range((0, 80, 80), (10, 255, 255))
        add_range((170, 80, 80), (179, 255, 255))

    if mode in ("blue", "auto"):
        add_range((100, 50, 50), (130, 255, 255))


    if mode in ("gray", "auto"):
        add_range((0, 0, 100), (179, 40, 200))
    return mask


def _mask_bbox(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    ys, xs = np.where(mask > 0)
    if xs.size == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    return x0, x1, y0, y1


def _filter_cursor_mask_cc(mask: np.ndarray, cfg: CursorConfig) -> np.ndarray:
    h, w = mask.shape[:2]
    min_h = int(round(h * cfg.min_height_ratio))
    max_w = int(round(w * cfg.max_width_ratio))

    if min_h <= 0 or max_w <= 0:
        return np.zeros_like(mask)

    kernel = np.ones((3, 3), np.uint8)
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    filtered = np.zeros_like(mask)
    for idx in range(1, n_labels):
        comp_w = int(stats[idx, cv2.CC_STAT_WIDTH])
        comp_h = int(stats[idx, cv2.CC_STAT_HEIGHT])
        is_tall_narrow = comp_h >= (comp_w * 2)
        if comp_h >= min_h and comp_w <= max_w and is_tall_narrow:
            filtered[labels == idx] = 255

    return filtered


def _cursor_candidate_mask(mask: np.ndarray, cfg: CursorConfig) -> np.ndarray:
    h, w = mask.shape[:2]
    bbox = _mask_bbox(mask)
    if bbox is None:
        return np.zeros_like(mask)

    x0, x1, y0, y1 = bbox
    bw = x1 - x0 + 1
    bh = y1 - y0 + 1
    min_h = int(round(h * cfg.min_height_ratio))
    max_w = int(round(w * cfg.max_width_ratio))

    if bh < min_h:
        return np.zeros_like(mask)

    if bw <= max_w:
        return mask

    filtered = _filter_cursor_mask_cc(mask, cfg)
    filtered_bbox = _mask_bbox(filtered)
    if filtered_bbox is None:
        col_sums = np.sum(mask, axis=0) / 255
        min_col_pixels = int(round(h * cfg.min_height_ratio * 0.5))
        cursor_cols = np.where(col_sums >= min_col_pixels)[0]
        if cursor_cols.size > 0:
            col_min, col_max = int(cursor_cols.min()), int(cursor_cols.max())
            band_w = col_max - col_min + 1
            if band_w <= max_w:
                col_mask = np.zeros_like(mask)
                col_mask[:, col_min : col_max + 1] = mask[:, col_min : col_max + 1]
                return col_mask
        return np.zeros_like(mask)

    fx0, fx1, fy0, fy1 = filtered_bbox
    fbw = fx1 - fx0 + 1
    fbh = fy1 - fy0 + 1
    if fbh < min_h or fbw > max_w:
        return np.zeros_like(mask)

    return filtered


def detect_cursor_x(roi_bgr: np.ndarray, mode: str = "auto") -> Tuple[float, float]:
    """Return (x_norm, confidence). x_norm in [0,1], -1 if not detected."""
    mask = _cursor_mask_hsv(roi_bgr, mode)
    if int(cv2.countNonZero(mask)) == 0:
        return -1.0, 0.0

    h, w = mask.shape[:2]
    col_sum = mask.astype(np.float32).sum(axis=0) / 255.0
    min_col_pixels = h * 0.15
    cursor_cols = np.where(col_sum >= min_col_pixels)[0]

    if len(cursor_cols) == 0:
        return -1.0, 0.0

    weights = col_sum[cursor_cols]
    x_centroid = float(np.sum(cursor_cols * weights) / np.sum(weights))
    x_norm = x_centroid / w

    col_span = int(cursor_cols[-1] - cursor_cols[0] + 1)
    width_ratio = col_span / w
    peak_height = float(col_sum.max()) / h

    confidence = 0.0
    if width_ratio < 0.03 and peak_height > 0.3:
        confidence = min(1.0, peak_height)
    elif width_ratio < 0.08 and peak_height > 0.2:
        confidence = min(0.7, peak_height * 0.8)
    elif width_ratio < 0.15 and peak_height > 0.15:
        confidence = min(0.4, peak_height * 0.5)

    return x_norm, confidence


def remove_cursor_inpaint(roi_bgr: np.ndarray, cfg: CursorConfig) -> np.ndarray:
    if cfg.mode == "off":
        return roi_bgr

    mask = _cursor_mask_hsv(roi_bgr, cfg.mode)
    nz = int(cv2.countNonZero(mask))
    if nz <= 0:
        return roi_bgr

    h, w = mask.shape[:2]
    area_ratio = nz / float(h * w)
    if area_ratio > cfg.max_area_ratio:
        return roi_bgr

    mask = _cursor_candidate_mask(mask, cfg)
    if int(cv2.countNonZero(mask)) <= 0:
        return roi_bgr

    if cfg.dilate_iter > 0:
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=int(cfg.dilate_iter))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    return cv2.inpaint(roi_bgr, mask, float(cfg.inpaint_radius), cv2.INPAINT_TELEA)


def whiten_cursor_for_analysis(roi_bgr: np.ndarray, cfg: CursorConfig) -> np.ndarray:
    if cfg.mode == "off":
        return roi_bgr
    mask = _cursor_mask_hsv(roi_bgr, cfg.mode)
    if int(cv2.countNonZero(mask)) <= 0:
        return roi_bgr

    h, w = mask.shape[:2]
    area_ratio = float(cv2.countNonZero(mask)) / float(h * w)
    if area_ratio > cfg.max_area_ratio:
        return roi_bgr

    mask = _cursor_candidate_mask(mask, cfg)
    if int(cv2.countNonZero(mask)) <= 0:
        return roi_bgr

    if cfg.dilate_iter > 0:
        k = np.ones((3, 3), np.uint8)
        mask = cv2.dilate(mask, k, iterations=int(cfg.dilate_iter))

    area_ratio = float(cv2.countNonZero(mask)) / float(h * w)
    if area_ratio > cfg.max_area_ratio:
        return roi_bgr

    inv_mask = cv2.bitwise_not(mask)
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    bg_pixels = gray[inv_mask > 0]
    bg_median = float(np.median(bg_pixels)) if bg_pixels.size > 0 else 255.0
    fill_color: Tuple[int, int, int] = (255, 255, 255) if bg_median > 127 else (0, 0, 0)

    out = roi_bgr.copy()
    out[mask > 0] = fill_color
    return out
