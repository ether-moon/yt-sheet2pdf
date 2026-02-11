from __future__ import annotations

import cv2  # type: ignore
import numpy as np

from .config import IgnoreBand
from .util import apply_ignore_band


def preprocess_for_diff(roi_bgr: np.ndarray, diff_width: int, band: IgnoreBand) -> np.ndarray:
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    gray = apply_ignore_band(gray, band)

    h, w = gray.shape[:2]
    if w <= 0 or h <= 0:
        raise ValueError("ROI is empty after applying crop/ignore-band settings. Adjust the values.")

    if w != diff_width:
        scale = diff_width / float(w)
        new_h = max(1, int(round(h * scale)))
        gray = cv2.resize(gray, (diff_width, new_h), interpolation=cv2.INTER_AREA)

    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    return gray


def diff_ratio(prev: np.ndarray, cur: np.ndarray, pixel_threshold: int) -> float:
    if prev.shape != cur.shape:
        cur = cv2.resize(cur, (prev.shape[1], prev.shape[0]), interpolation=cv2.INTER_AREA)

    d = cv2.absdiff(prev, cur)
    _, th = cv2.threshold(d, pixel_threshold, 255, cv2.THRESH_BINARY)

    kernel = np.ones((3, 3), np.uint8)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=1)

    changed = cv2.countNonZero(th)
    total = th.shape[0] * th.shape[1]
    return float(changed) / float(total)


def enhance_for_print(roi_bgr: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return roi_bgr
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    if mode == "gray":
        return gray
    if mode == "bw":
        bw = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10
        )
        return bw
    raise ValueError(f"unknown enhance mode: {mode}")
