from __future__ import annotations

from typing import Optional

import cv2  # type: ignore
import numpy as np


def _sheet_page_reject_reason(
    roi_bgr: np.ndarray,
    min_gray_mean: float = 20.0,
    min_gray_std: float = 10.0,
    max_sat_mean: float = 100.0,
) -> Optional[str]:
    if roi_bgr.size == 0:
        return "empty roi"

    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    gray_mean = float(np.mean(gray))
    if gray_mean < float(min_gray_mean):
        return f"gray_mean={gray_mean:.1f}<{min_gray_mean:.1f}"

    gray_std = float(np.std(gray))
    if gray_std < float(min_gray_std):
        return f"gray_std={gray_std:.1f}<{min_gray_std:.1f}"

    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    sat_mean = float(np.mean(hsv[:, :, 1]))
    if sat_mean > float(max_sat_mean):
        return f"sat_mean={sat_mean:.1f}>{max_sat_mean:.1f}"

    return None


def _is_valid_sheet_page(
    roi_bgr: np.ndarray,
    min_gray_mean: float = 20.0,
    min_gray_std: float = 10.0,
    max_sat_mean: float = 100.0,
) -> bool:
    return _sheet_page_reject_reason(
        roi_bgr,
        min_gray_mean=min_gray_mean,
        min_gray_std=min_gray_std,
        max_sat_mean=max_sat_mean,
    ) is None
