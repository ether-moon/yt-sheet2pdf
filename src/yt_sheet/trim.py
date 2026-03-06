from __future__ import annotations

from typing import Optional

import cv2  # type: ignore
import numpy as np


def trim_to_notation(
    img_bgr: np.ndarray,
    trim_above_px: int = 70,
    trim_below_px: int = 80,
    pad: int = 0,
    staff_top_hint: Optional[int] = None,
) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    bg_median = float(np.median(gray))

    threshold_type = cv2.THRESH_BINARY if bg_median < 80 else cv2.THRESH_BINARY_INV

    thr = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, threshold_type, 31, 15
    )

    kernel_len = max(20, w // 8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_len, 1))
    det = cv2.morphologyEx(thr, cv2.MORPH_OPEN, kernel, iterations=1)

    line_density = np.sum(det > 0, axis=1) / float(w)
    staff_rows = np.where(line_density > 0.30)[0]

    if staff_top_hint is not None and staff_top_hint > 0:
        staff_top = staff_top_hint
    elif staff_rows.size > 0:
        staff_top = int(staff_rows[0])
    else:
        return img_bgr

    if staff_rows.size > 0:
        staff_bot = int(staff_rows[-1])
    else:
        staff_bot = h - 10

    y_bot = min(h, staff_bot + trim_below_px + pad)

    _HIGH_STD_THRESHOLD = 15.0
    _MIN_BLOCK_ROWS = 8
    # Auto-adjust trim_above_px: if the region between current trim and
    # an extended limit contains notation-like content (ink), expand the
    # trim to preserve it (e.g. hi-hat open markers above the staff).
    _TRIM_ABOVE_MAX = 130
    if staff_top > _TRIM_ABOVE_MAX and trim_above_px < _TRIM_ABOVE_MAX:
        ext_top = max(0, staff_top - _TRIM_ABOVE_MAX)
        std_top = max(0, staff_top - trim_above_px)
        if ext_top < std_top:
            ext_region = gray[ext_top:std_top, :]
            if bg_median >= 128:
                ink_ratio = float(np.mean(ext_region < 200))
            else:
                ink_ratio = float(np.mean(ext_region > 60))
            if ink_ratio > 0.015:
                trim_above_px = _TRIM_ABOVE_MAX

    y_top = max(0, staff_top - trim_above_px - pad)

    if bg_median >= 128 and staff_top > 20:
        above_staff = gray[0:staff_top, :]
        row_std = np.std(above_staff.astype(np.float32), axis=1)

        in_block = False
        block_start = 0
        block_end = -1
        for i in range(len(row_std)):
            if row_std[i] >= _HIGH_STD_THRESHOLD:
                if not in_block:
                    in_block = True
                    block_start = i
            else:
                if in_block:
                    block_len = i - block_start
                    if block_len >= _MIN_BLOCK_ROWS and block_start < 10:
                        block_end = i
                    in_block = False
                    break

        if block_end > 0:
            y_top = block_end

    trimmed = img_bgr[y_top:y_bot, :]

    # Whitespace reduction: if >15% of trimmed height is blank rows,
    # tighten to the bounding box of actual notation content.
    th, tw = trimmed.shape[:2]
    if th > 20:
        trim_gray = cv2.cvtColor(trimmed, cv2.COLOR_BGR2GRAY) if trimmed.ndim == 3 else trimmed
        if bg_median >= 128:
            ink_per_row = np.mean(trim_gray < 200, axis=1)
        else:
            ink_per_row = np.mean(trim_gray > 60, axis=1)
        _WS_INK_TH = 0.01  # 1% of row width = "has ink"
        ink_rows = np.where(ink_per_row > _WS_INK_TH)[0]
        if len(ink_rows) >= 2:
            ct = max(0, int(ink_rows[0]) - 5)
            cb = min(th, int(ink_rows[-1]) + 6)
            whitespace_frac = 1.0 - (cb - ct) / float(th)
            if whitespace_frac > 0.15:
                trimmed = trimmed[ct:cb, :]

    return trimmed
