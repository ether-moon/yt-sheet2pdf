from __future__ import annotations

from typing import List, Optional, Tuple

import cv2  # type: ignore
import numpy as np

from .config import CropRect
from .util import _clamp


def auto_crop_staff_lines(
    frame_bgr: np.ndarray,
    search_y0: float = 0.55,
    resize_w: int = 1280,
    kernel_len_frac: int = 10,
    min_line_w_ratio: float = 0.40,
    max_line_h_ratio: float = 0.08,
    min_line_count: int = 4,
    pad_top_mult: float = 1.7,
    pad_bottom_mult: float = 1.2,
    max_pad_top_px: int = 180,
    full_width: bool = True,
) -> Optional[Tuple[CropRect, int]]:
    fh0, fw0 = frame_bgr.shape[:2]
    scale = 1.0
    frame = frame_bgr
    if fw0 > resize_w:
        scale = resize_w / float(fw0)
        frame = cv2.resize(frame_bgr, (resize_w, int(round(fh0 * scale))), interpolation=cv2.INTER_AREA)

    fh, fw = frame.shape[:2]
    y0 = int(round(fh * float(search_y0)))
    y0 = _clamp(y0, 0, fh - 1)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    roi = gray[y0:, :]
    if roi.size == 0:
        return None

    kernel_len = max(20, fw // int(kernel_len_frac))
    min_w = min_line_w_ratio * fw
    max_h = max_line_h_ratio * roi.shape[0]

    def detect_boxes(threshold_type: int) -> List[Tuple[int, int, int, int]]:
        thr = cv2.adaptiveThreshold(
            roi, 255, cv2.ADAPTIVE_THRESH_MEAN_C, threshold_type, 31, 15
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_len, 1))
        det = cv2.morphologyEx(thr, cv2.MORPH_OPEN, kernel, iterations=1)
        det = cv2.dilate(det, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)
        contours, _ = cv2.findContours(det, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        out: List[Tuple[int, int, int, int]] = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if w < min_w:
                continue
            if h > max_h:
                continue
            out.append((x, y, w, h))
        return out

    min_lines = int(min_line_count)
    boxes = detect_boxes(cv2.THRESH_BINARY_INV)
    if len(boxes) < min_lines:
        boxes = detect_boxes(cv2.THRESH_BINARY)
        min_lines = max(1, min_lines - 1)

    if len(boxes) < min_lines:
        return None

    x0 = min(b[0] for b in boxes)
    y0b = min(b[1] for b in boxes)
    x1 = max(b[0] + b[2] for b in boxes)
    y1 = max(b[1] + b[3] for b in boxes)

    staff_h = max(1, y1 - y0b)
    pad_top = int(round(staff_h * pad_top_mult))
    pad_top = min(pad_top, int(max_pad_top_px))
    pad_bottom = int(round(staff_h * pad_bottom_mult))

    x0_full = int(round((x0) / scale))
    x1_full = int(round((x1) / scale))
    y0_full = int(round((y0 + y0b - pad_top) / scale))
    y1_full = int(round((y0 + y1 + pad_bottom) / scale))

    y0_full = _clamp(y0_full, 0, fh0 - 1)
    y1_full = _clamp(y1_full, y0_full + 1, fh0)

    if full_width:
        x0_full = 0
        x1_full = fw0
    else:
        x0_full = _clamp(x0_full, 0, fw0 - 1)
        x1_full = _clamp(x1_full, x0_full + 1, fw0)

    crop = CropRect(x=x0_full, y=y0_full, w=x1_full - x0_full, h=y1_full - y0_full)

    staff_y_abs = int(round((y0 + y0b) / scale))
    staff_y_in_roi = max(0, staff_y_abs - y0_full)

    return crop, staff_y_in_roi
