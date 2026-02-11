from __future__ import annotations

from pathlib import Path

import cv2  # type: ignore
import numpy as np

from .config import CropRect, ExtractConfig, IgnoreBand


def _clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


def _safe_imwrite(path: Path, img: np.ndarray) -> None:
    ok = cv2.imwrite(str(path), img)
    if not ok:
        raise RuntimeError(f"Failed to write image: {path} (check disk space/permissions)")


def _use_temporal(cfg: ExtractConfig) -> bool:
    return (
        cfg.cursor.mode != "off"
        and cfg.cursor_remove == "temporal"
        and cfg.temporal_frames > 1
    )


def parse_crop(crop: str, frame_w: int, frame_h: int) -> CropRect:
    parts = [p.strip() for p in crop.split(",")]
    if len(parts) != 4:
        raise ValueError("crop must be in 'x,y,w,h' format.")

    vals = [float(p) for p in parts]
    x_f, y_f, w_f, h_f = vals

    def to_px(v: float, full: int) -> int:
        if 0.0 <= v <= 1.0:
            return int(round(v * full))
        return int(round(v))

    x = to_px(x_f, frame_w)
    y = to_px(y_f, frame_h)
    w = to_px(w_f, frame_w)
    h = to_px(h_f, frame_h)

    x = _clamp(x, 0, frame_w - 1)
    y = _clamp(y, 0, frame_h - 1)
    w = _clamp(w, 1, frame_w - x)
    h = _clamp(h, 1, frame_h - y)

    return CropRect(x=x, y=y, w=w, h=h)


def parse_ignore_band(s: str) -> IgnoreBand:
    parts = [p.strip() for p in s.split(",")]
    if len(parts) != 4:
        raise ValueError("ignore-band must be in 'top,bottom,left,right' format.")
    vals = [float(p) for p in parts]
    for v in vals:
        if v < 0.0 or v >= 1.0:
            raise ValueError("ignore-band values must be >= 0 and < 1.")
    return IgnoreBand(top=vals[0], bottom=vals[1], left=vals[2], right=vals[3])


def crop_roi(frame: np.ndarray, rect: CropRect) -> np.ndarray:
    return frame[rect.y:rect.y + rect.h, rect.x:rect.x + rect.w]


def apply_ignore_band(gray: np.ndarray, band: IgnoreBand) -> np.ndarray:
    h, w = gray.shape[:2]
    top = int(round(h * band.top))
    bottom = int(round(h * (1.0 - band.bottom)))
    left = int(round(w * band.left))
    right = int(round(w * (1.0 - band.right)))

    top = _clamp(top, 0, h - 1)
    bottom = _clamp(bottom, top + 1, h)
    left = _clamp(left, 0, w - 1)
    right = _clamp(right, left + 1, w)

    return gray[top:bottom, left:right]
