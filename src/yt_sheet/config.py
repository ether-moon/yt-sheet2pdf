from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class VideoMeta:
    title: str = ""
    url: str = ""


@dataclass(frozen=True)
class CropRect:
    x: int
    y: int
    w: int
    h: int


@dataclass(frozen=True)
class IgnoreBand:
    top: float = 0.0
    bottom: float = 0.0
    left: float = 0.0
    right: float = 0.0


@dataclass(frozen=True)
class CursorConfig:
    mode: str = "auto"
    dilate_iter: int = 1
    inpaint_radius: int = 3
    max_area_ratio: float = 0.03
    min_height_ratio: float = 0.45
    max_width_ratio: float = 0.20


@dataclass
class ExtractConfig:
    sample_interval: float
    motion_th: float
    stable_th: float
    stable_frames: int
    pixel_diff_th: int
    hash_th: int
    min_gap_s: float
    diff_width: int
    enhance: str
    ignore_band: IgnoreBand
    cursor: CursorConfig
    cursor_remove: str
    temporal_frames: int
    capture_first: bool
    max_pages: int
    valid_page_min_gray_mean: float = 20.0
    valid_page_min_gray_std: float = 10.0
    valid_page_max_sat_mean: float = 100.0
    trim_above_px: int = 90
    trim_below_px: int = 80
    trim_pad: int = 0
    trim_enabled: bool = True
    staff_y_in_roi: Optional[int] = None
    dedup_hash_th: int = 6
    dedup_diff_safe_th: float = 0.004
    dedup_diff_width: int = 1920
    dedup_pixel_diff_th: int = 5
    scroll_mode: str = "auto"
    scroll_prescan_samples: int = 30
    scroll_auto_moving_ratio: float = 0.8
    scroll_motion_th: float = 0.06
    subtle_cross_diff_min: float = 0.016
    subtle_acc_th: float = 0.035
    subtle_consec_min: int = 3
    subtle_arm_gap_s: float = 3.0
    subtle_cooldown_s: float = 2.0
    deadline_gap_s: float = 8.0
    dedup_time_gap_exempt_s: float = 8.0
