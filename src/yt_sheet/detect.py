from __future__ import annotations

import collections
from pathlib import Path
from typing import List, Optional, Tuple

import cv2  # type: ignore
import numpy as np

from .config import CropRect, CursorConfig, ExtractConfig, IgnoreBand
from .crop import auto_crop_staff_lines
from .cursor import detect_cursor_x, remove_cursor_inpaint, whiten_cursor_for_analysis
from .enhance import diff_ratio, enhance_for_print, preprocess_for_diff
from .hash import hamming, phash_64
from .trim import trim_to_notation
from .util import _clamp, _safe_imwrite, _use_temporal, apply_ignore_band, crop_roi
from .validate import _is_valid_sheet_page, _sheet_page_reject_reason

_NO_BAND = IgnoreBand(top=0.0, bottom=0.0, left=0.0, right=0.0)
_COLLECT_DRIFT_TH = 0.15
_MEAS_CROP_H = 0.10
_MEAS_CROP_W = 0.12
_MEAS_DIFF_TH = 0.04
_MEAS_JITTER_PX = 2
_MEAS_EDGE_TH = 8.0
_MEAS_CONTRAST_TH = 12.0
_ATTEMPT_COOLDOWN_S = 1.0
_ENDGAME_WINDOW_S = 10.0
_ENDGAME_MAX_CAPTURES = 2
_ENDGAME_STALE_S = 5.0
_FIRST_PAGE_TIMEOUT_S = 3.0
_CX_RESET_HIGH = 0.40
_CX_RESET_LOW = 0.25
_CX_RESET_CONF = 0.3


def _measure_area_diff(
    a: np.ndarray,
    b: np.ndarray,
    cursor_cfg: Optional[CursorConfig] = None,
) -> Tuple[float, bool]:
    """Compare the top-left corner (measure number region) of two strips.

    Returns ``(diff, confident)`` where *diff* is the fraction of pixels that
    differ significantly and *confident* indicates whether the measure-number
    region has enough visual structure (edge energy and contrast) to make the
    comparison meaningful.

    A high *diff* value means the measure numbers are likely different even if
    the rest of the page is visually identical (e.g. repeated drum patterns).

    The comparison includes a ±2 px jitter guard to avoid false positives from
    minor crop alignment shifts between frames.

    When *cursor_cfg* is supplied the cursor column is whitened on both
    inputs before cropping so that cursor position differences don't
    pollute the comparison.
    """
    if cursor_cfg is not None and cursor_cfg.mode != "off":
        a = whiten_cursor_for_analysis(a, cursor_cfg)
        b = whiten_cursor_for_analysis(b, cursor_cfg)

    h_a, w_a = a.shape[:2]
    h_b, w_b = b.shape[:2]
    ch = max(1, int(h_a * _MEAS_CROP_H))
    cw = max(1, int(w_a * _MEAS_CROP_W))

    # Convert to grayscale at full resolution for cropping
    ga_full = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) if a.ndim == 3 else a
    gb_full = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY) if b.ndim == 3 else b

    # Base crop for confidence assessment
    ga_base = cv2.resize(ga_full[0:ch, 0:cw], (96, 48), interpolation=cv2.INTER_AREA)

    # Confidence: edge energy + contrast on reference crop
    sobel_x = cv2.Sobel(ga_base, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(ga_base, cv2.CV_64F, 0, 1, ksize=3)
    edge_energy = float(np.sqrt(sobel_x ** 2 + sobel_y ** 2).mean())
    contrast = float(ga_base.astype(np.float64).std())
    confident = edge_energy > _MEAS_EDGE_TH and contrast > _MEAS_CONTRAST_TH

    # Jitter guard: try ±2 px offsets, take minimum diff
    J = _MEAS_JITTER_PX
    offsets = [
        (0, 0, 0, 0),      # no shift
        (0, 0, J, 0),       # b shifted down
        (0, 0, 0, J),       # b shifted right
        (J, 0, 0, 0),       # a shifted down (≈ b shifted up)
        (0, J, 0, 0),       # a shifted right (≈ b shifted left)
    ]
    best_diff = 1.0
    for ady, adx, bdy, bdx in offsets:
        ay1, ax1 = ady + ch, adx + cw
        by1, bx1 = bdy + ch, bdx + cw
        if ay1 > h_a or ax1 > w_a or by1 > h_b or bx1 > w_b:
            continue
        ca = cv2.resize(ga_full[ady:ay1, adx:ax1], (96, 48), interpolation=cv2.INTER_AREA)
        cb = cv2.resize(gb_full[bdy:by1, bdx:bx1], (96, 48), interpolation=cv2.INTER_AREA)
        d = cv2.absdiff(ca, cb)
        val = float(np.count_nonzero(d > 15)) / float(d.size)
        if val < best_diff:
            best_diff = val

    return best_diff, confident


def _coarse_drift(a: np.ndarray, b: np.ndarray) -> float:
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) if a.ndim == 3 else a
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY) if b.ndim == 3 else b
    small_h, small_w = 64, max(1, int(64 * ga.shape[1] / max(1, ga.shape[0])))
    ga = cv2.resize(ga, (small_w, small_h), interpolation=cv2.INTER_AREA)
    gb = cv2.resize(gb, (small_w, small_h), interpolation=cv2.INTER_AREA)
    ga = cv2.GaussianBlur(ga, (7, 7), 0)
    gb = cv2.GaussianBlur(gb, (7, 7), 0)
    diff = cv2.absdiff(ga, gb)
    return float(np.count_nonzero(diff > 12)) / float(diff.size)


def _apply_ignore_band_bgr(roi_bgr: np.ndarray, band: IgnoreBand) -> np.ndarray:
    h, w = roi_bgr.shape[:2]
    top = _clamp(int(round(h * band.top)), 0, h - 1)
    bottom = _clamp(int(round(h * (1.0 - band.bottom))), top + 1, h)
    left = _clamp(int(round(w * band.left)), 0, w - 1)
    right = _clamp(int(round(w * (1.0 - band.right))), left + 1, w)
    return roi_bgr[top:bottom, left:right]


def _cursor_masked_diff(
    a: np.ndarray, b: np.ndarray, pixel_threshold: int,
) -> float:
    if a.shape != b.shape:
        target_w = min(a.shape[1], b.shape[1])
        target_h = min(a.shape[0], b.shape[0])
        if (a.shape[1], a.shape[0]) != (target_w, target_h):
            a = cv2.resize(a, (target_w, target_h), interpolation=cv2.INTER_AREA)
        if (b.shape[1], b.shape[0]) != (target_w, target_h):
            b = cv2.resize(b, (target_w, target_h), interpolation=cv2.INTER_AREA)
    raw_diff = cv2.absdiff(a, b)
    col_mean = raw_diff.astype(np.float32).mean(axis=0)
    median_val = float(np.median(col_mean))
    cursor_th = max(median_val * 3.0, 2.0)
    cursor_cols = col_mean > cursor_th
    if cursor_cols.any():
        avg = ((a.astype(np.int16) + b.astype(np.int16)) // 2).astype(np.uint8)
        a = a.copy()
        b = b.copy()
        a[:, cursor_cols] = avg[:, cursor_cols]
        b[:, cursor_cols] = avg[:, cursor_cols]
    return diff_ratio(a, b, pixel_threshold=pixel_threshold)


def _parse_cursor_x(p: Path) -> float:
    stem = p.stem
    cx_idx = stem.rfind("_cx")
    if cx_idx < 0:
        return -1.0
    after = stem[cx_idx + 3:]
    s_idx = after.find("_s")
    if s_idx >= 0:
        after = after[:s_idx]
    try:
        return float(after)
    except ValueError:
        return -1.0


def _parse_segment_id(p: Path) -> int:
    stem = p.stem
    s_idx = stem.rfind("_s")
    if s_idx < 0:
        return 0
    try:
        return int(stem[s_idx + 2:])
    except ValueError:
        return 0


def _parse_frame_index(p: Path) -> int:
    """Parse frame index from filename like page_0001_f000000048_cx-1.000_s0.png."""
    stem = p.stem
    f_idx = stem.find("_f")
    if f_idx < 0:
        return -1
    after = stem[f_idx + 2:]
    cx_idx = after.find("_cx")
    if cx_idx >= 0:
        after = after[:cx_idx]
    try:
        return int(after)
    except ValueError:
        return -1



# ring buffer entry: (hash, diff_img, roi_bgr, segment_id)
_KeptEntry = Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], int]


def _is_dup_of_recent_kept(
    new_hash: np.ndarray,
    new_diff_img: np.ndarray,
    recent_kept: "collections.deque[_KeptEntry]",
    cfg: ExtractConfig,
    current_segment_id: int = 0,
    new_roi: Optional[np.ndarray] = None,
) -> Tuple[bool, int, float]:
    """Check against a ring buffer of recently kept (hash, diff_img, roi, seg) tuples.

    If the candidate is pixel-identical (dist ≤ 1, pdiff < 0.0005) to an entry
    from a *different* segment, it is treated as a new musical page (cursor-X
    reset) and NOT marked as duplicate — but only when the measure-number
    region also confirms a genuine page change (confident + diff above threshold).
    When confidence is low, the original hash+pixel behavior is preserved.
    """
    for entry in recent_kept:
        kept_hash, kept_diff = entry[0], entry[1]
        kept_seg = entry[3] if len(entry) > 3 else 0
        dist = hamming(new_hash, kept_hash)
        if dist < cfg.dedup_hash_th:
            pdiff = _cursor_masked_diff(kept_diff, new_diff_img, cfg.dedup_pixel_diff_th)
            if pdiff < cfg.dedup_diff_safe_th:
                # Cross-segment pixel-identical pages: likely a cursor-X reset
                # producing a visually identical but musically different page.
                # Thresholds relaxed from (1, 0.0005) to accommodate cursor
                # residuals in temporal median images.
                if kept_seg != current_segment_id and dist <= 2 and pdiff < 0.002:
                    continue
                return True, dist, pdiff
    return False, 999, 1.0


def dedup_pages(
    pages: List[Path],
    hash_th: int = 6,
    verbose: bool = False,
    diff_width: int = 1920,
    pixel_diff_th: int = 5,
    dedup_diff_safe_th: float = 0.002,
    max_consecutive_dedup: int = 100,
    fps: float = 0.0,
    dedup_time_gap_exempt_s: float = 0.0,
) -> List[Path]:
    if len(pages) <= 1:
        return pages

    def _page_hash(p: Path) -> np.ndarray:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise RuntimeError(f"Cannot read image: {p}")
        img = cv2.GaussianBlur(img, (5, 5), 0)
        return phash_64(img)

    def _page_diff_img(p: Path) -> np.ndarray:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise RuntimeError(f"Cannot read image: {p}")
        h, w = img.shape[:2]
        if w != diff_width and w > 0:
            scale = diff_width / float(w)
            new_h = max(1, int(round(h * scale)))
            img = cv2.resize(img, (diff_width, new_h), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(img, (5, 5), 0)

    kept: List[Path] = [pages[0]]
    kept_hashes: List[np.ndarray] = [_page_hash(pages[0])]
    kept_diffs: List[np.ndarray] = [_page_diff_img(pages[0])]
    removed = 0
    consec_removes = 0

    for p in pages[1:]:
        cur_hash = _page_hash(p)
        cur_diff: Optional[np.ndarray] = None
        is_dup = False
        dup_ref: Optional[str] = None
        dup_ref_idx = -1
        dist = 999
        pixel_r = 1.0

        cur_seg = _parse_segment_id(p)
        for ki in range(len(kept) - 1, max(-1, len(kept) - 3), -1):
            if ki < 0:
                break
            if _parse_segment_id(kept[ki]) != cur_seg:
                continue
            dist = hamming(cur_hash, kept_hashes[ki])
            if dist < hash_th:
                if cur_diff is None:
                    cur_diff = _page_diff_img(p)
                pixel_r = _cursor_masked_diff(kept_diffs[ki], cur_diff, pixel_diff_th)
                if pixel_r < dedup_diff_safe_th:
                    is_dup = True
                    dup_ref = kept[ki].name
                    dup_ref_idx = ki
                    break

        if is_dup and dup_ref_idx >= 0:
            cur_cx = _parse_cursor_x(p)
            ref_cx = _parse_cursor_x(kept[dup_ref_idx])
            if cur_cx >= 0.0 and ref_cx >= 0.0 and ref_cx - cur_cx > 0.30:
                is_dup = False
                if verbose:
                    print(f"[dedup] cursor reset keep {p.name} (cur_cx={cur_cx:.3f} ref_cx={ref_cx:.3f} vs {kept[dup_ref_idx].name})")


        if is_dup and dup_ref_idx >= 0 and fps > 0 and dedup_time_gap_exempt_s > 0:
            cur_fi = _parse_frame_index(p)
            ref_fi = _parse_frame_index(kept[dup_ref_idx])
            if cur_fi >= 0 and ref_fi >= 0:
                dedup_gap_s = (cur_fi - ref_fi) / fps
                if dedup_gap_s >= dedup_time_gap_exempt_s:
                    is_dup = False
                    if verbose:
                        print(f"[dedup] time-gap keep {p.name} (gap={dedup_gap_s:.1f}s >= {dedup_time_gap_exempt_s}s vs {dup_ref})")

        if is_dup and consec_removes < max_consecutive_dedup:
            try:
                p.unlink()
            except OSError:
                pass
            removed += 1
            consec_removes += 1
            if verbose:
                print(f"[dedup] removed {p.name} (hamming={dist} diff={pixel_r:.4f} vs {dup_ref})")
        elif is_dup:
            # consec_removes >= max_consecutive_dedup: double-check against the
            # actual dup-reference (not just kept[-1]) to avoid force-keeping
            # true duplicates whose cursor ghost differs from kept[-1].
            if cur_diff is None:
                cur_diff = _page_diff_img(p)
            ref_idx = dup_ref_idx if dup_ref_idx >= 0 else len(kept) - 1
            masked_vs_ref = _cursor_masked_diff(kept_diffs[ref_idx], cur_diff, pixel_diff_th)
            if masked_vs_ref < dedup_diff_safe_th:
                cur_cx = _parse_cursor_x(p)
                ref_cx = _parse_cursor_x(kept[ref_idx])
                if cur_cx >= 0.0 and ref_cx >= 0.0 and ref_cx - cur_cx > 0.30:
                    kept.append(p)
                    kept_hashes.append(cur_hash)
                    kept_diffs.append(cur_diff)
                    consec_removes = 0
                    if verbose:
                        print(f"[dedup] force-kept {p.name} (cursor gap cur_cx={cur_cx:.3f} ref_cx={ref_cx:.3f})")
                else:
                    try:
                        p.unlink()
                    except OSError:
                        pass
                    removed += 1
                    consec_removes += 1
                    if verbose:
                        print(f"[dedup] removed {p.name} (consec-overflow diff={masked_vs_ref:.4f} vs {kept[ref_idx].name})")
            else:
                kept.append(p)
                kept_hashes.append(cur_hash)
                kept_diffs.append(cur_diff)
                consec_removes = 0
                if verbose:
                    print(f"[dedup] force-kept {p.name} (masked_diff={masked_vs_ref:.4f} vs {kept[ref_idx].name})")
        else:
            kept.append(p)
            kept_hashes.append(cur_hash)
            kept_diffs.append(cur_diff if cur_diff is not None else _page_diff_img(p))
            consec_removes = 0

    if verbose and removed > 0:
        print(f"[dedup] removed {removed} duplicates, {len(kept)} pages remain")

    return kept


def _compute_hash_from_bgr(roi_bgr: np.ndarray, band: IgnoreBand) -> np.ndarray:
    gray_h = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    gray_h = apply_ignore_band(gray_h, band)
    gray_h = cv2.GaussianBlur(gray_h, (5, 5), 0)
    return phash_64(gray_h)


def _save_page(
    roi_bgr: np.ndarray,
    out_dir: Path,
    page_num: int,
    frame_idx: int,
    enhance: str,
    cfg: ExtractConfig,
    cursor_x: float = -1.0,
    segment_id: int = 0,
) -> Path:
    if cfg.trim_enabled:
        roi_bgr = trim_to_notation(
            roi_bgr,
            cfg.trim_above_px,
            cfg.trim_below_px,
            pad=cfg.trim_pad,
            staff_top_hint=cfg.staff_y_in_roi,
        )

    out_img = enhance_for_print(roi_bgr, enhance)
    out_path = out_dir / f"page_{page_num:04d}_f{frame_idx:09d}_cx{cursor_x:.3f}_s{segment_id}.png"
    _safe_imwrite(out_path, out_img)
    return out_path


def _finalize_temporal_collect(
    collect_buf: List[np.ndarray],
    cfg: ExtractConfig,
    out_dir: Path,
    page_num: int,
    frame_idx: int,
    cursor_x: float = -1.0,
    segment_id: int = 0,
) -> Optional[Tuple[Path, np.ndarray, np.ndarray, np.ndarray]]:
    """Returns (out_path, new_hash, median_diff_img, median_roi_bgr) or None."""
    if len(collect_buf) >= 4:
        ref = collect_buf[0]
        drifts = [_coarse_drift(ref, f) for f in collect_buf]
        max_ok = _COLLECT_DRIFT_TH * 0.8
        clean = [f for f, d in zip(collect_buf, drifts) if d <= max_ok]
        if len(clean) >= 3:
            collect_buf = clean
    stack = np.stack(collect_buf, axis=0)
    median_img = np.median(stack, axis=0).astype(np.uint8)

    if not _is_valid_sheet_page(
        median_img,
        min_gray_mean=cfg.valid_page_min_gray_mean,
        min_gray_std=cfg.valid_page_min_gray_std,
        max_sat_mean=cfg.valid_page_max_sat_mean,
    ):
        return None

    if cfg.trim_enabled:
        median_img = trim_to_notation(
            median_img,
            cfg.trim_above_px,
            cfg.trim_below_px,
            pad=cfg.trim_pad,
            staff_top_hint=cfg.staff_y_in_roi,
        )

    if cfg.cursor.mode != "off":
        median_img = remove_cursor_inpaint(median_img, cfg.cursor)

    analysis_img = median_img
    if cfg.cursor.mode != "off" and cfg.cursor_remove == "temporal":
        analysis_img = whiten_cursor_for_analysis(median_img, cfg.cursor)
    new_hash = _compute_hash_from_bgr(analysis_img, cfg.ignore_band)
    median_diff_img = preprocess_for_diff(analysis_img, diff_width=cfg.diff_width, band=_NO_BAND)

    out_img = enhance_for_print(median_img, cfg.enhance)
    out_path = out_dir / f"page_{page_num:04d}_f{frame_idx:09d}_cx{cursor_x:.3f}_s{segment_id}.png"
    _safe_imwrite(out_path, out_img)
    return out_path, new_hash, median_diff_img, median_img


def _find_auto_crop(
    video_path: Path,
    search_y0: float,
    pad_top_mult: float,
    pad_bottom_mult: float,
) -> Optional[Tuple[CropRect, np.ndarray, int]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 1e-6:
            fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        dur_s = (total_frames / fps) if total_frames > 0 else 0.0

        base_secs = [0.0, 3.0, 7.0, 12.0, 20.0, 30.0]
        if dur_s > 0.0 and dur_s < base_secs[-1]:
            scale = dur_s / base_secs[-1]
            probe_secs = [s * scale for s in base_secs]
        else:
            probe_secs = base_secs

        dedup_secs: List[float] = []
        for s in probe_secs:
            if not dedup_secs or abs(s - dedup_secs[-1]) > 1e-3:
                dedup_secs.append(s)

        def _scan(search_start_y0: float) -> Optional[Tuple[CropRect, np.ndarray, int]]:
            for sec in dedup_secs:
                if total_frames > 0:
                    seek_idx = _clamp(int(round(sec * fps)), 0, max(0, total_frames - 1))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, float(seek_idx))

                ok, frame = cap.read()
                if not ok or frame is None:
                    continue

                result = auto_crop_staff_lines(
                    frame,
                    search_y0=search_start_y0,
                    pad_top_mult=pad_top_mult,
                    pad_bottom_mult=pad_bottom_mult,
                    full_width=True,
                )
                if result is not None:
                    crop_rect, staff_y_in_roi = result
                    return crop_rect, frame, staff_y_in_roi
            return None

        primary = _scan(search_y0)
        if primary is None:
            return None

        crop_rect, frame, staff_y_in_roi = primary
        frame_h = int(frame.shape[0]) if frame is not None else 0
        crop_h_ratio = (crop_rect.h / frame_h) if frame_h > 0 else 0.0
        if crop_h_ratio > 0.35:
            for try_y0 in [0.70, 0.75, 0.80]:
                if try_y0 <= search_y0:
                    continue
                refined = _scan(try_y0)
                if refined is not None:
                    refined_rect, refined_frame, refined_staff_y = refined
                    refined_ratio = refined_rect.h / frame_h if frame_h > 0 else 1.0
                    if refined_ratio <= 0.35:
                        return refined_rect, refined_frame, refined_staff_y
                    if refined_rect.h < crop_rect.h:
                        crop_rect, frame, staff_y_in_roi = refined_rect, refined_frame, refined_staff_y
                        crop_h_ratio = refined_ratio

        frame_h2 = int(frame.shape[0]) if frame is not None else 0
        if frame_h2 > 0 and crop_rect.h / frame_h2 > 0.35:
            max_h = int(frame_h2 * 0.35)
            new_y = crop_rect.y + crop_rect.h - max_h
            staff_y_in_roi = max(0, staff_y_in_roi - (new_y - crop_rect.y))
            crop_rect = CropRect(x=crop_rect.x, y=new_y, w=crop_rect.w, h=max_h)

        return crop_rect, frame, staff_y_in_roi
    finally:
        cap.release()


def extract_sheet_pages(
    video_path: Path,
    out_dir: Path,
    crop_rect: CropRect,
    cfg: ExtractConfig,
    verbose: bool = False,
) -> List[Path]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    try:
        return _extract_loop(cap, out_dir, crop_rect, cfg, verbose)
    finally:
        cap.release()


def _auto_detect_scrolling_mode(
    cap: cv2.VideoCapture,
    crop_rect: CropRect,
    cfg: ExtractConfig,
    sample_step: int,
    verbose: bool,
) -> bool:
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
    except Exception:
        pass

    prev_diff_img: Optional[np.ndarray] = None
    moving_samples = 0
    stable_samples = 0
    frame_idx = 0
    sampled = 0

    while sampled < cfg.scroll_prescan_samples:
        if frame_idx % sample_step != 0:
            if not cap.grab():
                break
            frame_idx += 1
            continue

        ok, frame = cap.read()
        if not ok or frame is None:
            break

        sampled += 1
        roi_raw = crop_roi(frame, crop_rect)
        if roi_raw.size == 0:
            break

        roi_for_analysis = _apply_ignore_band_bgr(roi_raw, cfg.ignore_band)
        if cfg.cursor.mode != "off":
            if cfg.cursor_remove in ("inpaint", "temporal"):
                roi_for_analysis = remove_cursor_inpaint(roi_for_analysis, cfg.cursor)

        diff_img = preprocess_for_diff(roi_for_analysis, diff_width=cfg.diff_width, band=_NO_BAND)
        if prev_diff_img is not None:
            r = diff_ratio(prev_diff_img, diff_img, pixel_threshold=cfg.pixel_diff_th)
            if r > cfg.scroll_motion_th:
                moving_samples += 1
            elif r < cfg.stable_th:
                stable_samples += 1
        prev_diff_img = diff_img
        frame_idx += 1

    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
    except Exception:
        pass

    labeled_samples = moving_samples + stable_samples
    moving_ratio = (moving_samples / labeled_samples) if labeled_samples > 0 else 0.0
    is_scrolling = labeled_samples > 0 and moving_ratio > cfg.scroll_auto_moving_ratio
    if verbose:
        print(
            "[scroll-auto]"
            f" samples={sampled} labeled={labeled_samples} moving={moving_samples}"
            f" stable={stable_samples} moving_ratio={moving_ratio:.2f} -> {'on' if is_scrolling else 'off'}"
        )
    return is_scrolling


def _measure_baseline_noise(
    cap: cv2.VideoCapture,
    crop_rect: CropRect,
    cfg: ExtractConfig,
    sample_step: int,
    verbose: bool,
) -> float:
    saved_pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    _band = IgnoreBand(top=0.0, bottom=0.0, left=0.0, right=0.0)
    prev_diff: Optional[np.ndarray] = None
    diffs: List[float] = []
    frame_idx = 0
    max_frames = sample_step * 42

    while frame_idx < max_frames and len(diffs) < 40:
        if frame_idx % sample_step != 0:
            if not cap.grab():
                break
            frame_idx += 1
            continue
        ok, frame = cap.read()
        if not ok:
            break

        roi_raw = crop_roi(frame, crop_rect)
        if roi_raw.size == 0:
            frame_idx += 1
            continue

        analysis = _apply_ignore_band_bgr(roi_raw, cfg.ignore_band)
        if cfg.cursor.mode != "off":
            analysis = remove_cursor_inpaint(analysis, cfg.cursor)
        diff_img = preprocess_for_diff(analysis, diff_width=cfg.diff_width, band=_band)

        if prev_diff is not None:
            r = diff_ratio(prev_diff, diff_img, pixel_threshold=cfg.pixel_diff_th)
            if r < 0.15:
                diffs.append(r)
        prev_diff = diff_img
        frame_idx += 1

    cap.set(cv2.CAP_PROP_POS_FRAMES, saved_pos)

    if len(diffs) < 5:
        return 0.0

    arr = np.array(sorted(diffs))
    p90 = float(np.percentile(arr, 90))
    if verbose:
        print(
            f"[baseline] n={len(diffs)} mean={arr.mean():.4f}"
            f" median={float(np.median(arr)):.4f} p90={p90:.4f}"
        )
    return p90


def _extract_loop(
    cap: cv2.VideoCapture,
    out_dir: Path,
    crop_rect: CropRect,
    cfg: ExtractConfig,
    verbose: bool,
) -> List[Path]:
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1e-6:
        fps = 30.0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    if verbose:
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        dur_s = total_frames / fps if total_frames > 0 else None
        if dur_s:
            print(f"[info] video={frame_w}x{frame_h} fps={fps:.3f} frames={total_frames} dur={dur_s:.1f}s")
        else:
            print(f"[info] video={frame_w}x{frame_h} fps={fps:.3f}")

    sample_step = max(1, int(round(fps * cfg.sample_interval)))
    if verbose:
        print(f"[info] sample_interval={cfg.sample_interval}s -> sample_step={sample_step} frames")

    scroll_mode = cfg.scroll_mode
    scrolling_mode = False
    if scroll_mode == "on":
        scrolling_mode = True
    elif scroll_mode == "auto":
        scrolling_mode = _auto_detect_scrolling_mode(cap, crop_rect, cfg, sample_step, verbose)
    if verbose:
        print(f"[info] scroll_mode={scroll_mode} -> {'on' if scrolling_mode else 'off'}")

    if scrolling_mode:
        raise RuntimeError(
            "Continuous scrolling sheet videos are not supported. "
            "Only page-flip style videos can be processed. "
            "(Use --scroll-mode off to force disable detection)"
        )

    baseline_noise = _measure_baseline_noise(cap, crop_rect, cfg, sample_step, verbose)
    if baseline_noise > cfg.motion_th * 0.8:
        adapted_motion_th = baseline_noise * 1.4
        adapted_stable_th = baseline_noise * 0.9
        if verbose:
            print(
                f"[adapt] baseline_noise={baseline_noise:.4f} > {cfg.motion_th * 0.8:.4f}"
                f" -> motion_th={adapted_motion_th:.4f} stable_th={adapted_stable_th:.4f}"
            )
    else:
        adapted_motion_th = cfg.motion_th
        adapted_stable_th = cfg.stable_th

    out_dir.mkdir(parents=True, exist_ok=True)

    pages: List[Path] = []
    prev_diff_img: Optional[np.ndarray] = None
    last_kept_hash: Optional[np.ndarray] = None
    last_kept_diff_img: Optional[np.ndarray] = None
    last_saved_frame_idx: int = -(10**9)
    recent_kept_buf: collections.deque[_KeptEntry] = collections.deque(maxlen=5)
    collect_ref_frame: Optional[np.ndarray] = None

    moving = False
    stable_ctr = 0
    confirm_pending = False
    confirm_hash: Optional[np.ndarray] = None
    confirm_frame_idx: int = -1
    confirm_roi: Optional[np.ndarray] = None
    motion_start_frame: int = -1

    collecting = False
    collect_buf: List[np.ndarray] = []
    collect_cursor_x: float = -1.0
    collect_start_frame_idx: int = -1
    collect_attempts: int = 0
    first_page_wide_collect = False
    need_first_valid_page = bool(cfg.capture_first)

    last_unsaved_roi: Optional[np.ndarray] = None
    last_unsaved_hash: Optional[np.ndarray] = None
    last_unsaved_frame_idx: int = -1
    last_unsaved_cursor_x: float = -1.0
    subtle_acc: float = 0.0
    subtle_consec: int = 0
    subtle_last_capture_frame: int = -(10**9)
    last_capture_attempt_frame: int = -(10**9)
    last_ma_subtle_hit_frame: int = -(10**9)
    recent_stable_window: List[bool] = []
    majority_stable_cooldown_until = 0
    last_observed_cx: float = -1.0
    cursor_high_watermark: float = -1.0
    had_reset_since_last_capture: bool = False
    page_segment_id: int = 0
    endgame_captures: int = 0

    cx_low_consecutive: int = 0
    frame_idx = 0
    processed = 0

    while True:
        if frame_idx % sample_step != 0:
            if not cap.grab():
                break
            frame_idx += 1
            continue

        ok, frame = cap.read()
        if not ok:
            break

        processed += 1

        roi_raw = crop_roi(frame, crop_rect)
        if roi_raw.size == 0:
            raise RuntimeError("Crop produced an empty ROI. Adjust the --crop values.")

        roi_for_output = roi_raw
        roi_analysis_area = _apply_ignore_band_bgr(roi_raw, cfg.ignore_band)

        if cfg.cursor.mode != "off":
            roi_analysis_area = remove_cursor_inpaint(roi_analysis_area, cfg.cursor)
            if cfg.cursor_remove == "inpaint":
                roi_for_output = remove_cursor_inpaint(roi_raw, cfg.cursor)

        diff_img = preprocess_for_diff(roi_analysis_area, diff_width=cfg.diff_width, band=_NO_BAND)
        cur_hash = _compute_hash_from_bgr(roi_analysis_area, _NO_BAND)

        if cfg.cursor.mode != "off":
            _track_cx, _track_cx_conf = detect_cursor_x(roi_raw, cfg.cursor.mode)
            if _track_cx >= 0.0 and _track_cx_conf > _CX_RESET_CONF:
                if _track_cx > cursor_high_watermark:
                    cursor_high_watermark = _track_cx
                # Hysteresis: count consecutive low-cx frames to suppress noise
                if _track_cx <= _CX_RESET_LOW:
                    cx_low_consecutive += 1
                else:
                    cx_low_consecutive = 0
                seen_motion_for_reset = motion_start_frame > last_saved_frame_idx
                # Accept cursor progression as alternative evidence for reset
                # (Oracle review: require hysteresis >= 2 consecutive low-cx frames)
                cursor_gap_ok = (
                    (frame_idx - last_saved_frame_idx) / fps >= cfg.min_gap_s
                    and cx_low_consecutive >= 2
                )
                if (
                    not had_reset_since_last_capture
                    and cursor_high_watermark >= _CX_RESET_HIGH
                    and _track_cx <= _CX_RESET_LOW
                    and (seen_motion_for_reset or cursor_gap_ok)
                ):
                    had_reset_since_last_capture = True
                    page_segment_id += 1
                    cx_low_consecutive = 0
                    if verbose:
                        t_sec = frame_idx / fps
                        tag = 'motion' if seen_motion_for_reset else 'cursor-gap'
                        print(f"  [cx-reset] t={t_sec:.1f}s cx={_track_cx:.3f} hwm={cursor_high_watermark:.3f} seg={page_segment_id} ({tag})")
                    cursor_high_watermark = _track_cx
            else:
                cx_low_consecutive = 0

        if prev_diff_img is None:
            prev_diff_img = diff_img
            if cfg.capture_first:
                if _use_temporal(cfg):
                    collecting = True
                    collect_cursor_x = detect_cursor_x(roi_raw, cfg.cursor.mode)[0]
                    collect_buf = [roi_for_output.copy()]
                    collect_start_frame_idx = frame_idx
                    collect_attempts = 1
                    first_page_wide_collect = True
                    if verbose:
                        print(f"[collect] first page (temporal) start f={frame_idx}")
                else:
                    if _is_valid_sheet_page(
                        roi_for_output,
                        min_gray_mean=cfg.valid_page_min_gray_mean,
                        min_gray_std=cfg.valid_page_min_gray_std,
                        max_sat_mean=cfg.valid_page_max_sat_mean,
                    ):
                        _cx, _cx_conf = detect_cursor_x(roi_raw, cfg.cursor.mode)
                        out_path = _save_page(roi_for_output, out_dir, len(pages) + 1, frame_idx, cfg.enhance, cfg, cursor_x=_cx, segment_id=page_segment_id)
                        pages.append(out_path)
                        subtle_acc = 0.0
                        subtle_consec = 0
                        need_first_valid_page = False
                        last_kept_hash = cur_hash
                        last_kept_diff_img = diff_img
                        last_saved_frame_idx = frame_idx
                        collect_ref_frame = roi_for_output.copy()
                        recent_kept_buf.append((cur_hash, diff_img, roi_for_output.copy(), page_segment_id))
                        if verbose:
                            print(f"[save] {out_path.name} (first)")
                    elif verbose:
                        reason = _sheet_page_reject_reason(
                            roi_for_output,
                            min_gray_mean=cfg.valid_page_min_gray_mean,
                            min_gray_std=cfg.valid_page_min_gray_std,
                            max_sat_mean=cfg.valid_page_max_sat_mean,
                        )
                        print(f"[skip] rejected: {reason}")

            frame_idx += 1
            continue

        r = diff_ratio(prev_diff_img, diff_img, pixel_threshold=cfg.pixel_diff_th)
        prev_diff_img = diff_img

        if last_kept_hash is not None and r < adapted_stable_th and hamming(cur_hash, last_kept_hash) >= cfg.hash_th:
            if _is_valid_sheet_page(
                roi_for_output,
                min_gray_mean=cfg.valid_page_min_gray_mean,
                min_gray_std=cfg.valid_page_min_gray_std,
                max_sat_mean=cfg.valid_page_max_sat_mean,
            ):
                last_unsaved_roi = roi_for_output.copy()
                last_unsaved_hash = cur_hash
                last_unsaved_frame_idx = frame_idx
                last_unsaved_cursor_x = detect_cursor_x(roi_raw, cfg.cursor.mode)[0]

        # First page fallback: if still no page after timeout, interrupt collection
        if need_first_valid_page and frame_idx / fps >= _FIRST_PAGE_TIMEOUT_S:
            if collecting:
                collecting = False
                collect_buf = []
                if verbose:
                    print(f"  [first-page-timeout] t={frame_idx / fps:.1f}s -> interrupting collection")
            if _is_valid_sheet_page(
                roi_for_output,
                min_gray_mean=cfg.valid_page_min_gray_mean,
                min_gray_std=cfg.valid_page_min_gray_std,
                max_sat_mean=cfg.valid_page_max_sat_mean,
            ):
                first_valid_output = roi_for_output
                if _use_temporal(cfg) and cfg.cursor.mode != "off":
                    first_valid_output = remove_cursor_inpaint(roi_for_output, cfg.cursor)
                _cx, _cx_conf = detect_cursor_x(roi_raw, cfg.cursor.mode)
                out_path = _save_page(first_valid_output, out_dir, len(pages) + 1, frame_idx, cfg.enhance, cfg, cursor_x=_cx, segment_id=page_segment_id)
                pages.append(out_path)
                subtle_acc = 0.0
                subtle_consec = 0
                need_first_valid_page = False
                last_kept_hash = cur_hash
                last_kept_diff_img = diff_img
                last_saved_frame_idx = frame_idx
                collect_ref_frame = roi_for_output.copy()
                recent_kept_buf.append((cur_hash, diff_img, roi_for_output.copy(), page_segment_id))
                if verbose:
                    print(f"[save] {out_path.name} (first-timeout)")
        elif need_first_valid_page and not collecting:
            if _is_valid_sheet_page(
                roi_for_output,
                min_gray_mean=cfg.valid_page_min_gray_mean,
                min_gray_std=cfg.valid_page_min_gray_std,
                max_sat_mean=cfg.valid_page_max_sat_mean,
            ):
                first_valid_output = roi_for_output
                if _use_temporal(cfg) and cfg.cursor.mode != "off":
                    first_valid_output = remove_cursor_inpaint(roi_for_output, cfg.cursor)

                _cx, _cx_conf = detect_cursor_x(roi_raw, cfg.cursor.mode)
                out_path = _save_page(first_valid_output, out_dir, len(pages) + 1, frame_idx, cfg.enhance, cfg, cursor_x=_cx, segment_id=page_segment_id)
                pages.append(out_path)
                subtle_acc = 0.0
                subtle_consec = 0
                need_first_valid_page = False
                last_kept_hash = cur_hash
                last_kept_diff_img = diff_img
                last_saved_frame_idx = frame_idx
                collect_ref_frame = roi_for_output.copy()
                recent_kept_buf.append((cur_hash, diff_img, roi_for_output.copy(), page_segment_id))
                if verbose:
                    print(f"[save] {out_path.name} (first-valid)")
            elif verbose:
                reason = _sheet_page_reject_reason(
                    roi_for_output,
                    min_gray_mean=cfg.valid_page_min_gray_mean,
                    min_gray_std=cfg.valid_page_min_gray_std,
                    max_sat_mean=cfg.valid_page_max_sat_mean,
                )
                print(f"[skip] rejected: {reason}")

            frame_idx += 1
            continue

        if collecting:
            # Keep cursor tracking current during collection (prevents stale last_observed_cx)
            if cfg.cursor.mode != "off" and _track_cx >= 0.0 and _track_cx_conf > _CX_RESET_CONF:
                last_observed_cx = _track_cx
            collect_attempts += 1
            cur_collect_max_attempts = cfg.temporal_frames * (10 if first_page_wide_collect else 5)
            timed_out = collect_attempts >= cur_collect_max_attempts

            if r > adapted_motion_th and not timed_out and not first_page_wide_collect:
                if len(collect_buf) >= 3:
                    finalized = _finalize_temporal_collect(
                        collect_buf, cfg, out_dir, len(pages) + 1, frame_idx,
                        cursor_x=collect_cursor_x, segment_id=page_segment_id,
                    )
                    if finalized is not None:
                        out_path, new_hash, new_median_diff, new_median_roi = finalized
                        dup, dup_dist, dup_pdiff = _is_dup_of_recent_kept(
                            new_hash, new_median_diff, recent_kept_buf, cfg,
                            current_segment_id=page_segment_id,
                            new_roi=new_median_roi,
                        )
                        if dup and cfg.dedup_time_gap_exempt_s > 0:
                            dup_gap_s = (frame_idx - last_saved_frame_idx) / fps
                            if dup_gap_s >= cfg.dedup_time_gap_exempt_s:
                                dup = False
                                if verbose:
                                    print(f"  [time-gap-keep] t={frame_idx / fps:.1f}s gap={dup_gap_s:.1f}s >= {cfg.dedup_time_gap_exempt_s}s -> keeping (dist={dup_dist} pdiff={dup_pdiff:.4f})")
                        if dup:
                            out_path.unlink(missing_ok=True)
                            if verbose:
                                print(f"  [partial-skip] t={frame_idx / fps:.1f}s dist={dup_dist} pdiff={dup_pdiff:.4f} -> dup of recent saved")
                            last_capture_attempt_frame = frame_idx
                        else:
                            pages.append(out_path)
                            subtle_acc = 0.0
                            subtle_consec = 0
                            if need_first_valid_page:
                                need_first_valid_page = False
                            last_kept_hash = new_hash
                            last_kept_diff_img = new_median_diff
                            last_saved_frame_idx = frame_idx
                            collect_ref_frame = roi_for_output.copy()
                            recent_kept_buf.append((new_hash, new_median_diff, new_median_roi, page_segment_id))
                            if had_reset_since_last_capture:
                                had_reset_since_last_capture = False
                                cursor_high_watermark = -1.0
                            if verbose:
                                dur = (frame_idx - collect_start_frame_idx) / fps if collect_start_frame_idx >= 0 else 0.0
                                print(f"[save] {out_path.name} (temporal_partial n={len(collect_buf)} span={dur:.2f}s dist={dup_dist} pdiff={dup_pdiff:.4f})")
                    elif verbose:
                        print(f"  [collect-cancel] t={frame_idx / fps:.1f}s buf={len(collect_buf)} -> rejected by validation")
                elif verbose:
                    print(f"  [collect-cancel] t={frame_idx / fps:.1f}s buf={len(collect_buf)} < 3 -> discarded")
                collecting = False
                collect_buf = []
                collect_cursor_x = -1.0
                collect_attempts = 0
                first_page_wide_collect = False
            else:
                collect_drift_stop = False
                if r < adapted_stable_th and len(collect_buf) >= 1:
                    drift = _coarse_drift(collect_buf[0], roi_for_output)
                    if drift < _COLLECT_DRIFT_TH:
                        collect_buf.append(roi_for_output.copy())
                    else:
                        collect_drift_stop = True
                        if verbose:
                            t_sec = frame_idx / fps
                            print(f"  [collect-drift] t={t_sec:.1f}s drift={drift:.4f} buf={len(collect_buf)} -> early finalize")
                elif r < adapted_stable_th:
                    collect_buf.append(roi_for_output.copy())

                if collect_drift_stop or len(collect_buf) >= cfg.temporal_frames or timed_out:
                    if len(collect_buf) >= 1:
                        finalized = _finalize_temporal_collect(
                            collect_buf, cfg, out_dir, len(pages) + 1, frame_idx,
                            cursor_x=collect_cursor_x, segment_id=page_segment_id,
                        )
                        if finalized is not None:
                            out_path, new_hash, new_median_diff, new_median_roi = finalized
                            dup, dup_dist, dup_pdiff = _is_dup_of_recent_kept(
                                new_hash, new_median_diff, recent_kept_buf, cfg,
                                current_segment_id=page_segment_id,
                                new_roi=new_median_roi,
                            )
                            if dup and cfg.dedup_time_gap_exempt_s > 0:
                                dup_gap_s = (frame_idx - last_saved_frame_idx) / fps
                                if dup_gap_s >= cfg.dedup_time_gap_exempt_s:
                                    dup = False
                                    if verbose:
                                        print(f"  [time-gap-keep] t={frame_idx / fps:.1f}s gap={dup_gap_s:.1f}s >= {cfg.dedup_time_gap_exempt_s}s -> keeping (dist={dup_dist} pdiff={dup_pdiff:.4f})")
                            if dup:
                                out_path.unlink(missing_ok=True)
                                if verbose:
                                    dur = (frame_idx - collect_start_frame_idx) / fps if collect_start_frame_idx >= 0 else 0.0
                                    tag = "temporal_median" if not timed_out else "temporal_timeout"
                                    print(f"  [inline-dedup] {out_path.name} ({tag} n={len(collect_buf)} span={dur:.2f}s dist={dup_dist} pdiff={dup_pdiff:.4f})")
                                last_capture_attempt_frame = frame_idx
                            else:
                                pages.append(out_path)
                                subtle_acc = 0.0
                                subtle_consec = 0
                                if need_first_valid_page:
                                    need_first_valid_page = False
                                last_kept_hash = new_hash
                                last_kept_diff_img = new_median_diff
                                last_saved_frame_idx = frame_idx
                                collect_ref_frame = roi_for_output.copy()
                                recent_kept_buf.append((new_hash, new_median_diff, new_median_roi, page_segment_id))
                                if had_reset_since_last_capture:
                                    had_reset_since_last_capture = False
                                    cursor_high_watermark = -1.0

                                if verbose:
                                    dur = (frame_idx - collect_start_frame_idx) / fps if collect_start_frame_idx >= 0 else 0.0
                                    tag = "temporal_median" if not timed_out else "temporal_timeout"
                                    print(f"[save] {out_path.name} ({tag} n={len(collect_buf)} span={dur:.2f}s dist={dup_dist} pdiff={dup_pdiff:.4f})")
                        elif verbose:
                            print(f"[skip] rejected by validation (buf={len(collect_buf)})")
                    else:
                        if verbose:
                            print(f"[warn] temporal collect empty after {collect_attempts} attempts, skipping")

                    collecting = False
                    collect_buf = []
                    collect_cursor_x = -1.0
                    collect_start_frame_idx = -1
                    collect_attempts = 0
                    first_page_wide_collect = False

                frame_idx += 1
                continue

        if confirm_pending:
            # Keep cursor tracking current during confirm phase
            if cfg.cursor.mode != "off" and _track_cx >= 0.0 and _track_cx_conf > _CX_RESET_CONF:
                last_observed_cx = _track_cx
            confirmed_dist = hamming(cur_hash, last_kept_hash) if last_kept_hash is not None else 999
            hash_consistent = hamming(cur_hash, confirm_hash) < cfg.hash_th if confirm_hash is not None else True
            still_stable = r < adapted_stable_th

            if still_stable and confirmed_dist >= cfg.hash_th and hash_consistent:
                if _use_temporal(cfg):
                    collecting = True
                    collect_cursor_x = detect_cursor_x(roi_raw, cfg.cursor.mode)[0]
                    collect_buf = [confirm_roi.copy() if confirm_roi is not None else roi_for_output.copy()]
                    collect_start_frame_idx = confirm_frame_idx
                    collect_attempts = 1
                    first_page_wide_collect = False
                else:
                    if _is_valid_sheet_page(
                        roi_for_output,
                        min_gray_mean=cfg.valid_page_min_gray_mean,
                        min_gray_std=cfg.valid_page_min_gray_std,
                        max_sat_mean=cfg.valid_page_max_sat_mean,
                    ):
                        _cx, _cx_conf = detect_cursor_x(roi_raw, cfg.cursor.mode)
                        out_path = _save_page(roi_for_output, out_dir, len(pages) + 1, frame_idx, cfg.enhance, cfg, cursor_x=_cx, segment_id=page_segment_id)
                        pages.append(out_path)
                        subtle_acc = 0.0
                        subtle_consec = 0
                        if need_first_valid_page:
                            need_first_valid_page = False
                        last_kept_hash = cur_hash
                        last_kept_diff_img = diff_img
                        last_saved_frame_idx = frame_idx
                        collect_ref_frame = roi_for_output.copy()
                        recent_kept_buf.append((cur_hash, diff_img, roi_for_output.copy(), page_segment_id))
                        if verbose:
                            print(f"[save] {out_path.name} (confirmed r={r:.4f} dist={confirmed_dist} gap={(frame_idx - last_saved_frame_idx) / fps:.2f}s)")
                    elif verbose:
                        reason = _sheet_page_reject_reason(
                            roi_for_output,
                            min_gray_mean=cfg.valid_page_min_gray_mean,
                            min_gray_std=cfg.valid_page_min_gray_std,
                            max_sat_mean=cfg.valid_page_max_sat_mean,
                        )
                        print(f"[skip] rejected: {reason}")
            elif verbose and not still_stable:
                print(f"[confirm-cancel] motion resumed r={r:.4f}, discarding candidate")

            confirm_pending = False
            confirm_hash = None
            confirm_roi = None
            moving = False
            stable_ctr = 0
            frame_idx += 1
            continue

        if not moving:
            if r > adapted_motion_th:
                moving = True
                stable_ctr = 0
                recent_stable_window = []
                motion_start_frame = frame_idx
        else:
            is_stable_frame = r < adapted_stable_th
            if is_stable_frame:
                stable_ctr += 1
            else:
                stable_ctr = 0

            recent_stable_window.append(is_stable_frame)
            window_size = cfg.stable_frames * 3
            if len(recent_stable_window) > window_size:
                recent_stable_window = recent_stable_window[-window_size:]
            window_stable_count = sum(recent_stable_window)
            majority_stable = (
                window_stable_count >= cfg.stable_frames
                and len(recent_stable_window) >= cfg.stable_frames * 2
            )

            if stable_ctr >= cfg.stable_frames or (
                majority_stable and frame_idx >= majority_stable_cooldown_until
            ):
                dist = hamming(cur_hash, last_kept_hash) if last_kept_hash is not None else 999
                gap_s = (frame_idx - last_saved_frame_idx) / fps
                half_hash_th = max(1, cfg.hash_th // 2)
                cross_diff = diff_ratio(last_kept_diff_img, diff_img, pixel_threshold=cfg.pixel_diff_th) if last_kept_diff_img is not None else 0.0
                relaxed_ok = dist >= half_hash_th and cross_diff >= cfg.motion_th
                if verbose:
                    t_sec = frame_idx / fps
                    print(f"  [stable-check] t={t_sec:.1f}s f={frame_idx} dist={dist} half_th={half_hash_th} cross_diff={cross_diff:.4f} relaxed_ok={relaxed_ok} gap={gap_s:.2f}s")
                if gap_s >= cfg.min_gap_s:
                    gate_suppressed = False
                    if last_kept_diff_img is not None and dist < half_hash_th:
                        cm_diff = _cursor_masked_diff(last_kept_diff_img, diff_img, cfg.dedup_pixel_diff_th)
                        if cm_diff < cfg.dedup_diff_safe_th:
                            gate_suppressed = True
                            if collect_ref_frame is not None:
                                ma_diff, _ = _measure_area_diff(roi_for_output, collect_ref_frame, cursor_cfg=cfg.cursor)
                                if ma_diff >= _MEAS_DIFF_TH:
                                    gate_suppressed = False
                            if verbose and gate_suppressed:
                                t_sec = frame_idx / fps
                                print(f"  [gate-suppress] t={t_sec:.1f}s dist={dist} cm_diff={cm_diff:.4f} < {cfg.dedup_diff_safe_th}")
                    if not gate_suppressed:
                        if _use_temporal(cfg):
                            collecting = True
                            collect_cursor_x = detect_cursor_x(roi_raw, cfg.cursor.mode)[0]
                            collect_buf = [roi_for_output.copy()]
                            collect_start_frame_idx = frame_idx
                            collect_attempts = 1
                            first_page_wide_collect = False
                        else:
                            confirm_pending = True
                            confirm_hash = cur_hash
                            confirm_frame_idx = frame_idx
                            confirm_roi = roi_for_output.copy()
                            if verbose:
                                tag = "relaxed" if dist < cfg.hash_th else ""
                                print(f"[confirm-pending] dist={dist} gap={gap_s:.2f}s cross_diff={cross_diff:.4f} {tag}")
                        if majority_stable:
                            majority_stable_cooldown_until = frame_idx + int(cfg.min_gap_s * fps * 2)
                    moving = False
                    stable_ctr = 0
                elif dist < half_hash_th:
                    if verbose:
                        t_sec = frame_idx / fps
                        print(f"  [reset-idle] t={t_sec:.1f}s f={frame_idx} dist={dist} < half_th={half_hash_th}")
                    moving = False
                    stable_ctr = 0
                else:
                    # half_hash_th <= dist < hash_th: cursor X reset = new page despite similar hash
                    if cfg.cursor.mode != "off" and gap_s >= cfg.min_gap_s:
                        _cx_m, _cx_m_conf = detect_cursor_x(roi_raw, cfg.cursor.mode)
                        if _cx_m >= 0.0 and _cx_m_conf > 0.3:
                            cx_reset_m = last_observed_cx >= 0.40 and last_observed_cx - _cx_m > 0.30
                            prev_cx_m = last_observed_cx
                            last_observed_cx = _cx_m
                            if cx_reset_m:
                                if verbose:
                                    t_sec = frame_idx / fps
                                    print(
                                        f"  [cx-reset-moving] t={t_sec:.1f}s cx={prev_cx_m:.3f}->{_cx_m:.3f} "
                                        f"conf={_cx_m_conf:.2f} dist={dist} gap={gap_s:.2f}s"
                                    )
                                if _use_temporal(cfg):
                                    collecting = True
                                    collect_cursor_x = _cx_m
                                    collect_buf = [roi_for_output.copy()]
                                    collect_start_frame_idx = frame_idx
                                    collect_attempts = 1
                                    first_page_wide_collect = False
                                else:
                                    if _is_valid_sheet_page(
                                        roi_for_output,
                                        min_gray_mean=cfg.valid_page_min_gray_mean,
                                        min_gray_std=cfg.valid_page_min_gray_std,
                                        max_sat_mean=cfg.valid_page_max_sat_mean,
                                    ):
                                        out_path = _save_page(
                                            roi_for_output, out_dir, len(pages) + 1,
                                            frame_idx, cfg.enhance, cfg, cursor_x=_cx_m,
                                            segment_id=page_segment_id,
                                        )
                                        pages.append(out_path)
                                        subtle_acc = 0.0
                                        subtle_consec = 0
                                        last_kept_hash = cur_hash
                                        last_kept_diff_img = diff_img
                                        last_saved_frame_idx = frame_idx
                                        collect_ref_frame = roi_for_output.copy()
                                        recent_kept_buf.append((cur_hash, diff_img, roi_for_output.copy(), page_segment_id))
                                moving = False
                                stable_ctr = 0
                            else:
                                if verbose:
                                    t_sec = frame_idx / fps
                                    print(
                                        f"  [unstick-idle] t={t_sec:.1f}s dist={dist} "
                                        f"cx={prev_cx_m:.3f}->{_cx_m:.3f} no reset -> idle"
                                    )
                                moving = False
                                stable_ctr = 0
                    else:
                        if verbose:
                            t_sec = frame_idx / fps
                            print(f"  [unstick-idle] t={t_sec:.1f}s dist={dist} (no cx check) -> idle")
                        moving = False
                        stable_ctr = 0

        seen_motion_since_save = motion_start_frame > last_saved_frame_idx
        if not moving and not collecting and not confirm_pending and last_kept_hash is not None:
            dist = hamming(cur_hash, last_kept_hash)
            gap_s = (frame_idx - last_saved_frame_idx) / fps
            hash_jump = dist >= 2 * cfg.hash_th
            cross_diff_fb = diff_ratio(last_kept_diff_img, diff_img, pixel_threshold=cfg.pixel_diff_th) if last_kept_diff_img is not None else 0.0
            relaxed_fb = dist >= max(1, cfg.hash_th // 2) and cross_diff_fb >= cfg.motion_th
            if verbose and dist >= max(1, cfg.hash_th // 2):
                t_sec = frame_idx / fps
                print(f"  [fallback-check] t={t_sec:.1f}s f={frame_idx} dist={dist} cross_diff_fb={cross_diff_fb:.4f} relaxed_fb={relaxed_fb} gap={gap_s:.2f}s seen_motion={seen_motion_since_save}")
            strong_evidence = dist >= cfg.hash_th and cross_diff_fb >= cfg.motion_th
            coarse_fb = _coarse_drift(roi_for_output, collect_ref_frame) if collect_ref_frame is not None else 1.0
            gate_suppressed_fb = coarse_fb < _COLLECT_DRIFT_TH * 0.5
            if not gate_suppressed_fb and last_kept_diff_img is not None and not hash_jump:
                cm_diff_fb = _cursor_masked_diff(last_kept_diff_img, diff_img, cfg.dedup_pixel_diff_th)
                if cm_diff_fb < cfg.dedup_diff_safe_th:
                    gate_suppressed_fb = True
            if gate_suppressed_fb and collect_ref_frame is not None:
                ma_diff_fb, _ = _measure_area_diff(roi_for_output, collect_ref_frame, cursor_cfg=cfg.cursor)
                if ma_diff_fb >= _MEAS_DIFF_TH:
                    gate_suppressed_fb = False
            if verbose and gate_suppressed_fb and gap_s >= 8.0:
                t_sec = frame_idx / fps
                print(f"  [gate-suppress-fb] t={t_sec:.1f}s dist={dist} coarse={coarse_fb:.4f}")
            if not gate_suppressed_fb and (dist >= cfg.hash_th or relaxed_fb) and r < adapted_stable_th and gap_s >= cfg.min_gap_s and (seen_motion_since_save or hash_jump or strong_evidence):
                if _use_temporal(cfg):
                    collecting = True
                    collect_cursor_x = detect_cursor_x(roi_raw, cfg.cursor.mode)[0]
                    collect_buf = [roi_for_output.copy()]
                    collect_start_frame_idx = frame_idx
                    collect_attempts = 1
                    first_page_wide_collect = False
                else:
                    if _is_valid_sheet_page(
                        roi_for_output,
                        min_gray_mean=cfg.valid_page_min_gray_mean,
                        min_gray_std=cfg.valid_page_min_gray_std,
                        max_sat_mean=cfg.valid_page_max_sat_mean,
                    ):
                        _cx, _cx_conf = detect_cursor_x(roi_raw, cfg.cursor.mode)
                        out_path = _save_page(roi_for_output, out_dir, len(pages) + 1, frame_idx, cfg.enhance, cfg, cursor_x=_cx, segment_id=page_segment_id)
                        pages.append(out_path)
                        subtle_acc = 0.0
                        subtle_consec = 0
                        if need_first_valid_page:
                            need_first_valid_page = False
                        last_kept_hash = cur_hash
                        last_kept_diff_img = diff_img
                        last_saved_frame_idx = frame_idx
                        collect_ref_frame = roi_for_output.copy()
                        recent_kept_buf.append((cur_hash, diff_img, roi_for_output.copy(), page_segment_id))
                        if verbose:
                            print(f"[save] page_{len(pages):04d} (fallback r={r:.4f} dist={dist} gap={gap_s:.2f}s)")
                    elif verbose:
                        reason = _sheet_page_reject_reason(
                            roi_for_output,
                            min_gray_mean=cfg.valid_page_min_gray_mean,
                            min_gray_std=cfg.valid_page_min_gray_std,
                            max_sat_mean=cfg.valid_page_max_sat_mean,
                        )
                        print(f"[skip] rejected: {reason}")

        if (
            not moving
            and not collecting
            and not confirm_pending
            and cfg.cursor.mode != "off"
            and r < adapted_stable_th
            and last_kept_hash is not None
        ):
            cur_cx, cur_cx_conf = detect_cursor_x(roi_raw, cfg.cursor.mode)
            if cur_cx >= 0.0 and cur_cx_conf > 0.3:
                prev_cx_for_log = last_observed_cx
                cx_reset = last_observed_cx >= 0.40 and last_observed_cx - cur_cx > 0.30
                last_observed_cx = cur_cx
                gap_s_cx = (frame_idx - last_saved_frame_idx) / fps
                if cx_reset and gap_s_cx >= cfg.min_gap_s:
                    if not had_reset_since_last_capture:
                        had_reset_since_last_capture = True
                        page_segment_id += 1
                        cursor_high_watermark = cur_cx
                    if verbose:
                        t_sec = frame_idx / fps
                        print(f"[cx-reset] t={t_sec:.1f}s cx={prev_cx_for_log:.3f}->{cur_cx:.3f} conf={cur_cx_conf:.2f} gap={gap_s_cx:.2f}s")
                    if _use_temporal(cfg):
                        collecting = True
                        collect_cursor_x = cur_cx
                        collect_buf = [roi_for_output.copy()]
                        collect_start_frame_idx = frame_idx
                        collect_attempts = 1
                        first_page_wide_collect = False
                    else:
                        if _is_valid_sheet_page(
                            roi_for_output,
                            min_gray_mean=cfg.valid_page_min_gray_mean,
                            min_gray_std=cfg.valid_page_min_gray_std,
                            max_sat_mean=cfg.valid_page_max_sat_mean,
                        ):
                            out_path = _save_page(roi_for_output, out_dir, len(pages) + 1, frame_idx, cfg.enhance, cfg, cursor_x=cur_cx, segment_id=page_segment_id)
                            pages.append(out_path)
                            subtle_acc = 0.0
                            subtle_consec = 0
                            last_kept_hash = cur_hash
                            last_kept_diff_img = diff_img
                            last_saved_frame_idx = frame_idx
                            collect_ref_frame = roi_for_output.copy()
                            recent_kept_buf.append((cur_hash, diff_img, roi_for_output.copy(), page_segment_id))
            elif cur_cx >= 0.0:
                last_observed_cx = cur_cx

        if (
            not moving
            and not collecting
            and not confirm_pending
            and last_kept_hash is not None
            and cfg.deadline_gap_s > 0
        ):
            deadline_gap = (frame_idx - last_saved_frame_idx) / fps
            deadline_dist = hamming(cur_hash, last_kept_hash)
            deadline_hash_ok = deadline_dist >= max(1, cfg.hash_th // 4)
            # Measure area diff as alternative trigger when hash distance is too low
            # (e.g. rest sections with near-identical pages)
            if not deadline_hash_ok and collect_ref_frame is not None:
                ma_diff_d, ma_conf_d = _measure_area_diff(
                    roi_for_output, collect_ref_frame, cursor_cfg=cfg.cursor,
                )
                if ma_conf_d and ma_diff_d >= _MEAS_DIFF_TH:
                    deadline_hash_ok = True
                    if verbose:
                        print(f"  [deadline-ma] t={frame_idx / fps:.1f}s ma_diff={ma_diff_d:.4f} -> measure area triggered")
            if deadline_gap >= cfg.deadline_gap_s and deadline_hash_ok and r < adapted_stable_th:
                if verbose:
                    t_sec = frame_idx / fps
                    print(f"[deadline] t={t_sec:.1f}s gap={deadline_gap:.2f}s dist={deadline_dist} -> forced capture")
                if _use_temporal(cfg):
                    collecting = True
                    collect_cursor_x = detect_cursor_x(roi_raw, cfg.cursor.mode)[0]
                    collect_buf = [roi_for_output.copy()]
                    collect_start_frame_idx = frame_idx
                    collect_attempts = 1
                    first_page_wide_collect = False
                else:
                    if _is_valid_sheet_page(
                        roi_for_output,
                        min_gray_mean=cfg.valid_page_min_gray_mean,
                        min_gray_std=cfg.valid_page_min_gray_std,
                        max_sat_mean=cfg.valid_page_max_sat_mean,
                    ):
                        _cx_d, _ = detect_cursor_x(roi_raw, cfg.cursor.mode)
                        out_path = _save_page(roi_for_output, out_dir, len(pages) + 1, frame_idx, cfg.enhance, cfg, cursor_x=_cx_d, segment_id=page_segment_id)
                        pages.append(out_path)
                        subtle_acc = 0.0
                        subtle_consec = 0
                        last_kept_hash = cur_hash
                        last_kept_diff_img = diff_img
                        last_saved_frame_idx = frame_idx
                        collect_ref_frame = roi_for_output.copy()
                        recent_kept_buf.append((cur_hash, diff_img, roi_for_output.copy(), page_segment_id))


        # ---- Endgame mode: aggressive capture near end of video ----
        if (
            total_frames > 0
            and not moving
            and not collecting
            and not confirm_pending
            and r < adapted_stable_th
            and endgame_captures < _ENDGAME_MAX_CAPTURES
        ):
            remaining_s = (total_frames - frame_idx) / fps
            if remaining_s <= _ENDGAME_WINDOW_S:
                eg_gap = (frame_idx - last_saved_frame_idx) / fps
                if eg_gap >= _ENDGAME_STALE_S and eg_gap >= cfg.min_gap_s:
                    eg_hash_ok = False
                    eg_dist = 0
                    if last_kept_hash is not None:
                        eg_dist = hamming(cur_hash, last_kept_hash)
                        eg_hash_ok = eg_dist >= max(1, cfg.hash_th // 2)
                    eg_ma_ok = False
                    if not eg_hash_ok and collect_ref_frame is not None:
                        eg_ma_diff, eg_ma_conf = _measure_area_diff(
                            roi_for_output, collect_ref_frame, cursor_cfg=cfg.cursor,
                        )
                        eg_ma_ok = eg_ma_conf and eg_ma_diff >= _MEAS_DIFF_TH
                    if eg_hash_ok or eg_ma_ok:
                        if verbose:
                            print(f"[endgame] t={frame_idx / fps:.1f}s remaining={remaining_s:.1f}s gap={eg_gap:.2f}s dist={eg_dist} -> forced capture")
                        if _use_temporal(cfg):
                            collecting = True
                            collect_cursor_x = detect_cursor_x(roi_raw, cfg.cursor.mode)[0]
                            collect_buf = [roi_for_output.copy()]
                            collect_start_frame_idx = frame_idx
                            collect_attempts = 1
                            first_page_wide_collect = False
                        else:
                            if _is_valid_sheet_page(
                                roi_for_output,
                                min_gray_mean=cfg.valid_page_min_gray_mean,
                                min_gray_std=cfg.valid_page_min_gray_std,
                                max_sat_mean=cfg.valid_page_max_sat_mean,
                            ):
                                _cx_eg, _ = detect_cursor_x(roi_raw, cfg.cursor.mode)
                                out_path = _save_page(roi_for_output, out_dir, len(pages) + 1, frame_idx, cfg.enhance, cfg, cursor_x=_cx_eg, segment_id=page_segment_id)
                                pages.append(out_path)
                                subtle_acc = 0.0
                                subtle_consec = 0
                                last_kept_hash = cur_hash
                                last_kept_diff_img = diff_img
                                last_saved_frame_idx = frame_idx
                                collect_ref_frame = roi_for_output.copy()
                                recent_kept_buf.append((cur_hash, diff_img, roi_for_output.copy(), page_segment_id))
                        endgame_captures += 1

        if (
            not moving
            and not collecting
            and not confirm_pending
            and collect_ref_frame is not None
            and r < adapted_stable_th
        ):
            ma_gap_s = (frame_idx - last_saved_frame_idx) / fps
            if ma_gap_s >= cfg.min_gap_s:
                ma_periodic, _ = _measure_area_diff(roi_for_output, collect_ref_frame, cursor_cfg=cfg.cursor)
                if ma_periodic >= _MEAS_DIFF_TH:
                    if verbose:
                        t_sec = frame_idx / fps
                        print(f"[meas-area] t={t_sec:.1f}s ma_diff={ma_periodic:.4f} gap={ma_gap_s:.2f}s -> page change detected")
                    if _use_temporal(cfg):
                        collecting = True
                        collect_cursor_x = detect_cursor_x(roi_raw, cfg.cursor.mode)[0]
                        collect_buf = [roi_for_output.copy()]
                        collect_start_frame_idx = frame_idx
                        collect_attempts = 1
                        first_page_wide_collect = False
                    else:
                        if _is_valid_sheet_page(
                            roi_for_output,
                            min_gray_mean=cfg.valid_page_min_gray_mean,
                            min_gray_std=cfg.valid_page_min_gray_std,
                            max_sat_mean=cfg.valid_page_max_sat_mean,
                        ):
                            _cx_ma, _ = detect_cursor_x(roi_raw, cfg.cursor.mode)
                            out_path = _save_page(roi_for_output, out_dir, len(pages) + 1, frame_idx, cfg.enhance, cfg, cursor_x=_cx_ma, segment_id=page_segment_id)
                            pages.append(out_path)
                            subtle_acc = 0.0
                            subtle_consec = 0
                            last_kept_hash = cur_hash
                            last_kept_diff_img = diff_img
                            last_saved_frame_idx = frame_idx
                            collect_ref_frame = roi_for_output.copy()
                            recent_kept_buf.append((cur_hash, diff_img, roi_for_output.copy(), page_segment_id))

        if (
            not moving
            and not collecting
            and not confirm_pending
            and last_kept_hash is not None
            and last_kept_diff_img is not None
        ):
            gap_s = (frame_idx - last_saved_frame_idx) / fps
            cooldown_ok = (frame_idx - subtle_last_capture_frame) / fps >= cfg.subtle_cooldown_s

            subtle_armed = gap_s >= cfg.subtle_arm_gap_s
            # Measure area diff can arm subtle detection earlier (two-hit requirement)
            if not subtle_armed and collect_ref_frame is not None and gap_s >= cfg.subtle_arm_gap_s * 0.5:
                ma_diff_s, ma_conf_s = _measure_area_diff(
                    roi_for_output, collect_ref_frame, cursor_cfg=cfg.cursor,
                )
                if ma_conf_s and ma_diff_s >= _MEAS_DIFF_TH:
                    if (frame_idx - last_ma_subtle_hit_frame) <= sample_step * 3:
                        subtle_armed = True
                        if verbose:
                            print(f"  [subtle-ma-arm] t={frame_idx / fps:.1f}s ma_diff={ma_diff_s:.4f} -> two-hit arm")
                    last_ma_subtle_hit_frame = frame_idx

            if subtle_armed and cooldown_ok and r < adapted_stable_th:
                cross_diff_val = diff_ratio(last_kept_diff_img, diff_img, pixel_threshold=cfg.pixel_diff_th)
                dist_val = hamming(cur_hash, last_kept_hash)

                if cross_diff_val >= cfg.subtle_cross_diff_min:
                    subtle_consec += 1
                    subtle_acc += max(0.0, cross_diff_val - 0.012)
                else:
                    subtle_consec = 0
                    subtle_acc = 0.0

                if (
                    subtle_consec >= cfg.subtle_consec_min
                    and subtle_acc >= cfg.subtle_acc_th
                    and dist_val < cfg.hash_th
                ):
                    log_acc = subtle_acc
                    if _use_temporal(cfg):
                        collecting = True
                        collect_cursor_x = detect_cursor_x(roi_raw, cfg.cursor.mode)[0]
                        collect_buf = [roi_for_output.copy()]
                        collect_start_frame_idx = frame_idx
                        collect_attempts = 1
                        first_page_wide_collect = False
                    else:
                        if _is_valid_sheet_page(
                            roi_for_output,
                            min_gray_mean=cfg.valid_page_min_gray_mean,
                            min_gray_std=cfg.valid_page_min_gray_std,
                            max_sat_mean=cfg.valid_page_max_sat_mean,
                        ):
                            _cx, _cx_conf = detect_cursor_x(roi_raw, cfg.cursor.mode)
                            out_path = _save_page(roi_for_output, out_dir, len(pages) + 1, frame_idx, cfg.enhance, cfg, cursor_x=_cx, segment_id=page_segment_id)
                            pages.append(out_path)
                            subtle_acc = 0.0
                            subtle_consec = 0
                            if need_first_valid_page:
                                need_first_valid_page = False
                            last_kept_hash = cur_hash
                            last_kept_diff_img = diff_img
                            last_saved_frame_idx = frame_idx
                            collect_ref_frame = roi_for_output.copy()
                            recent_kept_buf.append((cur_hash, diff_img, roi_for_output.copy(), page_segment_id))

                    subtle_acc = 0.0
                    subtle_consec = 0
                    subtle_last_capture_frame = frame_idx
                    if verbose:
                        print(
                            f"[save-subtle] t={frame_idx / fps:.1f}s cross_diff={cross_diff_val:.4f} "
                            f"dist={dist_val} acc={log_acc:.4f}"
                        )
            elif r >= adapted_motion_th:
                subtle_acc = 0.0
                subtle_consec = 0

        if cfg.max_pages > 0 and len(pages) >= cfg.max_pages:
            if verbose:
                print(f"[info] max_pages={cfg.max_pages} reached -> stop")
            break

        frame_idx += 1

    if collecting and len(collect_buf) >= 1:
        finalized = _finalize_temporal_collect(
            collect_buf, cfg, out_dir, len(pages) + 1, frame_idx,
            cursor_x=collect_cursor_x, segment_id=page_segment_id,
        )
        if finalized is not None:
            out_path, new_hash, new_median_diff, new_median_roi = finalized
            dup, dup_dist, dup_pdiff = _is_dup_of_recent_kept(
                new_hash, new_median_diff, recent_kept_buf, cfg,
                current_segment_id=page_segment_id,
                new_roi=new_median_roi,
            )
            if dup and cfg.dedup_time_gap_exempt_s > 0:
                dup_gap_s = (frame_idx - last_saved_frame_idx) / fps
                if dup_gap_s >= cfg.dedup_time_gap_exempt_s:
                    dup = False
                    if verbose:
                        print(f"[time-gap-keep] t={frame_idx / fps:.1f}s gap={dup_gap_s:.1f}s >= {cfg.dedup_time_gap_exempt_s}s -> keeping (dist={dup_dist} pdiff={dup_pdiff:.4f})")
            if dup:
                out_path.unlink(missing_ok=True)
                if verbose:
                    print(f"[eov-skip] temporal buf n={len(collect_buf)} dist={dup_dist} pdiff={dup_pdiff:.4f} -> dup of recent saved")
                last_capture_attempt_frame = frame_idx
            else:
                pages.append(out_path)
                last_kept_hash = new_hash
                last_kept_diff_img = new_median_diff
                last_saved_frame_idx = frame_idx
                collect_ref_frame = new_median_roi.copy()
                recent_kept_buf.append((new_hash, new_median_diff, new_median_roi, page_segment_id))
                if had_reset_since_last_capture:
                    had_reset_since_last_capture = False
                    cursor_high_watermark = -1.0
                if verbose:
                    print(f"[save] {out_path.name} (end-of-video temporal n={len(collect_buf)})")
        elif verbose:
            print(f"[eov-skip] temporal buf n={len(collect_buf)} -> rejected by validation")
    elif (
        last_unsaved_roi is not None
        and last_unsaved_hash is not None
        and last_unsaved_frame_idx > last_saved_frame_idx
        and last_kept_hash is not None
        and hamming(last_unsaved_hash, last_kept_hash) >= cfg.dedup_hash_th
    ):
        out_path = _save_page(last_unsaved_roi, out_dir, len(pages) + 1, last_unsaved_frame_idx, cfg.enhance, cfg, cursor_x=last_unsaved_cursor_x, segment_id=page_segment_id)
        pages.append(out_path)
        if verbose:
            print(f"[save] {out_path.name} (end-of-video flush)")

    if verbose:
        print(f"[info] processed_samples={processed}, pages={len(pages)}")

    return pages
