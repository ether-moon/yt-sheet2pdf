from __future__ import annotations

import argparse
from datetime import datetime
import re
import shutil
import sys
from pathlib import Path
from typing import List, Optional

import cv2  # type: ignore

from .config import CropRect, CursorConfig, ExtractConfig, IgnoreBand, VideoMeta
from .cursor import remove_cursor_inpaint
from .detect import _find_auto_crop, dedup_pages, extract_sheet_pages
from .download import download_youtube, probe_youtube_meta
from .pdf import make_pdf
from .util import _safe_imwrite, crop_roi, parse_crop, parse_ignore_band


def _run_name_seed(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text.strip())
    if not normalized:
        return "video"
    first50 = normalized[:50]
    safe = first50.replace(" ", "_")
    safe = re.sub(r"[\\/:*?\"<>|]", "_", safe)
    safe = safe.strip("._")
    return safe or "video"


def _youtube_video_id(url: str) -> str:
    """Extract YouTube video ID from URL. Returns empty string on failure."""
    # youtube.com/watch?v=ID, youtu.be/ID, youtube.com/embed/ID
    m = re.search(r"(?:v=|youtu\.be/|/embed/)([A-Za-z0-9_-]{11})", url)
    return m.group(1) if m else ""


def _validate_args(args: argparse.Namespace) -> None:
    errors: List[str] = []

    if args.sample_interval <= 0:
        errors.append(f"--sample-interval must be greater than 0 (got: {args.sample_interval})")
    if args.diff_width <= 0:
        errors.append(f"--diff-width must be greater than 0 (got: {args.diff_width})")
    if args.stable_frames < 1:
        errors.append(f"--stable-frames must be >= 1 (got: {args.stable_frames})")
    if args.hash_th < 0:
        errors.append(f"--hash-th must be >= 0 (got: {args.hash_th})")
    if args.pixel_diff_th < 0 or args.pixel_diff_th > 255:
        errors.append(f"--pixel-diff-th must be in range 0-255 (got: {args.pixel_diff_th})")
    if args.motion_th < 0 or args.motion_th > 1:
        errors.append(f"--motion-th must be in range 0-1 (got: {args.motion_th})")
    if args.stable_th < 0 or args.stable_th > 1:
        errors.append(f"--stable-th must be in range 0-1 (got: {args.stable_th})")
    if args.min_gap < 0:
        errors.append(f"--min-gap must be >= 0 (got: {args.min_gap})")
    if args.temporal_frames < 1:
        errors.append(f"--temporal-frames must be >= 1 (got: {args.temporal_frames})")
    if args.cursor_dilate < 0:
        errors.append(f"--cursor-dilate must be >= 0 (got: {args.cursor_dilate})")
    if args.cursor_radius < 1:
        errors.append(f"--cursor-radius must be >= 1 (got: {args.cursor_radius})")

    if errors:
        raise SystemExit("[error] Invalid parameters:\n  " + "\n  ".join(errors))


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="yt-sheet2pdf",
        description="Extract sheet music pages from YouTube/local videos and save as PDF.",
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--url", help="YouTube video URL")
    src.add_argument("--input", help="Local video file path")

    p.add_argument("-o", "--output", required=True, help="Output PDF path (e.g., out.pdf)")
    p.add_argument("--workdir", help="Temporary working directory (default: auto-generated)")
    p.add_argument("--keep-workdir", action="store_true", help="Keep working directory after completion (for debugging)")

    p.add_argument(
        "--crop",
        default="auto",
        help=(
            "Sheet music ROI crop: 'auto' or x,y,w,h (0-1 ratio or pixels). "
            "Default: auto (staff line detection). Falls back to bottom 25%% if auto fails."
        ),
    )
    p.add_argument("--auto-crop-search-y0", type=float, default=0.60, help="Vertical ratio (0-1) where auto-crop search starts. Default 0.60")
    p.add_argument("--auto-crop-pad-top", type=float, default=1.7, help="auto-crop: top padding multiplier for staff bbox height. Default 1.7")
    p.add_argument("--auto-crop-pad-bottom", type=float, default=1.2, help="auto-crop: bottom padding multiplier for staff bbox height. Default 1.2")

    p.add_argument("--trim-above", type=int, default=90, help="Max pixels to keep above staff (post-processing trim). Default 90")
    p.add_argument("--trim-below", type=int, default=80, help="Max pixels to keep below staff (post-processing trim). Default 80")
    p.add_argument("--trim-pad", type=int, default=0, help="Additional padding at staff boundaries (post-processing trim). Default 0")
    p.add_argument("--no-trim", action="store_true", help="Disable post-processing trim")

    p.add_argument("--ignore-band", default="0,0,0,0", help="Edge ratios to ignore in diff/hash: top,bottom,left,right (0-1). Example: 0,0.08,0,0")

    p.add_argument("--cursor", choices=["off", "green", "red", "blue", "gray", "auto"], default="auto", help="Playback cursor removal: off|green|red|blue|gray|auto. Default auto")
    p.add_argument("--cursor-dilate", type=int, default=2, help="Cursor mask dilation iterations. Default 2")
    p.add_argument("--cursor-radius", type=int, default=5, help="Inpaint radius in pixels. Default 5")

    p.add_argument("--cursor-remove", choices=["none", "inpaint", "temporal"], default="temporal", help="Cursor removal method: none|inpaint|temporal. Default temporal")
    p.add_argument("--temporal-frames", type=int, default=7, help="Number of frames for temporal median compositing. Default 7")

    p.add_argument("--sample-interval", type=float, default=0.33, help="Frame sampling interval in seconds. Default 0.33")
    p.add_argument("--motion-th", type=float, default=0.030, help="Motion detection threshold (0-1). Default 0.030")
    p.add_argument("--stable-th", type=float, default=0.020, help="Stability threshold (0-1). Default 0.020")
    p.add_argument("--stable-frames", type=int, default=3, help="Number of consecutive stable frames required. Default 3")
    p.add_argument("--pixel-diff-th", type=int, default=25, help="Pixel diff threshold (0-255). Default 25")
    p.add_argument("--hash-th", type=int, default=10, help="pHash Hamming distance threshold. Default 10")
    p.add_argument("--min-gap", type=float, default=1.0, help="Minimum gap between consecutive captures in seconds. Default 1.0")
    p.add_argument("--scroll-mode", choices=["auto", "on", "off"], default="auto", help="Continuous scroll detection mode: auto|on|off. Default auto")
    p.add_argument("--diff-width", type=int, default=320, help="Resize width for diff calculation. Default 320")
    p.add_argument("--enhance", choices=["none", "gray", "bw"], default="none", help="Output image enhancement: none|gray|bw. Default none")
    p.add_argument("--no-capture-first", action="store_true", help="Disable forced capture of first page")
    p.add_argument("--max-pages", type=int, default=0, help="Maximum number of pages (0=unlimited)")
    p.add_argument("--dedup-hash-th", type=int, default=6, help="Hamming distance threshold for adjacent deduplication. Default 6 (with pixel diff verification)")

    p.add_argument("--page-size", choices=["none", "a4", "letter"], default="a4", help="PDF page size. Default a4 (composites multiple strips per page). none=one strip per page")
    p.add_argument("--page-orient", choices=["portrait", "landscape"], default="portrait", help="PDF page orientation. Default portrait")
    p.add_argument("--title", default=None, help="Title to display on PDF first page (auto-uses video title if not specified)")

    p.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    p.add_argument("--preview", action="store_true", help="Save crop preview PNG and exit (no PDF generated)")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)

    _validate_args(args)

    requested_output = Path(args.output).expanduser().resolve()
    workdir = Path(args.workdir).expanduser().resolve() if args.workdir else None
    keep_workdir = bool(args.keep_workdir)
    verbose = bool(args.verbose)

    auto_workdir = workdir is None
    out_pdf: Optional[Path] = None
    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    try:
        video_meta = VideoMeta()
        run_seed = "video"
        if args.url:
            try:
                video_meta = probe_youtube_meta(args.url, verbose=verbose)
            except RuntimeError as exc:
                if verbose:
                    print(f"[warn] title probe failed: {exc}")
            run_seed = _run_name_seed(video_meta.title)
        elif args.input:
            run_seed = _run_name_seed(Path(args.input).expanduser().stem)

        # --- Persistent YouTube video caching (title + video ID) ---
        # Cache downloaded YouTube videos under tmp/cache using seed + video ID
        cache_root: Path = Path("tmp/cache").resolve()
        cache_root.mkdir(parents=True, exist_ok=True)
        vid_id = _youtube_video_id(args.url) if args.url else ""
        cache_key = f"{run_seed}_{vid_id}" if vid_id else run_seed
        cache_path: Path = cache_root / f"{cache_key}.mp4"

        output_root: Path
        if requested_output.suffix.lower() == ".pdf":
            out_pdf = requested_output
            output_root = out_pdf.parent
        else:
            output_root = requested_output
            output_root.mkdir(parents=True, exist_ok=True)
            out_pdf = output_root / f"{run_seed}_{run_ts}.pdf"

        if workdir is None:
            tmp_root = Path("tmp").resolve()
            tmp_root.mkdir(parents=True, exist_ok=True)
            workdir = tmp_root / f"{run_seed}_{run_ts}"

        assert out_pdf is not None
        assert workdir is not None
        workdir.mkdir(parents=True, exist_ok=True)

        if args.input:
            video_path = Path(args.input).expanduser().resolve()
            if not video_path.exists():
                raise SystemExit(f"Input file not found: {video_path}")
        else:
            # If a cached video exists for this title, reuse it and skip download
            if cache_path.exists():
                if verbose:
                    print(f"[info] Using cached YouTube video: {cache_path}")
                video_path = cache_path
            else:
                video_path, video_meta = download_youtube(args.url, workdir=workdir, verbose=verbose)
                # Try to persist a title-based cache in tmp/cache
                try:
                    if not cache_path.exists():
                        shutil.copy2(video_path, cache_path)
                        if verbose:
                            print(f"[info] Cached video at: {cache_path}")
                    # After caching, prefer using the cached file going forward
                    video_path = cache_path
                except Exception as e:
                    # If caching fails, continue with the downloaded path
                    if verbose:
                        print(f"[warn] Failed to cache video: {e}")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise SystemExit(f"Cannot open video: {video_path}")
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ok, first_frame = cap.read()
        cap.release()
        if not ok or first_frame is None:
            raise SystemExit("Failed to read first frame (corrupted file or codec issue)")

        ignore_band = parse_ignore_band(args.ignore_band)

        crop_str = str(args.crop).strip().lower()
        crop_rect: CropRect
        preview_frame = first_frame
        staff_y_in_roi: Optional[int] = None
        if crop_str == "auto":
            auto_crop_result = _find_auto_crop(
                video_path,
                search_y0=float(args.auto_crop_search_y0),
                pad_top_mult=float(args.auto_crop_pad_top),
                pad_bottom_mult=float(args.auto_crop_pad_bottom),
            )
            if auto_crop_result is not None:
                crop_rect, preview_frame, staff_y_in_roi = auto_crop_result
                if verbose:
                    print(f"[info] crop=auto -> {crop_rect} (staff_y_in_roi={staff_y_in_roi})")
            else:
                if verbose:
                    print("[warn] crop=auto failed -> fallback to bottom 25% (0,0.75,1,0.25)")
                crop_rect = parse_crop("0,0.75,1,0.25", frame_w=frame_w, frame_h=frame_h)
        else:
            crop_rect = parse_crop(args.crop, frame_w=frame_w, frame_h=frame_h)

        _ANALYSIS_MARGIN_PX = 80
        if staff_y_in_roi is not None and crop_rect.h > 0 and ignore_band.top == 0.0:
            analysis_top_px = max(0, staff_y_in_roi - _ANALYSIS_MARGIN_PX)
            if analysis_top_px > 10:
                auto_top_ratio = min(analysis_top_px / crop_rect.h, 0.7)
                ignore_band = IgnoreBand(
                    top=auto_top_ratio,
                    bottom=ignore_band.bottom,
                    left=ignore_band.left,
                    right=ignore_band.right,
                )
                if verbose:
                    print(f"[info] auto ignore_band.top={auto_top_ratio:.3f} "
                          f"(staff_y={staff_y_in_roi}px, analysis_margin={_ANALYSIS_MARGIN_PX}px, "
                          f"ignore={analysis_top_px}px of {crop_rect.h}px ROI)")

        cursor_cfg = CursorConfig(
            mode=str(args.cursor),
            dilate_iter=int(args.cursor_dilate),
            inpaint_radius=int(args.cursor_radius),
        )

        if verbose:
            print(f"[info] ignore_band={ignore_band} cursor={cursor_cfg}")

        if args.preview:
            roi = crop_roi(preview_frame, crop_rect)
            if cursor_cfg.mode != "off":
                roi = remove_cursor_inpaint(roi, cursor_cfg)
            preview_path = out_pdf.with_suffix(".preview.png")
            _safe_imwrite(preview_path, roi)
            print(f"[ok] preview saved: {preview_path}")
            return 0

        frames_dir = workdir / "frames"
        cfg = ExtractConfig(
            sample_interval=float(args.sample_interval),
            motion_th=float(args.motion_th),
            stable_th=float(args.stable_th),
            stable_frames=int(args.stable_frames),
            pixel_diff_th=int(args.pixel_diff_th),
            hash_th=int(args.hash_th),
            min_gap_s=float(args.min_gap),
            diff_width=int(args.diff_width),
            enhance=str(args.enhance),
            ignore_band=ignore_band,
            cursor=cursor_cfg,
            cursor_remove=str(args.cursor_remove),
            temporal_frames=int(args.temporal_frames),
            capture_first=not bool(args.no_capture_first),
            max_pages=int(args.max_pages),
            trim_above_px=int(args.trim_above),
            trim_below_px=int(args.trim_below),
            trim_pad=int(args.trim_pad),
            trim_enabled=not bool(args.no_trim),
            staff_y_in_roi=staff_y_in_roi,
            dedup_hash_th=int(args.dedup_hash_th),
            scroll_mode=str(args.scroll_mode),
        )
        pages = extract_sheet_pages(
            video_path=video_path,
            out_dir=frames_dir,
            crop_rect=crop_rect,
            cfg=cfg,
            verbose=verbose,
        )

        if not pages:
            raise SystemExit("No pages extracted. Try adjusting --crop or threshold parameters.")

        pages = dedup_pages(
            pages,
            hash_th=cfg.dedup_hash_th,
            verbose=verbose,
            diff_width=cfg.dedup_diff_width,
            pixel_diff_th=cfg.dedup_pixel_diff_th,
            dedup_diff_safe_th=cfg.dedup_diff_safe_th,
            fps=video_fps,
            dedup_time_gap_exempt_s=cfg.dedup_time_gap_exempt_s,
        )

        pdf_title = str(args.title) if args.title else video_meta.title
        pdf_url = video_meta.url
        make_pdf(
            pages,
            out_pdf,
            page_size=str(args.page_size),
            page_orient=str(args.page_orient),
            title=pdf_title,
            url=pdf_url,
        )
        print(f"[ok] PDF saved: {out_pdf} (strips={len(pages)})")

        return 0

    except (ValueError, RuntimeError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1

    finally:
        if auto_workdir and workdir is not None and not keep_workdir:
            shutil.rmtree(workdir, ignore_errors=True)
        elif auto_workdir and workdir is not None and keep_workdir:
            print(f"[info] workdir kept: {workdir}")
