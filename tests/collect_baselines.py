#!/usr/bin/env python3
"""Run the extraction pipeline on all cached videos and output golden baselines.

Usage:
    python tests/collect_baselines.py            # prints JSON to stdout
    python tests/collect_baselines.py --save     # writes tests/golden.json
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

# Add src to path so we can import yt_sheet
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from yt_sheet.cli import main as cli_main  # noqa: E402

CACHE_DIR = Path(__file__).resolve().parent.parent / "tmp" / "cache"

# Canonical song list: (song_id, video_filename)
SONGS = [
    ("acdc_back_in_black", "AC_DC_-_Back_In_Blackㅣ드럼커버ㅣ드럼악보_Gm9EuLvQXdE.mp4"),
    ("gnr_sweet_child", "Guns_N'_Roses_-_Sweet_Child_O\u2019_Mineㅣ드럼커버ㅣ드럼악보ㅣDRUM_ymlJ6FSNLgU.mp4"),
    ("iron_maiden_hallowed", "Hallowed_Be_Thy_Name_-_Iron_Maiden(아이언메이든)_Drum_Co_umHi0JyO7dU.mp4"),
    ("muse_hysteria", "Hysteria_-_Muse_(2025)_DRUM_COVER_6oz65gZa7-w.mp4"),
    ("linkin_park_what_ive_done", "Linkin_Park_-_What_I've_Doneㅣ드럼연주ㅣ드럼커버ㅣ드럼악보_3nw1Cjk4qEI.mp4"),
    ("muse_time_is_running_out", "Muse_-_Time_Is_Running_Outㅣ드럼커버ㅣ드럼악보_TlxLaCnJVAY.mp4"),
    ("muse_psycho", "Psycho_-_Muse_DRUM_COVER_sqXVP4NEd_c.mp4"),
    ("radiohead_creep", "Radiohead_-_Creepㅣ드럼커버ㅣ드럼악보ㅣDRUM_COVERㅣDRUM_SHEET_8HoyfZJRmk0.mp4"),
    ("journey_separate_ways", "Separate_Ways_-_Journey_Drum_Cover_&_Drum_score_드럼_t_YkWgXKsp4.mp4"),
    ("skid_row_monkey_business", "Skid_Row_-_Monkey_Businessㅣ드럼커버ㅣ드럼악보_rnGCgrx6MFI.mp4"),
    ("muse_stockholm_syndrome", "Stockholm_Syndrome(스톡홀롬신드롬)_-_MUSE(뮤즈)_Drum_Cover(_aMR_jQwQ_ZQ.mp4"),
    ("foo_fighters_the_pretender", "The Pretender - Foo Fighters(푸 파이터스) DRUM COVER_eJzfLRwbLqA.mp4"),
    ("journey_dont_stop_believing", "Don't Stop Believing - Journey(저니) Drum Cover_dar0A6JQcSY.mp4"),
    ("ratm_bulls_on_parade", "Bulls On Parade - Rage Against The Machine DRUM COVER_w0ofz4ltG9k.mp4"),
]


def _count_pages(video_path: Path) -> int:
    """Run the full pipeline on a video and return the number of extracted strips."""
    with tempfile.TemporaryDirectory(prefix="yt_sheet_baseline_") as tmpdir:
        out_pdf = str(Path(tmpdir) / "out.pdf")
        ret = cli_main(["--input", str(video_path), "-o", out_pdf])
        if ret != 0:
            raise RuntimeError(f"Pipeline failed for {video_path.name} (exit {ret})")
        # Count PNG files in the frames subdirectory
        frames_dir = Path(tmpdir) / "frames"
        if frames_dir.exists():
            return len(list(frames_dir.glob("page_*.png")))
        # Fallback: parse the PDF (shouldn't happen with --keep-workdir)
        raise RuntimeError(f"No frames directory found in {tmpdir}")


def _count_pages_via_cli(video_path: Path) -> int:
    """Run pipeline via CLI main() and capture strip count from output."""
    import io
    import contextlib

    with tempfile.TemporaryDirectory(prefix="yt_sheet_baseline_") as tmpdir:
        out_pdf = str(Path(tmpdir) / "out.pdf")
        stdout_buf = io.StringIO()
        with contextlib.redirect_stdout(stdout_buf):
            ret = cli_main(["--input", str(video_path), "-o", out_pdf, "--keep-workdir"])
        output = stdout_buf.getvalue()

        if ret != 0:
            raise RuntimeError(f"Pipeline failed for {video_path.name} (exit {ret})\n{output}")

        # Parse "strips=N" from output
        import re
        m = re.search(r"strips=(\d+)", output)
        if m:
            return int(m.group(1))

        raise RuntimeError(f"Could not parse strip count from output:\n{output}")


def main() -> None:
    save = "--save" in sys.argv
    results: dict = {}

    for song_id, video_file in SONGS:
        video_path = CACHE_DIR / video_file
        if not video_path.exists():
            print(f"[skip] {song_id}: video not found at {video_path}", file=sys.stderr)
            continue

        print(f"[run] {song_id} ...", file=sys.stderr, end=" ", flush=True)
        try:
            page_count = _count_pages_via_cli(video_path)
            results[song_id] = {
                "video_file": video_file,
                "expected_pages": page_count,
            }
            print(f"pages={page_count}", file=sys.stderr)
        except Exception as exc:
            print(f"ERROR: {exc}", file=sys.stderr)

    golden = json.dumps(results, indent=2, ensure_ascii=False)

    if save:
        golden_path = Path(__file__).resolve().parent / "golden.json"
        golden_path.write_text(golden + "\n", encoding="utf-8")
        print(f"\n[ok] Saved to {golden_path}", file=sys.stderr)
    else:
        print(golden)


if __name__ == "__main__":
    main()
