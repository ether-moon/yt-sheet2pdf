from __future__ import annotations

from pathlib import Path
from typing import Tuple

from .config import VideoMeta

try:
    from yt_dlp import YoutubeDL
except Exception:
    YoutubeDL = None


def download_youtube(url: str, workdir: Path, verbose: bool = False) -> Tuple[Path, VideoMeta]:
    if YoutubeDL is None:
        raise SystemExit("yt-dlp is required. Install it with: pip install yt-dlp")

    outtmpl = str(workdir / "input.%(ext)s")
    with YoutubeDL({
        "format": (
            # Video-only downloads: avoid fetching audio streams
            "bestvideo[ext=mp4][height>=1080]/"
            "bestvideo[ext=mp4]/"
            "best[ext=mp4]"
        ),
        "outtmpl": outtmpl,
        "noplaylist": True,
        "quiet": not verbose,
        "no_warnings": not verbose,
    }) as ydl:
        info = ydl.extract_info(url, download=True)
        if info is None:
            raise RuntimeError("yt-dlp failed to retrieve video information.")

        meta = VideoMeta(
            title=str(info.get("title", "") or ""),
            url=url,
        )

        filename = ydl.prepare_filename(info)
        result = Path(filename)
        if result.suffix != ".mp4":
            result = result.with_suffix(".mp4")

        if result.exists():
            return result, meta

    video_exts = {".mp4", ".mkv", ".webm", ".avi", ".mov"}
    candidates = [
        p for p in sorted(workdir.glob("input.*"), key=lambda p: p.stat().st_mtime, reverse=True)
        if p.suffix.lower() in video_exts and ".part" not in p.name
    ]
    if not candidates:
        raise RuntimeError(
            "Downloaded file not found. Make sure ffmpeg is installed.\n"
            "  macOS: brew install ffmpeg\n"
            "  Linux: apt install ffmpeg"
        )
    return candidates[0], meta


def probe_youtube_meta(url: str, verbose: bool = False) -> VideoMeta:
    if YoutubeDL is None:
        raise SystemExit("yt-dlp is required. Install it with: pip install yt-dlp")

    with YoutubeDL({
        "noplaylist": True,
        "quiet": not verbose,
        "no_warnings": not verbose,
    }) as ydl:
        info = ydl.extract_info(url, download=False)
        if info is None:
            raise RuntimeError("yt-dlp failed to retrieve video information.")
        return VideoMeta(
            title=str(info.get("title", "") or ""),
            url=url,
        )
