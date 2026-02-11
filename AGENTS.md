# AGENTS.md

Guidance for coding agents working in this repository.

## Project

- Package: `yt-sheet2pdf`
- Goal: extract sheet pages from YouTube/local playalong videos and generate printable PDFs.
- Supported input style: page-flip videos.
- Not in scope for now: OMR transcription (pending).

## Repo Map

- `src/yt_sheet/cli.py`: CLI entrypoint and runtime wiring
- `src/yt_sheet/download.py`: YouTube download and metadata probing
- `src/yt_sheet/detect.py`: page extraction and dedup pipeline
- `src/yt_sheet/cursor.py`: cursor detection/removal helpers
- `src/yt_sheet/pdf.py`: final PDF generation
- `src/yt_sheet/config.py`: extraction config defaults

## Runtime Output Rules

- If `-o/--output` is a PDF path, write exactly that file (explicit overwrite behavior).
- If `-o/--output` is a directory, write:
  - `output/<seed>_<YYYYMMDD_HHMMSS>.pdf`
- Auto workdir uses:
  - `tmp/<seed>_<YYYYMMDD_HHMMSS>`
- `--keep-workdir` keeps auto workdir for debugging; otherwise it is removed.

`seed` is based on video title (or local input stem), first 50 chars, spaces -> `_`.

## Development Commands

- Install editable package:
  - `pip install -e .`
- Run CLI (module):
  - `python -m yt_sheet --input <video.mp4> -o output`
- Run CLI (script):
  - `yt-sheet2pdf --input <video.mp4> -o output`
- Quick syntax check:
  - `python -m compileall src`

## Engineering Priorities

- Optimize extraction accuracy over speed/resource usage.
- Prefer avoiding missing pages or wrong duplicates.
- Keep behavior consistent for key regression samples (`vid_a`, `vid_b`, `vid1`).

## Editing and Verification

- Follow existing style and naming.
- Make focused changes; avoid unrelated refactors.
- After changes:
  - run diagnostics on modified files
  - run a representative CLI smoke test
  - run `python -m compileall src`

## Git Hygiene

- Do not commit unless explicitly requested.
- Do not force push or rewrite history unless explicitly requested.
- Keep `tmp/` and `output/` out of version control.

## YouTube Download Troubleshooting

YouTube periodically tightens bot detection (PO Token enforcement). When `--url` downloads fail with "Sign in to confirm you're not a bot":

1. **Update yt-dlp first**: `pip install -U yt-dlp` — most fixes ship as version bumps.
2. **`--cookies-from-browser`**: Not yet wired into our CLI. Use yt-dlp directly to test: `yt-dlp --cookies-from-browser chrome "URL"`.
3. **TV client fallback**: `yt-dlp --extractor-args "youtube:player-client=tv" "URL"` — TV client skips PO token requirement.
4. **Manual workaround**: Download the video in a browser, then use `--input local.mp4`.

Current `download.py` has no auth/cookie plumbing. If this becomes a recurring problem, add `--cookies-from-browser` CLI option and wire `cookiesfrombrowser` into the `YoutubeDL` options dict.
