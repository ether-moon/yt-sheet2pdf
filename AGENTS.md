# AGENTS.md

Guidance for coding agents working in this repository.

## Project

- Package: `yt-sheet2pdf`
- Goal: extract sheet pages from YouTube/local playalong videos and generate printable PDFs.
- Supported input style: page-flip videos.
- Not in scope for now: OMR transcription (pending).

## Runtime Output Rules

- If `-o/--output` is a PDF path, write exactly that file (explicit overwrite behavior).
- If `-o/--output` is a directory, write:
  - `output/<seed>_<YYYYMMDD_HHMMSS>.pdf`
- Auto workdir uses:
  - `tmp/<seed>_<YYYYMMDD_HHMMSS>`
- `--keep-workdir` keeps auto workdir for debugging; otherwise it is removed.

`seed` is based on video title (or local input stem), first 50 chars, spaces -> `_`.

## Development Commands

- Run CLI (module):
  - `python -m yt_sheet --input <video.mp4> -o output`
- Run CLI (script):
  - `yt-sheet2pdf --input <video.mp4> -o output`
- Quick syntax check:
  - `python -m compileall src`

## Engineering Priorities

- Optimize extraction accuracy over speed/resource usage.
- Prefer avoiding missing pages or wrong duplicates.
- Keep behavior consistent for key regression samples (`tests/golden.json`).

## Editing and Verification

- After changes:
  - run `python -m compileall src`
  - run `pytest` (fast unit tests only)
  - run `pytest -m slow` to verify extraction quality across 11 regression songs
    - requires cached videos in `tmp/cache/` (not in version control)
    - each song asserts exact page count against `tests/golden.json`
    - if page count intentionally changed: `python tests/collect_baselines.py --save`

## YouTube Download Troubleshooting

When `--url` downloads fail with bot detection errors, see troubleshooting steps in `README.md`. Quick workaround: download in browser, then use `--input local.mp4`.
