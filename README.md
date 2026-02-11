# yt-sheet2pdf

Extract sheet music pages from YouTube playalong videos and generate printable PDFs.

Designed for page-flip style videos where sheet music is displayed (typically at the bottom) and pages turn during playback. Detects page transitions, removes the playback cursor via temporal median, deduplicates frames, and produces a clean PDF.

## Install

Requires Python 3.10+ and FFmpeg.

```bash
pip install -e .

# FFmpeg (if not already installed)
brew install ffmpeg        # macOS
# apt install ffmpeg       # Debian/Ubuntu
```

## Usage

```bash
# From a YouTube URL
yt-sheet2pdf --url "https://youtube.com/watch?v=..." -o output.pdf

# From a local video file
yt-sheet2pdf --input video.mp4 -o output.pdf

# Output to a directory (auto-named)
yt-sheet2pdf --input video.mp4 -o output/
```

### Common Options

```bash
# A4 layout with black-and-white enhancement
yt-sheet2pdf --input video.mp4 -o out.pdf --page-size a4 --enhance bw

# Preview the detected crop region (no PDF generated)
yt-sheet2pdf --input video.mp4 -o out.pdf --preview

# Verbose logging + keep intermediate files
yt-sheet2pdf --input video.mp4 -o out.pdf --verbose --keep-workdir
```

### Tuning

If pages are missed or duplicated, adjust detection sensitivity:

```bash
# More sensitive — catch more pages
yt-sheet2pdf --input video.mp4 -o out.pdf --hash-th 8 --sample-interval 0.33

# Less sensitive — reduce duplicates
yt-sheet2pdf --input video.mp4 -o out.pdf --hash-th 14 --min-gap 1.5
```

Run `yt-sheet2pdf --help` for the full list of options.

## How It Works

```
Video → Auto-crop (staff line detection) → Frame sampling
  → Page transition detection (state machine: idle → moving → stable → capture)
  → Cursor removal (temporal median across nearby frames)
  → Deduplication (pHash + pixel diff)
  → PDF assembly
```

## Limitations

- **Page-flip videos only** — continuous scrolling sheets are detected and rejected.
- **Auto-crop may fail** on unusual layouts — use `--crop x,y,w,h` to specify manually.
- **Single video per run** — wrap in a shell loop for batch processing.

## Experimental: yt-score (OMR)

The package also includes `yt-score`, an experimental hybrid OMR pipeline for drum notation. It uses Audiveris for structural analysis and OpenCV for notehead classification, producing corrected MusicXML and optionally LilyPond/PDF output.

```bash
# Install with OMR dependencies
pip install -e '.[omr]'

# Run the pipeline on extracted strip images
yt-score strips/ -o results/
```

**Note:** This feature is under active development and requires Java (for Audiveris) and optionally LilyPond.

## License

MIT — see [LICENSE](LICENSE).

This is a personal project built for my own use. You're free to use it however you like, but you do so entirely at your own risk and responsibility — including any copyright or legal considerations related to the content you process.
