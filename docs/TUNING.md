# Tuning Guide

Guide for adjusting yt-sheet2pdf parameters. Refer to this when extraction results are not as expected.

## Diagnostic Workflow

```
1. Check ROI (crop area) with --preview
2. Run with --verbose --keep-workdir → Check logs + extracted frames
3. Adjust parameters according to the symptom-specific guide below
4. Re-run and compare results
```

```bash
# Step 1: Verify the crop area
yt-sheet2pdf --url "..." -o out.pdf --preview

# Step 2: Run with detailed logs and keep the work directory
yt-sheet2pdf --url "..." -o out.pdf --verbose --keep-workdir --workdir ./debug_run
# → Manually check the extracted PNG files in ./debug_run/frames/
```

## Symptom-Specific Solutions

### 1. Too many duplicate pages

The same sheet music page is saved multiple times.

| Parameter | Adjustment | Default → Recommended |
|-----------|------------|-----------------------|
| `--hash-th` | ↑ Increase | 10 → 12~14 |
| `--min-gap` | ↑ Increase | 1.0 → 1.5~2.0 |
| `--stable-th` | ↑ Increase | 0.020 → 0.025~0.030 |
| `--sample-interval` | ↑ Increase | 0.33 → 0.7 |

**Cause:** The hash threshold is too low, causing minor differences to be recognized as a "new page," or sampling is too frequent.

```bash
yt-sheet2pdf --url "..." -o out.pdf --hash-th 14 --min-gap 1.5
```

### 2. Missing pages

Expected sheet music pages are missing from the output.

| Parameter | Adjustment | Default → Recommended |
|-----------|------------|-----------------------|
| `--hash-th` | ↓ Decrease | 10 → 7~8 |
| `--min-gap` | ↓ Decrease | 1.0 → 0.5~0.7 |
| `--sample-interval` | ↓ Decrease | 0.33 → 0.25 |
| `--motion-th` | ↓ Decrease | 0.030 → 0.020 |

**Cause:** Transitions are too fast or subtle to be detected, or the sampling interval is too wide, missing the stable period.

```bash
yt-sheet2pdf --url "..." -o out.pdf --hash-th 8 --min-gap 0.7 --sample-interval 0.33
```

### 3. Cursor (playback line) remains

Green or red vertical lines are visible in the PDF.

| Parameter | Adjustment | Default → Recommended |
|-----------|------------|-----------------------|
| `--temporal-frames` | ↑ Increase | 7 → 9~11 |
| `--sample-interval` | ↓ Decrease | 0.33 → 0.25 |
| `--cursor-dilate` | ↑ Increase | 2 → 3 |

**Cause:** Not enough frames for temporal median synthesis, or the cursor mask misses anti-aliased edges.

```bash
# Median synthesis with more frames + denser sampling
yt-sheet2pdf --url "..." -o out.pdf --temporal-frames 11 --sample-interval 0.33
```

> **Tip:** Increasing `--temporal-frames` captures the cursor in more varied positions, allowing the median filter to remove it more effectively. For videos with short stable periods, decrease `--sample-interval` as well to ensure enough frames are collected.

### 4. Incorrect auto-crop

The wrong area is captured, or the sheet music is cut off.

**Diagnosis:**

```bash
yt-sheet2pdf --url "..." -o out.pdf --preview --verbose
# → Check out.preview.png
```

**Solutions:**

| Situation | Adjustment |
|-----------|------------|
| Top area (player) included | `--auto-crop-search-y0` ↑ (0.60 → 0.65~0.70) |
| Top of sheet music cut off | `--auto-crop-pad-top` ↑ (1.7 → 2.0~2.5) |
| Bottom of sheet music cut off | `--auto-crop-pad-bottom` ↑ (1.2 → 1.5~2.0) |
| Auto-crop fails entirely | Use manual crop |

```bash
# Move the search starting point further down
yt-sheet2pdf --url "..." -o out.pdf --auto-crop-search-y0 0.65 --preview

# Skip auto-crop, use manual crop (bottom 25% — safest default)
# Skip auto-crop, use manual crop (bottom 25%, safest default)

# Manual crop (bottom 30%)
yt-sheet2pdf --url "..." -o out.pdf --crop "0,0.70,1,0.30"
```

### 5. Watermarks/UI interfere with deduplication

Page numbers, logos, or subtle UI elements at the edges interfere with hash/diff calculations.

```bash
# Exclude the bottom 8% from analysis (output image remains intact)
yt-sheet2pdf --url "..." -o out.pdf --ignore-band "0,0.08,0,0"

# Exclude bottom 8% + left 5%
yt-sheet2pdf --url "..." -o out.pdf --ignore-band "0,0.08,0.05,0"
```

### 6. Poor print quality

```bash
# Black and white scan look (optimized for printing)
yt-sheet2pdf --url "..." -o out.pdf --enhance bw

# Grayscale
yt-sheet2pdf --url "..." -o out.pdf --enhance gray

# Fit to A4 paper
yt-sheet2pdf --url "..." -o out.pdf --page-size a4

# Letter size + landscape orientation
yt-sheet2pdf --url "..." -o out.pdf --page-size letter --page-orient landscape
```

## Parameter Quick Reference

### Detection Sensitivity

```
Higher Sensitivity (More captures)          Lower Sensitivity (Fewer duplicates)
←───────────────────────────────────────────────────────────────────────────→
--hash-th      7                   10 (Default)         14
--min-gap      0.5                 1.0 (Default)         2.0
--motion-th    0.020               0.030 (Default)       0.050
--stable-th    0.010               0.020 (Default)       0.030
--sample-interval 0.25             0.33 (Default)        1.0
```

### Cursor Removal

```
Weak                                        Strong
←───────────────────────────────────────────────────────────────────────────→
--temporal-frames  3               7 (Default)          11
--cursor-dilate    0               2 (Default)          4
--cursor-radius    1               5 (Default)          8
```

## Error/Exception Handling

| Error | Cause | Solution |
|-------|-------|----------|
| `yt-dlp is required` | yt-dlp not installed | `pip install yt-dlp` |
| Download/Merge failed | ffmpeg not installed | `brew install ffmpeg` or `apt install ffmpeg` |
| `Cannot open video` | Codec issue or corrupted file | Convert with ffmpeg first, then use `--input` |
| `Crop result ROI is empty` | Crop settings outside frame boundaries | Check with `--preview` and adjust crop values |
| `No pages extracted` | Detection thresholds don't match video | Refer to the "Missing pages" guide above |

## Recommended Presets by Video Type

### Drum Playalong (Standard)

Most work with default settings.

```bash
yt-sheet2pdf --url "..." -o out.pdf
```

### Fast Transition Videos (Short pauses)

```bash
yt-sheet2pdf --url "..." -o out.pdf \
  --sample-interval 0.33 \
  --temporal-frames 5 \
  --stable-frames 2 \
  --min-gap 0.5
```

### Slow Transition Videos (Long pauses)

```bash
yt-sheet2pdf --url "..." -o out.pdf \
  --sample-interval 0.7 \
  --hash-th 12 \
  --min-gap 2.0
```

### Videos without Cursor

```bash
yt-sheet2pdf --url "..." -o out.pdf --cursor off --cursor-remove none
```

### Videos with Red Cursor

```bash
yt-sheet2pdf --url "..." -o out.pdf --cursor red
```
