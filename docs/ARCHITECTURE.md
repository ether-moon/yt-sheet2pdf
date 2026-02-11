# Architecture & Design Decisions

> This document outlines the internal algorithms and design rationale for the yt-sheet2pdf pipeline.

> Source code is organized into modules within the `src/yt_sheet/` package.

## 1. Problem Definition

YouTube playalong videos (drums, piano, etc.) display sheet music as an overlay at the bottom. However, since video is a time-continuous medium, it's inconvenient for printing or static study.

**Core Challenges:**

1. Automatically isolate the sheet music region at the bottom of the video.
2. Accurately detect "page turn points" (deduplication).
3. Remove the **playback cursor (green/red vertical line)** that moves across the sheet music.
4. Generate high-quality, printable PDFs.

## 2. Target Video Types

### Prerequisites

- Sheet music is displayed in a consistent layout at the **bottom ~20-25%** of the video frame.
- Sheet music exists in a **static state per page (segment)** (continuous scrolling requires a different approach).
- The top section contains multicam or performance footage (high motion).
- A green or red progress line moves across the sheet music.

## 3. Pipeline Details

### 3.1 Acquiring Input Video

**YouTube (`--url`)**

Uses the yt-dlp Python API with the following format selection priority:

```
1. bestvideo[ext=mp4][height>=1080] + bestaudio[ext=m4a]
2. bestvideo[ext=mp4] + bestaudio[ext=m4a]
3. best[ext=mp4]
4. best
```

- `merge_output_format=mp4` (requires ffmpeg)
- Output: `<workdir>/input.<ext>`

> **Why prioritize high resolution?** Staff lines and stems are high-frequency components that easily blur at low resolutions or bitrates. Prioritizing 1080p+ mp4 ensures sufficient resolution remains after cropping.

**Local (`--input`)**

Opened directly with OpenCV.

### 3.2 ROI Auto-Detection (auto-crop)

**Purpose:** Since movement from the performer or drums in the top section interferes with scene transition detection, only the sheet music ROI should be cropped and analyzed.

**Algorithm (performed once on the first frame):**

```
1. Resize first frame (width ≤ 1280)
2. Target only the area below search_y0
3. Adaptive threshold (binarization, invert)
4. MORPH_OPEN with horizontal kernel → emphasize "long horizontal lines (staff lines)"
5. Contour bbox filtering:
   - Width ≥ 40% of total width
   - Height ≤ 8% of ROI height
   - At least 4 lines must pass
6. Bbox union → form staff bbox
7. Add top/bottom padding based on staff bbox height
8. Use full-width for horizontal dimension
```

**Failure Strategy:** Fall back to the bottom 25% if auto-crop fails.

### 3.3 Page Extraction (State Machine + diff + pHash)

#### Sampling

Instead of processing every frame, evaluations are performed only at `sample_interval` steps. This benefits both performance and stability.

#### Preprocessing for Analysis

```
ROI → grayscale → apply ignore-band → Gaussian blur
  ├── For diff: Resize to width=diff_width
  └── For hash: Calculate pHash (32×32 → DCT → 8×8 → median → 64-bit)
```

#### diff_ratio Calculation

```
absdiff(prev, cur) → threshold(pixel_diff_th) → morphology open → change pixel ratio (0~1)
```

#### pHash (64-bit perceptual hash)

```
ROI(gray) → 32×32 resize → DCT → top-left 8×8 → generate bits based on median
→ Determine "content change" by Hamming distance (dist) from the last saved page
```

> **Why a two-stage diff + pHash structure?** diff alone cannot distinguish between cursor movement and page transitions. A structure that uses diff to find "transition/stable intervals" and pHash to verify "if the actual content has changed" is more stable.

#### State Machine

```
                  r > motion_th
  [idle] ─────────────────────────► [moving]
    │                                   │
    │    dist≥hash_th                   │ r < stable_th
    │    r<stable_th     ┌──────────────┘ × stable_frames consecutive
    │    gap≥min_gap     │
    ▼                    ▼
  [save]◄──────────── [stable]
  (fallback)           dist≥hash_th AND gap≥min_gap → [save]
```

- **moving** entry: `r > motion_th`
- **stable** entry: `r < stable_th` for `stable_frames` consecutive times
- **capture** condition: `pHash dist ≥ hash_th` AND `gap ≥ min_gap`
- **fallback**: Even if motion isn't detected, save if dist/r/gap conditions are met.

### 3.4 Cursor Processing (Core)

The cursor is a small area but moves continuously, causing fluctuations in diff/hash. We handle this by **separating "change detection (analysis)" from the "final output image."**

#### HSV Mask Generation

| Cursor Color | Hue Range | S, V |
|--------------|-----------|------|
| green | 40 ~ 90 | ≥ 80 |
| red | 0 ~ 10, 170 ~ 179 | ≥ 80 |

**False Positive Prevention Filters:**

- Mask area > `max_area_ratio` → ignore
- Vertical length < `min_height_ratio` → ignore (logos/icons)
- Horizontal width > `max_width_ratio` → ignore (large areas)

#### Mode Comparison

| | `inpaint` | `temporal` (default) |
|---|-----------|-------------------|
| **Principle** | Frame-by-frame `cv2.inpaint(INPAINT_TELEA)` | Median synthesis of N frames in stable interval |
| **For Analysis** | Use inpainted image as-is | Overwrite cursor with white (255) |
| **For Output** | Use inpainted image as-is | Median synthesis + ghosting inpaint |
| **Pros** | Simple implementation, works with scrolling | Closer to actual original data restoration |
| **Cons** | Estimated restoration might look awkward on staff/notes | Requires static page intervals |

> **Why is temporal the default?** While inpaint is an "estimation," temporal median is closer to "actual data restoration." Since the cursor is an outlier that changes position along the time axis, it naturally disappears in the median. The result is much more natural for complex images like sheet music.

### 3.5 PDF Generation

- Lossless embedding of images into PDF using `img2pdf`.
- `page-size=none`: Image size = page size.
- `page-size=a4|letter`: Fit to specified size.
- `page-orient=auto`: Determined by the aspect ratio of the first image.

## 4. Architecture Decision Records (ADR)

### ADR-1: Scene transition detection alone fails

**Context:** Initially attempted scene cut detection based on full frames.

**Problem:** Performer movement in the top section looks like scene transitions, or the moving cursor at the bottom makes it appear as if "transitions are constantly occurring."

**Decision:** Isolate only the sheet music via ROI and analyze after removing or mitigating cursor influence.

### ADR-2: diff alone makes "when to save" unstable

**Context:** Attempted page extraction using only diff-based change detection.

**Problem:** diff is sensitive to motion but cannot distinguish between "page transition vs. cursor movement."

**Decision:** Adopt a two-stage structure: diff (detect transition/stable intervals) + pHash (verify content change).

### ADR-3: Analysis images and output images must be separated

**Context:** Performed both analysis and output using a single cursor-processed image.

**Problem:** Analysis aims for "stable judgment" (maximum cursor removal), while output aims for "readability/quality" (natural restoration).

**Decision:** Adopt a dual structure in temporal mode: white masking (for analysis) + median synthesis (for output).

### ADR-4: inpaint is 'estimation', not 'restoration'

**Context:** Used only OpenCV inpaint for cursor removal.

**Problem:** Sheet music has many thin lines and structures, so filling them with inpaint can look awkward. Conversely, in static page intervals, original pixels for the same position exist in other frames.

**Decision:** Adopt temporal median as the default. Inpaint serves a supporting/fallback role.

### ADR-5: ignore-band is a safety measure for "small UI/watermarks"

**Context:** Page numbers at edges, watermarks, or bottom margin fluctuations cause jitter in hash/diff.

**Decision:** Ignore edges only during analysis while maintaining the original for the output image.

## 5. Limitations and Future Extensions

### 5.1 Continuous Scrolling Sheet Music

Temporal median may blur due to the movement of the background itself. Alternatives:

- (A) Shift focus to inpaint.
- (B) Frame stitching (ORB/SIFT based) → long sheet music image → pagination.

### 5.2 ROI Automation Improvements

Currently uses a "staff horizontal line" centered heuristic. Improvement directions:

- Bottom area weighting + staff line density scoring.
- Lightweight ML classifier based on text/staff patterns.

### 5.3 Batch Processing

Currently handles one URL at a time. Can be extended to support manifest file input, parallel processing, and bundling results into zip/pdf.
