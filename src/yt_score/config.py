"""Configuration dataclasses for yt_score pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class PreprocessConfig:
    """Image preprocessing settings for OMR input."""

    upscale_factor: int = 2
    denoise_h: int = 10
    denoise_template_window: int = 7
    denoise_search_window: int = 21
    clahe_clip_limit: float = 2.0
    clahe_tile_size: int = 8
    adaptive_block_size: int = 15
    adaptive_c: int = 6
    # Auto-invert dark backgrounds (mean < threshold → invert)
    invert_threshold: int = 128


@dataclass(frozen=True)
class AudiverisConfig:
    """Audiveris CLI settings."""

    java_path: str = ""
    audiveris_app_path: str = "/Applications/Audiveris.app"
    # Extra JVM flags
    jvm_flags: list[str] = field(default_factory=lambda: ["--enable-native-access=ALL-UNNAMED"])


@dataclass(frozen=True)
class ClassifierConfig:
    """Notehead classifier thresholds."""

    # x-notehead: endpoints >= min_x_endpoints AND ...
    min_x_endpoints: int = 4
    # circularity below this + high endpoints → x
    max_x_circularity: float = 0.35
    # open circle: circularity above this + low fill
    min_circle_circularity: float = 0.7
    max_circle_fill: float = 0.4
    # diamond: low fill + high endpoints
    max_diamond_fill: float = 0.35
    min_diamond_endpoints: int = 4
    # ROI padding around Audiveris head bounds (pixels in composite space)
    roi_padding: int = 5


@dataclass
class PipelineConfig:
    """Top-level pipeline configuration."""

    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    audiveris: AudiverisConfig = field(default_factory=AudiverisConfig)
    classifier: ClassifierConfig = field(default_factory=ClassifierConfig)

    # Compose settings
    strips_per_page: int = 6
    strip_gap_px: int = 20

    # Output
    output_dir: Path = Path(".")
    keep_intermediates: bool = False

    # LilyPond rendering
    render_lilypond: bool = False
    title: str = ""


# Notehead type → drum instrument mapping per staff position
# This maps (staff_position, notehead_shape) → (instrument_name, midi_note)
#
# Audiveris pitch: 0 = middle line, odd = line, even = space
# Lines (odd):  +5=top, +3=4th, +1=3rd(mid), -1=2nd, -3=bottom, -5=below, -7=far below
# Spaces (even): +6=above top, +4=top space, +2=3rd space, 0=2nd space, -2=1st space, -4=below bottom, -6=far below
DRUM_MAPPING: dict[tuple[int, str], tuple[str, int]] = {
    # === ABOVE STAFF (crash/splash/china) ===
    # Ledger above (+9, +8)
    (9, "x"): ("Crash Cymbal", 49),
    (9, "diamond"): ("Crash Cymbal", 49),
    (8, "x"): ("Crash Cymbal", 49),
    (8, "diamond"): ("Crash Cymbal", 49),

    # Crash area (+7 line, +6 space — above top line)
    (7, "x"): ("Crash Cymbal", 49),
    (7, "diamond"): ("Crash Cymbal", 49),
    (7, "open_circle"): ("China Cymbal", 52),
    (6, "x"): ("Crash Cymbal", 49),
    (6, "oval"): ("Crash Cymbal", 49),

    # === TOP LINE / HI-HAT (+5 line, +4 space) ===
    (5, "x"): ("Closed Hi-Hat", 42),
    (5, "open_circle"): ("Open Hi-Hat", 46),
    (5, "oval"): ("Closed Hi-Hat", 42),  # fallback
    (4, "x"): ("Closed Hi-Hat", 42),
    (4, "open_circle"): ("Open Hi-Hat", 46),
    (4, "oval"): ("Ride Cymbal", 51),

    # === 4TH LINE / RIDE (+3 line, +2 space) ===
    (3, "x"): ("Closed Hi-Hat", 42),
    (3, "open_circle"): ("Open Hi-Hat", 46),
    (3, "oval"): ("Ride Cymbal", 51),
    (2, "x"): ("Ride Cymbal", 51),
    (2, "oval"): ("High Tom", 50),

    # === 3RD LINE (MIDDLE) / HIGH TOM (+1 line, 0 space) ===
    (1, "x"): ("Ride Cymbal", 51),
    (1, "diamond"): ("Ride Bell", 53),
    (1, "oval"): ("High Tom", 50),
    (0, "x"): ("Ride Cymbal", 51),
    (0, "oval"): ("High-Mid Tom", 48),

    # === 2ND LINE / SNARE (-1 line, -2 space) ===
    (-1, "x"): ("Cross-Stick", 37),
    (-1, "oval"): ("Snare Drum", 38),
    (-1, "ghost"): ("Snare Ghost", 38),  # lower velocity
    (-2, "x"): ("Cross-Stick", 37),
    (-2, "oval"): ("Snare Drum", 38),

    # === BOTTOM LINE / FLOOR TOM (-3 line, -4 space) ===
    (-3, "x"): ("Floor Tom Cross-Stick", 41),
    (-3, "oval"): ("Low-Mid Tom", 47),
    (-4, "x"): ("Floor Tom Cross-Stick", 41),
    (-4, "oval"): ("Low Floor Tom", 41),

    # === BELOW STAFF / BASS DRUM (-5 line, -6 space) ===
    (-5, "x"): ("Bass Drum Cross-Stick", 36),
    (-5, "oval"): ("Bass Drum", 36),
    (-6, "x"): ("Hi-Hat Pedal", 44),
    (-6, "oval"): ("Bass Drum", 36),

    # === FAR BELOW STAFF / HI-HAT PEDAL (-7 line, -8 space) ===
    (-7, "x"): ("Hi-Hat Pedal", 44),
    (-7, "oval"): ("Bass Drum", 36),
    (-8, "x"): ("Hi-Hat Pedal", 44),
    (-8, "oval"): ("Bass Drum", 36),
}
