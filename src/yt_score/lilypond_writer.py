"""Generate LilyPond drum-mode source from corrected MusicXML.

Takes corrected .mxl (with proper notehead types) and produces a .ly file
that can be compiled to PDF with `lilypond`.
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import music21

logger = logging.getLogger(__name__)

DISPLAY_TO_LILY: dict[tuple[str, int, str], str] = {
    # (displayStep, displayOctave, notehead) → LilyPond drum name
    # Above staff — cymbals
    ("G", 5, "normal"): "cymc",
    ("A", 5, "x"): "cymr",      # ride
    ("A", 5, "normal"): "cymr",
    # Top line area — hi-hat
    ("G", 5, "x"): "hh",
    ("F", 5, "x"): "hh",
    ("G", 4, "x"): "hh",
    ("G", 5, "circle-x"): "hho",
    ("F", 5, "circle-x"): "hho",
    # Ride position
    ("F", 5, "normal"): "cymr",
    ("E", 5, "normal"): "tommh",  # high-mid tom
    # Hi-hat / ride line
    ("C", 5, "x"): "hh",
    ("C", 5, "circle-x"): "hho",
    ("C", 5, "normal"): "cymr",
    ("B", 4, "x"): "hh",
    ("B", 4, "normal"): "cymr",
    # High tom
    ("D", 5, "normal"): "tomh",
    ("D", 5, "x"): "cymr",
    ("E", 5, "x"): "cymr",
    # Tom area
    ("A", 4, "x"): "cymr",
    ("A", 4, "normal"): "tomh",
    # Snare
    ("E", 4, "normal"): "sn",
    ("E", 4, "x"): "ss",         # side stick / cross-stick
    ("E", 4, "circle-x"): "ss",
    ("F", 4, "normal"): "sn",
    ("F", 4, "x"): "ss",
    # Low tom / floor tom
    ("D", 4, "normal"): "tomml",
    ("D", 4, "x"): "ss",
    ("C", 4, "normal"): "toml",
    ("C", 4, "x"): "ss",
    # Bass drum
    ("A", 3, "normal"): "bd",
    ("A", 3, "x"): "bd",
    ("B", 3, "normal"): "bd",
    # Hi-hat pedal
    ("D", 3, "x"): "hhp",
    ("D", 3, "normal"): "bd",
    ("F", 3, "x"): "hhp",
}

DURATION_MAP = {
    "whole": "1",
    "half": "2",
    "quarter": "4",
    "eighth": "8",
    "16th": "16",
    "32nd": "32",
    "64th": "64",
}

LILY_DRUM_NAMES = {
    "hh": "hihat",
    "hho": "openhihat",
    "hhp": "pedalhihat",
    "cymc": "crashcymbal",
    "cymr": "ridecymbal",
    "sn": "snare",
    "ss": "sidestick",
    "tomh": "hightom",
    "tommh": "himidtom",
    "tomml": "lowmidtom",
    "toml": "lowtom",
    "bd": "bassdrum",
}


def _note_to_lily_drum(note: music21.note.Unpitched) -> str | None:
    ds = getattr(note, "displayStep", None)
    do = getattr(note, "displayOctave", None)
    nh = getattr(note, "notehead", "normal") or "normal"
    if ds is None or do is None:
        return None

    key = (ds, int(do), nh)
    if key in DISPLAY_TO_LILY:
        return DISPLAY_TO_LILY[key]

    fallback = (ds, int(do), "normal")
    if fallback in DISPLAY_TO_LILY:
        return DISPLAY_TO_LILY[fallback]

    logger.debug("Unmapped drum note: step=%s oct=%s head=%s", ds, do, nh)
    return None


def _duration_to_lily(note: music21.note.GeneralNote) -> str:
    dur_type = note.duration.type
    base = DURATION_MAP.get(dur_type, "4")
    dots = note.duration.dots
    return base + "." * dots


def score_to_lilypond(mxl_path: Path, title: str = "") -> str:
    import music21  # lazy import: optional dependency (pip install yt-sheet2pdf[omr])

    score = music21.converter.parse(str(mxl_path))
    if not score.parts:
        raise ValueError(f"No parts in {mxl_path}")

    part = score.parts[0]
    measures = list(part.getElementsByClass("Measure"))

    ts = None
    for m in measures:
        if m.timeSignature:
            ts = m.timeSignature
            break
    ts_str = f"{ts.numerator}/{ts.denominator}" if ts else "4/4"

    ly_measures = []
    for m in measures:
        ly_notes = []
        elements = sorted(
            list(m.notes) + list(m.getElementsByClass("Rest")),
            key=lambda e: e.offset,
        )
        for elem in elements:
            dur = _duration_to_lily(elem)
            if isinstance(elem, music21.note.Rest):
                ly_notes.append(f"r{dur}")
            elif isinstance(elem, music21.note.Unpitched):
                drum_name = _note_to_lily_drum(elem)
                if drum_name:
                    ly_notes.append(f"{drum_name}{dur}")
                else:
                    ly_notes.append(f"r{dur}")
            elif isinstance(elem, music21.chord.Chord):
                chord_names = []
                for n in elem:
                    if isinstance(n, music21.note.Unpitched):
                        dn = _note_to_lily_drum(n)
                        if dn:
                            chord_names.append(dn)
                if chord_names:
                    ly_notes.append(f"<{' '.join(chord_names)}>{dur}")
                else:
                    ly_notes.append(f"r{dur}")

        if ly_notes:
            ly_measures.append(" ".join(ly_notes))
        else:
            ly_measures.append(f"R1*{ts_str}" if ts else "R1")

    title_block = ""
    if title:
        title_block = f'\\header {{\n  title = "{title}"\n}}\n\n'

    measures_body = "\n    ".join(
        f"{m} |" for m in ly_measures
    )

    return (
        f'\\version "2.24.0"\n\n'
        f"{title_block}"
        f"\\score {{\n"
        f"  \\new DrumStaff {{\n"
        f"    \\drummode {{\n"
        f"      \\time {ts_str}\n"
        f"    {measures_body}\n"
        f"    }}\n"
        f"  }}\n"
        f"  \\layout {{ }}\n"
        f"  \\midi {{ }}\n"
        f"}}\n"
    )


def write_lilypond(mxl_path: Path, output_path: Path, title: str = "") -> Path:
    ly_content = score_to_lilypond(mxl_path, title)
    output_path = Path(output_path)
    output_path.write_text(ly_content, encoding="utf-8")
    logger.info("Wrote LilyPond: %s (%d bytes)", output_path, len(ly_content))
    return output_path


def render_pdf(ly_path: Path, output_dir: Path | None = None) -> Path | None:
    ly_path = Path(ly_path)
    out_dir = output_dir or ly_path.parent

    cmd = [
        "lilypond",
        f"--output={out_dir / ly_path.stem}",
        str(ly_path),
    ]
    logger.info("Rendering: %s", " ".join(cmd))

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)

    pdf_path = out_dir / f"{ly_path.stem}.pdf"
    if pdf_path.exists():
        logger.info("PDF rendered: %s (%.1f KB)", pdf_path, pdf_path.stat().st_size / 1024)
        return pdf_path

    logger.error("LilyPond failed: %s", result.stderr[-1000:] if result.stderr else "(no stderr)")
    return None
