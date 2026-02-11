"""Reconciliation engine: merge Audiveris structure + OpenCV head classification.

Takes:
- Audiveris MusicXML (.mxl) for timing/structure
- OpenCV-classified noteheads for correct head types
- Audiveris .omr structural data for coordinate mapping

Produces:
- Corrected MusicXML with proper drum notehead types
- Summary statistics
"""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from typing import Iterator

from yt_score.audiveris_parser import Bounds, SheetAnalysis
from yt_score.config import DRUM_MAPPING
from yt_score.head_classifier import ClassifiedHead, HeadType

logger = logging.getLogger(__name__)


@dataclass
class DrumEvent:
    """A single drum note event in the reconciled model."""

    measure: int
    voice: int
    onset: float  # in divisions
    duration: float

    staff_position: int  # pitch from Audiveris
    head_type: HeadType
    confidence: float

    # Mapped drum instrument
    instrument_name: str = ""
    midi_note: int = 0

    # Source coordinates (composite image space)
    bounds: Bounds | None = None


@dataclass
class ReconciliationResult:
    """Output of the reconciliation process."""

    events: list[DrumEvent] = field(default_factory=list)
    corrected_xml: str = ""
    corrected_mxl_path: Path | None = None

    # Statistics
    total_notes: int = 0
    x_heads_found: int = 0
    oval_heads_found: int = 0
    other_heads_found: int = 0
    notes_reclassified: int = 0

    # Per-instrument counts
    instrument_counts: dict[str, int] = field(default_factory=dict)


def _load_musicxml(mxl_path: Path) -> tuple[ET.ElementTree, str]:
    """Load MusicXML from .mxl (compressed) file.

    Returns:
        (parsed tree, raw XML string)
    """
    with zipfile.ZipFile(mxl_path) as z:
        for name in z.namelist():
            if name.endswith(".xml") and not name.startswith("META-INF"):
                with z.open(name) as f:
                    raw = f.read().decode("utf-8")
                    tree = ET.ElementTree(ET.fromstring(raw))
                    return tree, raw

    raise ValueError(f"No MusicXML found in {mxl_path}")


def _get_namespace(root: ET.Element) -> str:
    """Extract XML namespace prefix if present."""
    if root.tag.startswith("{"):
        return root.tag.split("}")[0] + "}"
    return ""


def _map_drum_instrument(pitch: int, head_type: HeadType) -> tuple[str, int]:
    """Map (staff_position, head_type) to drum instrument.

    Returns:
        (instrument_name, midi_note)
    """
    key = (pitch, head_type.value)
    if key in DRUM_MAPPING:
        return DRUM_MAPPING[key]

    # Fallback: try just the pitch with oval
    fallback_key = (pitch, "oval")
    if fallback_key in DRUM_MAPPING:
        name, midi = DRUM_MAPPING[fallback_key]
        return f"{name} (fallback)", midi

    return f"Unknown (pos={pitch}, type={head_type.value})", 0


def reconcile(
    mxl_path: Path,
    analysis: SheetAnalysis,
    classified_heads: list[ClassifiedHead],
) -> ReconciliationResult:
    """Reconcile Audiveris MusicXML with OpenCV head classifications.

    Strategy: Match MusicXML notes to classified heads by sequential order.
    Both come from the same Audiveris analysis, so the note order corresponds
    to head detection order (sorted by system → x-position).
    """
    result = ReconciliationResult()

    tree, raw_xml = _load_musicxml(mxl_path)
    root_el = tree.getroot()
    assert root_el is not None, "Failed to parse MusicXML"
    ns = _get_namespace(root_el)

    # Sort classified heads by (staff, x-position) to match MusicXML note order
    sorted_heads = sorted(classified_heads, key=lambda h: (h.staff, h.bounds.x))
    head_iter = iter(sorted_heads)

    for part in root_el.findall(f"{ns}part"):
        _process_part_sequential(part, ns, head_iter, result)

    remaining = list(head_iter)
    if remaining:
        yield_pct = result.total_notes / (result.total_notes + len(remaining)) * 100
        logger.warning(
            "Head-note mismatch: %d classified heads unused (%d heads total, %d MusicXML notes, %.0f%% yield). "
            "Audiveris failed to assemble some detected heads into notes.",
            len(remaining), len(classified_heads), result.total_notes, yield_pct,
        )

    result.corrected_xml = ET.tostring(root_el, encoding="unicode", xml_declaration=True)

    logger.info(
        "Reconciled: %d notes total, %d x-heads, %d ovals, %d reclassified, instruments: %s",
        result.total_notes,
        result.x_heads_found,
        result.oval_heads_found,
        result.notes_reclassified,
        dict(sorted(result.instrument_counts.items(), key=lambda x: -x[1])[:8]),
    )

    return result



def _process_part_sequential(
    part: ET.Element,
    ns: str,
    head_iter: Iterator[ClassifiedHead],
    result: ReconciliationResult,
) -> None:
    """Process MusicXML part, matching notes to classified heads sequentially."""
    for measure in part.findall(f"{ns}measure"):
        for note in measure.findall(f"{ns}note"):
            if note.find(f"{ns}rest") is not None:
                continue

            result.total_notes += 1

            head = next(head_iter, None)
            if head is None:
                result.oval_heads_found += 1
                continue

            _apply_head_type(note, ns, head.head_type)

            inst_name, midi_note = _map_drum_instrument(head.pitch, head.head_type)
            result.instrument_counts[inst_name] = (
                result.instrument_counts.get(inst_name, 0) + 1
            )

            if head.head_type == HeadType.X:
                result.x_heads_found += 1
            elif head.head_type == HeadType.OVAL:
                result.oval_heads_found += 1
            else:
                result.other_heads_found += 1

            result.notes_reclassified += 1



def _apply_head_type(note: ET.Element, ns: str, head_type: HeadType) -> None:
    """Apply the classified head type to a MusicXML note element."""
    # MusicXML notehead values
    type_map = {
        HeadType.X: "x",
        HeadType.OVAL: "normal",
        HeadType.OPEN_CIRCLE: "circle-x",
        HeadType.DIAMOND: "diamond",
        HeadType.GHOST: "normal",  # ghost = normal + parentheses
    }

    mxml_type = type_map.get(head_type, "normal")

    # Find or create <notehead> element
    notehead = note.find(f"{ns}notehead")
    if notehead is None:
        notehead = ET.SubElement(note, "notehead")

    notehead.text = mxml_type

    # For unpitched notes, ensure we have the right structure
    # Convert pitched notes to unpitched for percussion
    pitched = note.find(f"{ns}pitch")
    unpitched = note.find(f"{ns}unpitched")

    if pitched is not None and unpitched is None:
        # Convert <pitch> to <unpitched> for drum notation
        step = pitched.find(f"{ns}step")
        octave = pitched.find(f"{ns}octave")
        if step is not None and octave is not None:
            unp = ET.SubElement(note, "unpitched")
            ds = ET.SubElement(unp, "display-step")
            ds.text = step.text
            do = ET.SubElement(unp, "display-octave")
            do.text = octave.text
            note.remove(pitched)


def save_corrected_mxl(
    result: ReconciliationResult,
    output_path: Path,
) -> Path:
    """Save corrected MusicXML as .mxl (compressed)."""
    output_path = Path(output_path)

    # Write as compressed MusicXML (.mxl)
    with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as z:
        # META-INF/container.xml
        container = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<container>\n'
            '  <rootfiles>\n'
            '    <rootfile full-path="score.xml"/>\n'
            '  </rootfiles>\n'
            '</container>'
        )
        z.writestr("META-INF/container.xml", container)
        z.writestr("score.xml", result.corrected_xml)

    logger.info("Saved corrected MusicXML: %s", output_path)
    result.corrected_mxl_path = output_path
    return output_path
