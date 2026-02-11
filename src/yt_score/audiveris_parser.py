"""Parse Audiveris .omr internal data for structural analysis.

Extracts from sheet#1/sheet#1.xml inside the .omr ZIP:
- Staff line geometry (y-coordinates per staff)
- System/measure layout
- Head inter elements (bounding boxes, pitch, staff)
- Stem, beam, barline inters
- Free (unrecognized) glyph IDs
- Scale (interline distance)
"""

from __future__ import annotations

import logging
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class Bounds:
    """Pixel bounding box in composite image space."""

    x: int
    y: int
    w: int
    h: int

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2

    @property
    def area(self) -> int:
        return self.w * self.h


@dataclass
class HeadInter:
    """An Audiveris-detected notehead with geometry."""

    id: int
    pitch: int  # staff position: +5=above, +3=top line, -5=bottom
    shape: str  # e.g. NOTEHEAD_VOID, NOTEHEAD_BLACK
    staff: int  # staff number (1-based)
    bounds: Bounds
    grade: float = 0.0
    ctx_grade: float = 0.0
    glyph: int = 0


@dataclass
class StemInter:
    """An Audiveris-detected stem."""

    id: int
    bounds: Bounds
    grade: float = 0.0


@dataclass
class StaffGeometry:
    """Staff line positions."""

    id: int
    line_ys: list[float]  # 5 y-coordinates (top to bottom)
    left: int = 0
    right: int = 0

    @property
    def interline(self) -> float:
        """Average distance between consecutive staff lines."""
        if len(self.line_ys) < 2:
            return 0
        diffs = [self.line_ys[i + 1] - self.line_ys[i] for i in range(len(self.line_ys) - 1)]
        return sum(diffs) / len(diffs)

    @property
    def top(self) -> float:
        return self.line_ys[0] if self.line_ys else 0

    @property
    def bottom(self) -> float:
        return self.line_ys[-1] if self.line_ys else 0


@dataclass
class MeasureInfo:
    """Basic measure layout info."""

    id: str
    part_id: str = ""
    # Right barline x position (if available)
    right_barline_x: int | None = None


@dataclass
class SystemInfo:
    """A system (horizontal group of staves)."""

    id: int
    staffs: list[StaffGeometry] = field(default_factory=list)
    measures: list[MeasureInfo] = field(default_factory=list)


@dataclass
class SheetAnalysis:
    """Complete structural analysis of one Audiveris sheet."""

    # Image dimensions
    width: int = 0
    height: int = 0

    # Scale
    interline: int = 0  # main interline distance in pixels
    line_thickness: int = 0

    # Structure
    systems: list[SystemInfo] = field(default_factory=list)
    staffs: dict[int, StaffGeometry] = field(default_factory=dict)

    # Detected inters
    heads: list[HeadInter] = field(default_factory=list)
    stems: list[StemInter] = field(default_factory=list)

    # Shapes summary
    shape_counts: dict[str, int] = field(default_factory=dict)

    # Free (unrecognized) glyphs
    free_glyph_ids: list[int] = field(default_factory=list)

    # Has percussion clef?
    has_percussion_clef: bool = False


def parse_omr(omr_path: str | Path) -> SheetAnalysis:
    """Parse an Audiveris .omr file and extract structural data.

    Args:
        omr_path: Path to the .omr file (ZIP archive).

    Returns:
        SheetAnalysis with all extracted structural information.
    """
    omr_path = Path(omr_path)
    if not omr_path.exists():
        raise FileNotFoundError(f"OMR file not found: {omr_path}")

    with zipfile.ZipFile(omr_path) as z:
        # Find the sheet XML
        sheet_xml_name = None
        for name in z.namelist():
            if name.endswith(".xml") and "sheet" in name:
                sheet_xml_name = name
                break

        if not sheet_xml_name:
            raise ValueError(f"No sheet XML found in {omr_path}")

        with z.open(sheet_xml_name) as f:
            content = f.read().decode("utf-8")

    return _parse_sheet_xml(content)


def _parse_sheet_xml(content: str) -> SheetAnalysis:
    """Parse the sheet XML content into a SheetAnalysis."""
    analysis = SheetAnalysis()

    # Image dimensions
    m = re.search(r'<picture\s+width="(\d+)"\s+height="(\d+)"', content)
    if m:
        analysis.width = int(m.group(1))
        analysis.height = int(m.group(2))

    # Scale
    m = re.search(r'<interline\s+[^>]*main="(\d+)"', content)
    if m:
        analysis.interline = int(m.group(1))

    m = re.search(r'<line\s+[^>]*main="(\d+)"', content)
    if m:
        analysis.line_thickness = int(m.group(1))

    # Staff geometries
    _parse_staffs(content, analysis)

    # Detected inters (heads, stems, etc.)
    _parse_inters(content, analysis)

    # Free glyphs
    _parse_free_glyphs(content, analysis)

    # Check for percussion clef
    analysis.has_percussion_clef = "PERCUSSION_CLEF" in content

    return analysis


def _parse_staffs(content: str, analysis: SheetAnalysis) -> None:
    """Extract staff line geometries."""
    for m in re.finditer(
        r'<staff\s+id="(\d+)"[^>]*left="(\d+)"[^>]*right="(\d+)"[^>]*>.*?</staff>',
        content,
        re.DOTALL,
    ):
        staff_id = int(m.group(1))
        left = int(m.group(2))
        right = int(m.group(3))
        staff_xml = m.group()

        # Extract line y-coordinates
        line_ys: list[float] = []
        for lm in re.finditer(r'<line\s[^>]*>\s*<point\s+x="[^"]+"\s+y="([^"]+)"', staff_xml):
            line_ys.append(float(lm.group(1)))

        # Deduplicate (each line has start + end point at same y)
        unique_ys = sorted(set(round(y, 1) for y in line_ys))

        staff = StaffGeometry(id=staff_id, line_ys=unique_ys, left=left, right=right)
        analysis.staffs[staff_id] = staff


def _parse_inters(content: str, analysis: SheetAnalysis) -> None:
    """Extract inter elements (heads, stems, barlines, etc.)."""
    # Count all shapes
    for m in re.finditer(r'shape="([^"]+)"', content):
        shape = m.group(1)
        analysis.shape_counts[shape] = analysis.shape_counts.get(shape, 0) + 1

    # Parse head inters
    for m in re.finditer(
        r'<head\s+'
        r'pitch="([^"]+)"\s+'
        r'shape="([^"]+)"\s+'
        r'glyph="(\d+)"\s+'
        r'grade="([^"]+)"\s+'
        r'ctx-grade="([^"]+)"\s+'
        r'staff="(\d+)"\s+'
        r'id="(\d+)"[^>]*>\s*'
        r'<bounds\s+x="(\d+)"\s+y="(\d+)"\s+w="(\d+)"\s+h="(\d+)"/>',
        content,
    ):
        head = HeadInter(
            id=int(m.group(7)),
            pitch=int(m.group(1)),
            shape=m.group(2),
            glyph=int(m.group(3)),
            grade=float(m.group(4)),
            ctx_grade=float(m.group(5)),
            staff=int(m.group(6)),
            bounds=Bounds(
                x=int(m.group(8)),
                y=int(m.group(9)),
                w=int(m.group(10)),
                h=int(m.group(11)),
            ),
        )
        analysis.heads.append(head)

    # Parse stem inters
    for m in re.finditer(
        r'<stem\s+[^>]*grade="([^"]+)"[^>]*id="(\d+)"[^>]*>\s*'
        r'<bounds\s+x="(\d+)"\s+y="(\d+)"\s+w="(\d+)"\s+h="(\d+)"/>',
        content,
    ):
        stem = StemInter(
            id=int(m.group(2)),
            grade=float(m.group(1)),
            bounds=Bounds(
                x=int(m.group(3)),
                y=int(m.group(4)),
                w=int(m.group(5)),
                h=int(m.group(6)),
            ),
        )
        analysis.stems.append(stem)

    logger.info(
        "Parsed %d heads, %d stems, shapes: %s",
        len(analysis.heads),
        len(analysis.stems),
        dict(sorted(analysis.shape_counts.items(), key=lambda x: -x[1])[:10]),
    )


def _parse_free_glyphs(content: str, analysis: SheetAnalysis) -> None:
    """Extract free (unrecognized) glyph IDs."""
    for m in re.finditer(r"<free-glyphs>([^<]+)</free-glyphs>", content):
        ids = [int(x) for x in m.group(1).split()]
        analysis.free_glyph_ids.extend(ids)

    logger.info("Found %d free (unrecognized) glyphs", len(analysis.free_glyph_ids))
