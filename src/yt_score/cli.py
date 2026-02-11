"""CLI entry point for yt-score hybrid OMR pipeline."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from yt_score.audiveris_parser import parse_omr
from yt_score.config import (
    AudiverisConfig,
    ClassifierConfig,
    PipelineConfig,
    PreprocessConfig,
)
from yt_score.head_classifier import HeadType, classify_all_heads
from yt_score.omr import run_audiveris
from yt_score.preprocess import compose_page, preprocess_strips
from yt_score.lilypond_writer import render_pdf, write_lilypond
from yt_score.reconciler import reconcile, save_corrected_mxl

logger = logging.getLogger("yt_score")


def run_pipeline(
    strip_paths: list[Path],
    output_dir: Path,
    cfg: PipelineConfig | None = None,
) -> dict[str, object]:
    """Run the full hybrid OMR pipeline.

    Steps:
    1. Preprocess strips (upscale, denoise, binarize)
    2. Compose into page image
    3. Run Audiveris for structural analysis
    4. Parse .omr for head coordinates
    5. Classify noteheads with OpenCV
    6. Reconcile → corrected MusicXML

    Args:
        strip_paths: Paths to strip images (from yt_sheet extraction).
        output_dir: Where to write all outputs.
        cfg: Pipeline configuration.

    Returns:
        Dict with result summary and output paths.
    """
    import cv2

    cfg = cfg or PipelineConfig()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Preprocess strips
    logger.info("Step 1: Preprocessing %d strips...", len(strip_paths))
    pp_dir = output_dir / "preprocessed"
    pp_paths = preprocess_strips(strip_paths, pp_dir, cfg.preprocess)

    # 2. Compose page
    logger.info("Step 2: Composing page image...")
    page_path = output_dir / "page.png"
    compose_page(pp_paths, page_path, gap=cfg.strip_gap_px)

    # 3. Run Audiveris
    logger.info("Step 3: Running Audiveris OMR...")
    aud_dir = output_dir / "audiveris"
    aud_outputs = run_audiveris(page_path, aud_dir, cfg.audiveris)

    if "omr" not in aud_outputs:
        logger.error("Audiveris failed to produce .omr output")
        return {"error": "Audiveris failed"}

    if "mxl" not in aud_outputs:
        logger.error("Audiveris failed to produce .mxl output")
        return {"error": "Audiveris export failed"}

    # 4. Parse .omr structure
    logger.info("Step 4: Parsing Audiveris structural data...")
    analysis = parse_omr(aud_outputs["omr"])
    logger.info(
        "  Image: %dx%d, interline: %dpx, staffs: %d, heads: %d",
        analysis.width, analysis.height, analysis.interline,
        len(analysis.staffs), len(analysis.heads),
    )

    # 5. Classify noteheads
    logger.info("Step 5: Classifying noteheads with OpenCV...")
    page_img = cv2.imread(str(page_path), cv2.IMREAD_GRAYSCALE)
    if page_img is None:
        return {"error": f"Cannot read page image: {page_path}"}

    classified = classify_all_heads(page_img, analysis, cfg.classifier)

    # Summary
    type_counts = {}
    for ch in classified:
        t = ch.head_type.value
        type_counts[t] = type_counts.get(t, 0) + 1
    logger.info("  Classification: %s", type_counts)

    # 6. Reconcile
    logger.info("Step 6: Reconciling Audiveris + OpenCV → corrected MusicXML...")
    rec_result = reconcile(aud_outputs["mxl"], analysis, classified)

    # Save corrected output
    corrected_path = output_dir / "corrected.mxl"
    save_corrected_mxl(rec_result, corrected_path)

    # Also save corrected XML (uncompressed) for debugging
    xml_path = output_dir / "corrected.xml"
    xml_path.write_text(rec_result.corrected_xml, encoding="utf-8")

    # 7. LilyPond generation + PDF rendering
    ly_path = None
    pdf_path = None
    if cfg.render_lilypond:
        logger.info("Step 7: Generating LilyPond + rendering PDF...")
        ly_path = write_lilypond(corrected_path, output_dir / "drums.ly", title=cfg.title)
        pdf_path = render_pdf(ly_path, output_dir)

    summary: dict[str, object] = {
        "strips": len(strip_paths),
        "total_notes": rec_result.total_notes,
        "x_heads": rec_result.x_heads_found,
        "oval_heads": rec_result.oval_heads_found,
        "other_heads": rec_result.other_heads_found,
        "reclassified": rec_result.notes_reclassified,
        "instruments": rec_result.instrument_counts,
        "output_mxl": str(corrected_path),
        "output_xml": str(xml_path),
    }
    if ly_path:
        summary["output_ly"] = str(ly_path)
    if pdf_path:
        summary["output_pdf"] = str(pdf_path)

    logger.info("Pipeline complete: %s", summary)
    return summary


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="yt-score",
        description="Hybrid OMR pipeline for drum notation (Audiveris + OpenCV)",
    )
    parser.add_argument(
        "strips",
        nargs="+",
        type=Path,
        help="Strip image files (PNG) or directory containing them",
    )
    parser.add_argument(
        "-o", "--output",
        type=Path,
        required=True,
        help="Output directory for results",
    )
    parser.add_argument(
        "--strips-per-page",
        type=int,
        default=6,
        help="Number of strips per page (default: 6)",
    )
    parser.add_argument(
        "--java-path",
        type=str,
        default="",
        help="Path to Java binary (auto-detected if not set)",
    )
    parser.add_argument(
        "--audiveris-path",
        type=str,
        default="/Applications/Audiveris.app",
        help="Path to Audiveris.app",
    )
    parser.add_argument(
        "--keep-intermediates",
        action="store_true",
        help="Keep intermediate files (preprocessed images, etc.)",
    )
    parser.add_argument(
        "--lilypond",
        action="store_true",
        help="Generate LilyPond source and render PDF",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="",
        help="Title for LilyPond output",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Verbose logging",
    )

    args = parser.parse_args(argv)

    # Configure logging
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-5s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    # Resolve strip paths
    strip_paths: list[Path] = []
    for p in args.strips:
        if p.is_dir():
            strip_paths.extend(sorted(p.glob("*.png")))
        elif p.is_file():
            strip_paths.append(p)
        else:
            logger.warning("Skipping non-existent path: %s", p)

    if not strip_paths:
        logger.error("No strip images found")
        sys.exit(1)

    logger.info("Found %d strip images", len(strip_paths))

    # Build config
    cfg = PipelineConfig(
        audiveris=AudiverisConfig(
            java_path=args.java_path,
            audiveris_app_path=args.audiveris_path,
        ),
        strips_per_page=args.strips_per_page,
        keep_intermediates=args.keep_intermediates,
        render_lilypond=args.lilypond,
        title=args.title,
    )

    # Process in pages
    all_results = []
    for page_idx in range(0, len(strip_paths), cfg.strips_per_page):
        page_strips = strip_paths[page_idx : page_idx + cfg.strips_per_page]
        page_num = page_idx // cfg.strips_per_page + 1
        page_dir = args.output / f"page_{page_num:03d}"

        logger.info(
            "Processing page %d (%d strips: %s...)",
            page_num, len(page_strips), page_strips[0].name,
        )

        result = run_pipeline(page_strips, page_dir, cfg)
        result["page"] = page_num
        all_results.append(result)

    # Print summary
    print("\n" + "=" * 60)
    print("  yt-score — Hybrid OMR Results")
    print("=" * 60)
    for r in all_results:
        if "error" in r:
            print(f"  Page {r.get('page', '?')}: ERROR — {r['error']}")
        else:
            print(
                f"  Page {r.get('page', '?')}: "
                f"{r['total_notes']} notes "
                f"({r['x_heads']} x-heads, {r['oval_heads']} ovals, "
                f"{r['other_heads']} other)"
            )
            if r.get("instruments"):
                for inst, count in sorted(r["instruments"].items(), key=lambda x: -x[1])[:5]:
                    print(f"    {inst}: {count}")
    print("=" * 60)


if __name__ == "__main__":
    main()
