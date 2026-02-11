"""Audiveris CLI wrapper for batch OMR processing.

Runs Audiveris in headless (batch) mode on a page image and produces
.omr (internal) + .mxl (MusicXML) output.
"""

from __future__ import annotations

import glob
import logging
import os
import subprocess
from pathlib import Path

from yt_score.config import AudiverisConfig

logger = logging.getLogger(__name__)


def _find_java(cfg: AudiverisConfig) -> str:
    """Locate the Java runtime."""
    if cfg.java_path:
        return cfg.java_path

    # Check mise-installed Java 25 first (known working)
    mise_java = os.path.expanduser("~/.local/share/mise/installs/java/25.0.1/bin/java")
    if os.path.isfile(mise_java):
        return mise_java

    # Try newer mise versions
    mise_base = os.path.expanduser("~/.local/share/mise/installs/java")
    if os.path.isdir(mise_base):
        for d in sorted(os.listdir(mise_base), reverse=True):
            candidate = os.path.join(mise_base, d, "bin", "java")
            if os.path.isfile(candidate):
                return candidate

    # System java
    return "java"


def _find_classpath(cfg: AudiverisConfig) -> str:
    """Build the classpath from Audiveris.app JARs."""
    jar_dir = os.path.join(cfg.audiveris_app_path, "Contents", "app")
    if not os.path.isdir(jar_dir):
        raise FileNotFoundError(
            f"Audiveris app not found at {jar_dir}. "
            "Install Audiveris or set audiveris_app_path."
        )

    jars = glob.glob(os.path.join(jar_dir, "*.jar"))
    if not jars:
        raise FileNotFoundError(f"No JARs found in {jar_dir}")

    return os.pathsep.join(jars)


def run_audiveris(
    image_path: str | Path,
    output_dir: str | Path,
    cfg: AudiverisConfig | None = None,
    timeout: int = 300,
) -> dict[str, Path]:
    """Run Audiveris batch OMR on an image.

    Args:
        image_path: Path to the input page image (PNG).
        output_dir: Directory for output files.
        cfg: Audiveris configuration.
        timeout: Max seconds for Audiveris process.

    Returns:
        Dict with keys 'omr' and 'mxl' pointing to output file paths.
    """
    cfg = cfg or AudiverisConfig()
    image_path = Path(image_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    java = _find_java(cfg)
    classpath = _find_classpath(cfg)

    cmd = [
        java,
        *cfg.jvm_flags,
        "-cp", classpath,
        "Audiveris",
        "-batch",
        "-export",
        "-output", str(output_dir),
        str(image_path),
    ]

    logger.info("Running Audiveris: %s", " ".join(cmd[-4:]))

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
    )

    if result.returncode != 0:
        logger.error("Audiveris stderr:\n%s", result.stderr[-2000:] if result.stderr else "(empty)")
        # Don't raise — Audiveris often exits non-zero but still produces output

    # Locate output files
    stem = image_path.stem
    omr_path = output_dir / f"{stem}.omr"
    mxl_path = output_dir / f"{stem}.mxl"

    outputs: dict[str, Path] = {}
    if omr_path.exists():
        outputs["omr"] = omr_path
        logger.info("OMR output: %s (%.1f KB)", omr_path.name, omr_path.stat().st_size / 1024)
    else:
        logger.warning("No .omr output produced")

    if mxl_path.exists():
        outputs["mxl"] = mxl_path
        logger.info("MusicXML output: %s (%.1f KB)", mxl_path.name, mxl_path.stat().st_size / 1024)
    else:
        logger.warning("No .mxl output produced")

    return outputs
