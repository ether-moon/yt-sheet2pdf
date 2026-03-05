"""Shared fixtures and configuration for yt-sheet2pdf tests."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TESTS_DIR.parent
CACHE_DIR = PROJECT_ROOT / "tmp" / "cache"
GOLDEN_PATH = TESTS_DIR / "golden.json"


def _load_golden() -> dict:
    """Load golden.json baseline data."""
    if not GOLDEN_PATH.exists():
        return {}
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


GOLDEN_DATA: dict = _load_golden()


def pytest_collection_modifyitems(config: pytest.Config, items: list) -> None:
    """Auto-skip slow tests unless explicitly requested with -m slow or --run-slow."""
    run_slow = config.getoption("-m", default="") or ""
    if "slow" in run_slow:
        return
    # Check for custom --run-slow flag
    if config.getoption("--run-slow", default=False):
        return
    skip_slow = pytest.mark.skip(reason="slow test: use -m slow or --run-slow to run")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip_slow)


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-slow",
        action="store_true",
        default=False,
        help="Run slow regression tests that process full video files",
    )
