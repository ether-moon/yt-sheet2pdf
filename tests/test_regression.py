"""Regression tests for sheet music extraction quality.

Each test runs the full extraction pipeline on a cached video and asserts that
the resulting page count matches the golden baseline recorded in golden.json.

Songs have a ``status`` field in golden.json:

- ``ok``                   — baseline is correct, test runs normally.
- ``has_issues``           — known quality problems documented in ``notes``.
                             Test still guards against further regression at
                             the *current* page count.
- ``pending_video_change`` — source video needs to be replaced.  Test is
                             automatically skipped until a new baseline is set.

These tests are slow (each processes a full video file) and are skipped by
default.  Run them with::

    pytest -m slow                     # all regression tests
    pytest --run-slow                  # all tests including regression
    pytest -m slow -k psycho           # single song
    pytest -m slow -k "not pending"    # skip pending-video songs

To update baselines after an intentional improvement::

    python tests/collect_baselines.py --save
"""
from __future__ import annotations

import contextlib
import io
import json
import re
import tempfile
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _TESTS_DIR.parent
CACHE_DIR = _PROJECT_ROOT / "tmp" / "cache"


def _load_golden() -> dict:
    p = _TESTS_DIR / "golden.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


GOLDEN_DATA: dict = _load_golden()


def _run_pipeline(video_path: Path) -> int:
    """Run the full CLI pipeline on a video and return the strip (page) count."""
    from yt_sheet.cli import main as cli_main

    with tempfile.TemporaryDirectory(prefix="yt_sheet_regtest_") as tmpdir:
        out_pdf = str(Path(tmpdir) / "out.pdf")
        stdout_buf = io.StringIO()
        with contextlib.redirect_stdout(stdout_buf):
            ret = cli_main(["--input", str(video_path), "-o", out_pdf])
        output = stdout_buf.getvalue()

        if ret != 0:
            pytest.fail(
                f"Pipeline exited with code {ret} for {video_path.name}\n{output}"
            )

        m = re.search(r"strips=(\d+)", output)
        if not m:
            pytest.fail(
                f"Could not parse strip count from CLI output:\n{output}"
            )
        return int(m.group(1))


# ---------------------------------------------------------------------------
# Parametrized regression tests — one per song in golden.json
# ---------------------------------------------------------------------------

# Only include songs whose status allows testing (ok / has_issues).
_TESTABLE_STATUSES = {"ok", "has_issues"}

_SONG_PARAMS = [
    pytest.param(song_id, spec, id=song_id)
    for song_id, spec in GOLDEN_DATA.items()
    if spec.get("status", "ok") in _TESTABLE_STATUSES
]

_PENDING_PARAMS = [
    pytest.param(song_id, spec, id=song_id)
    for song_id, spec in GOLDEN_DATA.items()
    if spec.get("status") == "pending_video_change"
]

_HAS_ISSUES_IDS = frozenset(
    song_id
    for song_id, spec in GOLDEN_DATA.items()
    if spec.get("status") == "has_issues"
)


@pytest.mark.slow
@pytest.mark.parametrize("song_id,spec", _SONG_PARAMS)
def test_page_count(song_id: str, spec: dict) -> None:
    """Assert that extraction produces exactly the expected number of pages.

    A decrease likely means pages are being missed (regression).
    An increase likely means duplicates are leaking through (also regression).
    """
    video_path = CACHE_DIR / spec["video_file"]
    if not video_path.exists():
        pytest.skip(f"Cached video not found: {video_path}")

    expected = spec["expected_pages"]
    actual = _run_pipeline(video_path)

    notes = spec.get("notes", "")
    note_hint = f"\n  Known issues: {notes}" if notes else ""

    assert actual == expected, (
        f"[{song_id}] Page count mismatch: "
        f"got {actual}, expected {expected} "
        f"({'fewer — possible missed pages' if actual < expected else 'more — possible duplicate leak'})"
        f"{note_hint}"
    )


@pytest.mark.slow
@pytest.mark.parametrize("song_id,spec", _PENDING_PARAMS)
def test_pending_video_change(song_id: str, spec: dict) -> None:
    """Placeholder for songs that need a different source video.

    These always skip, serving as a reminder that work is pending.
    """
    new_url = spec.get("new_url", "(no URL recorded)")
    pytest.skip(
        f"[{song_id}] Pending video change → {new_url}. "
        f"Notes: {spec.get('notes', '')}"
    )


@pytest.mark.slow
def test_has_issues_notes_present() -> None:
    """Every has_issues song must document its known problems in notes."""
    missing = [
        sid for sid in _HAS_ISSUES_IDS
        if not GOLDEN_DATA[sid].get("notes")
    ]
    assert not missing, (
        f"has_issues songs without notes: {missing}. "
        f"Add a 'notes' field describing the known quality issue."
    )


@pytest.mark.slow
def test_all_songs_have_baselines() -> None:
    """Ensure golden.json covers all expected songs (sanity check)."""
    expected_count = 14  # 11 original + 3 new (Journey, RATM, Foo Fighters)
    actual_count = len(GOLDEN_DATA)
    assert actual_count == expected_count, (
        f"golden.json has {actual_count} songs, expected {expected_count}. "
        f"Run 'python tests/collect_baselines.py --save' to update."
    )
