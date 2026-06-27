"""Playwright test for the traversal-heatmap overlay in the viewer.

Same harness/skips as ``test_screenshot``: skipped when the viewer isn't built, and individually
skipped when Chromium isn't installed. Drives ``window.__viewer.loadHeatmap`` with a synthetic
traversal map and asserts a non-blank top-down capture (a black/HUD-only frame is well under the
size floor).
"""

from pathlib import Path

import pytest

from dungeon.bridge.schema import build_heatmap_frame
from dungeon.components import TraversalMap
from dungeon.screenshot import _DIST, capture
from dungeon.worldmap import WALL, load_map_file

pytestmark = pytest.mark.skipif(
    not (_DIST / "index.html").exists(),
    reason="viewer not built — run `cd viewer && npm install && npm run build`",
)

MIN_RENDERED_BYTES = 40_000
_MAP = "maps/dungeon.json"


def _demo_heatmap() -> dict:
    """A traversal map sized to the committed map, with the floor cells lit up to draw a blob."""
    dungeon = load_map_file(_MAP)
    cells = [0.0] * (dungeon.width * dungeon.height)
    for y, row in enumerate(dungeon.tiles):
        for x, char in enumerate(row):
            if char != WALL:
                # A smooth gradient so the overlay has visibly varying intensity.
                cells[y * dungeon.width + x] = (x + y) / (dungeon.width + dungeon.height)
    tmap = TraversalMap(width=dungeon.width, height=dungeon.height, cells=tuple(cells))
    return build_heatmap_frame(tmap)


async def _capture_or_skip(**kwargs: object) -> Path:
    try:
        return await capture(**kwargs)  # type: ignore[arg-type]
    except Exception as exc:  # noqa: BLE001 - translate a missing browser into a skip
        message = str(exc).lower()
        if "executable" in message or "browser" in message or "playwright install" in message:
            pytest.skip("Chromium not installed — run `uv run playwright install chromium`")
        raise


async def test_heatmap_overlay_renders(tmp_path: Path) -> None:
    out = await _capture_or_skip(
        out=tmp_path / "heatmap.png",
        mode="2d",
        tile=(20, 12),
        zoom=18,
        heatmap=_demo_heatmap(),
    )
    assert out.exists()
    assert out.stat().st_size > MIN_RENDERED_BYTES
