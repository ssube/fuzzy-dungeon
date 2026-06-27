"""Playwright screenshot harness tests.

Skipped when the viewer hasn't been built; individually skipped when the Chromium
browser isn't installed (``uv run playwright install chromium``). A blank/HUD-only
capture is ~18 KB; a rendered maze is ~90 KB, so a size floor catches a black frame.
"""

from pathlib import Path

import pytest

from dungeon.screenshot import _DIST, capture

pytestmark = pytest.mark.skipif(
    not (_DIST / "index.html").exists(),
    reason="viewer not built — run `cd viewer && npm install && npm run build`",
)

MIN_RENDERED_BYTES = 40_000


async def _capture_or_skip(**kwargs: object) -> Path:
    try:
        return await capture(**kwargs)  # type: ignore[arg-type]
    except Exception as exc:  # noqa: BLE001 - translate a missing browser into a skip
        message = str(exc).lower()
        if "executable" in message or "browser" in message or "playwright install" in message:
            pytest.skip("Chromium not installed — run `uv run playwright install chromium`")
        raise


async def test_screenshot_3d(tmp_path: Path) -> None:
    out = await _capture_or_skip(
        out=tmp_path / "maze_3d.png", mode="3d", tile=(20, 12), rotation=45
    )
    assert out.exists()
    assert out.stat().st_size > MIN_RENDERED_BYTES


async def test_screenshot_2d(tmp_path: Path) -> None:
    out = await _capture_or_skip(out=tmp_path / "maze_2d.png", mode="2d", tile=(20, 12), zoom=14)
    assert out.exists()
    assert out.stat().st_size > MIN_RENDERED_BYTES
