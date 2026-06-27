"""Playwright harness: screenshot the maze viewer from a chosen tile and rotation.

Builds the init/state fixture from a committed map using the real bridge schema,
serves the built viewer (``viewer/dist``) over a throwaway HTTP server, drives the
viewer's ``window.__viewer`` API to pose the camera, and captures a PNG. Works
headless via SwiftShader, so it runs on servers without a GPU.

    uv run python -m dungeon.screenshot --mode 3d --tile 12 8 --rotation 90 --out maze.png
"""

import argparse
import asyncio
import functools
import http.server
import socketserver
import threading
from pathlib import Path
from typing import Any

from dungeon.bridge.schema import build_init_frame, build_state_frame
from dungeon.worldmap import load_map_file, populate_world
from relics import World

ViewMode = str  # "2d" | "3d"

_ROOT = Path(__file__).resolve().parents[2]
_DIST = _ROOT / "viewer" / "dist"

# Headless WebGL via SwiftShader, so screenshots work without a GPU.
_GL_ARGS = [
    "--use-gl=angle",
    "--use-angle=swiftshader",
    "--enable-unsafe-swiftshader",
    "--ignore-gpu-blocklist",
]


def _build_fixture(map_path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    dungeon = load_map_file(map_path)
    world = World()
    populate_world(world, dungeon)
    return build_init_frame(dungeon), build_state_frame(world, 0, [])


def _first_floor(init: dict[str, Any]) -> tuple[int, int]:
    for y, row in enumerate(init["tiles"]):
        x = row.find(".")
        if x >= 0:
            return x, y
    return init["width"] // 2, init["height"] // 2


def _serve(directory: Path) -> tuple[socketserver.TCPServer, int]:
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(directory))
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, httpd.server_address[1]


async def capture(
    *,
    out: str | Path,
    mode: ViewMode = "3d",
    tile: tuple[int, int] | None = None,
    rotation: float = 0.0,
    zoom: float = 8.0,
    map_path: str | Path = "maps/dungeon.json",
    heatmap: dict[str, Any] | None = None,
    width: int = 1280,
    height: int = 800,
) -> Path:
    """Render the maze from ``tile``/``rotation`` in ``mode`` and save a PNG to ``out``.

    When ``heatmap`` (a ``build_heatmap_frame`` payload) is given, the traversal overlay is
    drawn on top — exercised by the heatmap screenshot test.
    """

    if not _DIST.exists():
        raise SystemExit("Build the viewer first: (cd viewer && npm install && npm run build)")

    from playwright.async_api import async_playwright

    init, state = _build_fixture(map_path)
    x, y = tile if tile is not None else _first_floor(init)
    httpd, port = _serve(_DIST)
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        async with async_playwright() as pw:
            browser = await pw.chromium.launch(headless=True, args=_GL_ARGS)
            page = await browser.new_page(viewport={"width": width, "height": height})
            await page.goto(f"http://127.0.0.1:{port}/index.html")
            await page.wait_for_function("() => window.__viewer && window.__viewer.ready")
            await page.evaluate("(d) => window.__viewer.loadInit(d)", init)
            await page.evaluate("(d) => window.__viewer.loadState(d)", state)
            if heatmap is not None:
                await page.evaluate("(d) => window.__viewer.loadHeatmap(d)", heatmap)
            await page.evaluate(
                "(a) => window.__viewer.setCameraTile(a[0], a[1], a[2], a[3], a[4])",
                [mode, x, y, rotation, zoom],
            )
            await page.wait_for_timeout(400)  # let a few animation frames settle
            await page.screenshot(path=str(out_path))
            await browser.close()
    finally:
        httpd.shutdown()

    return out_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Screenshot the maze viewer.")
    parser.add_argument("--mode", choices=["2d", "3d"], default="3d")
    parser.add_argument("--tile", nargs=2, type=int, metavar=("X", "Y"), default=None)
    parser.add_argument(
        "--rotation", type=float, default=0.0, help="Yaw degrees (0=east, 90=south)."
    )
    parser.add_argument("--zoom", type=float, default=8.0, help="2D half-extent in tiles.")
    parser.add_argument("--map", default="maps/dungeon.json")
    parser.add_argument("--out", default="maze.png")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=800)
    args = parser.parse_args(argv)

    out = asyncio.run(
        capture(
            out=args.out,
            mode=args.mode,
            tile=tuple(args.tile) if args.tile else None,
            rotation=args.rotation,
            zoom=args.zoom,
            map_path=args.map,
            width=args.width,
            height=args.height,
        )
    )
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
