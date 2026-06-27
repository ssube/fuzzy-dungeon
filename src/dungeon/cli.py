"""Command-line entrypoint: ``uv run dungeon``."""

import argparse
import asyncio

from dungeon.sim import run_simulation


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="dungeon",
        description="Run the scripted Phase 0 dungeon simulation.",
    )
    parser.add_argument("--map", default="maps/dungeon.json", help="Path to the dungeon JSON map.")
    parser.add_argument("--ticks", type=int, default=500, help="Maximum ticks before the run ends.")
    parser.add_argument(
        "--hz", type=float, default=10.0, help="Ticks per second (0 = as fast as possible)."
    )
    parser.add_argument(
        "--no-viewer", action="store_true", help="Run headless without the websocket bridge."
    )
    parser.add_argument(
        "--no-wait", action="store_true", help="Start immediately instead of waiting for a viewer."
    )
    parser.add_argument("--host", default="localhost", help="Websocket bridge host.")
    parser.add_argument("--port", type=int, default=8765, help="Websocket bridge port.")
    parser.add_argument(
        "--relics-dir", default="relics", help="Directory for generation snapshots."
    )
    parser.add_argument("--outcomes", default="outcomes.json", help="Path for the outcome log.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    try:
        asyncio.run(
            run_simulation(
                map_path=args.map,
                max_ticks=args.ticks,
                tick_hz=args.hz,
                viewer=not args.no_viewer,
                wait_for_client=not args.no_wait,
                host=args.host,
                port=args.port,
                relics_dir=args.relics_dir,
                outcomes_path=args.outcomes,
            )
        )
    except KeyboardInterrupt:
        print("\nInterrupted — exiting.")


if __name__ == "__main__":
    main()
