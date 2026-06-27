"""Command-line entrypoint for Phase 1 training: ``uv run dungeon-train``.

Trains a single hero with REINFORCE on the prose lens and prints the per-update
return curve. Defaults to the built-in arena; pass ``--map`` to train on a JSON map.
"""

import argparse

from dungeon.conveyor.template import TemplateProseConveyor
from dungeon.rl.env import DungeonEnv, simple_arena
from dungeon.worldmap import load_map_file


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="dungeon-train",
        description="Train a hero to clear the dungeon through the prose conveyor (Phase 1).",
    )
    parser.add_argument("--map", default=None, help="Dungeon JSON map (default: built-in arena).")
    parser.add_argument("--updates", type=int, default=60)
    parser.add_argument("--episodes-per-update", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=60)
    parser.add_argument("--dim", type=int, default=128, help="Text-encoder feature width.")
    parser.add_argument(
        "--max-tokens", type=int, default=48, help="Prose token budget (bandwidth)."
    )
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--entropy", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    # Imported here so `--help` and arg parsing work even without the RL extra installed.
    from dungeon.rl.reinforce import train

    dungeon = load_map_file(args.map) if args.map else simple_arena()
    conveyor = TemplateProseConveyor(max_tokens=args.max_tokens)
    env = DungeonEnv(dungeon, conveyor, max_steps=args.max_steps)

    result = train(
        env,
        dim=args.dim,
        updates=args.updates,
        episodes_per_update=args.episodes_per_update,
        lr=args.lr,
        gamma=args.gamma,
        entropy_coef=args.entropy,
        seed=args.seed,
        log=True,
    )

    first = result.returns[0] if result.returns else 0.0
    last = result.returns[-1] if result.returns else 0.0
    print(f"\nDone. mean return {first:+.3f} -> {last:+.3f}  (improved: {result.improved})")


if __name__ == "__main__":
    main()
