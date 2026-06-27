"""Command-line entrypoint for the Phase 2 evolutionary loop: ``uv run dungeon-evolve``.

Runs the two coupled loops over the built-in arena (or a JSON map) and prints, per
generation, the conveyor fitness ``F_j``, each goal's achieved return, and the cross-goal
transfer metric. Writes one relic per generation (``gen_0``, ``gen_1``, …).
"""

import argparse

from dungeon.rl.env import simple_arena
from dungeon.worldmap import load_map_file


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="dungeon-evolve",
        description="Evolve a conveyor population under trust-weighted heterogeneous goals.",
    )
    parser.add_argument("--map", default=None, help="Dungeon JSON map (default: built-in arena).")
    parser.add_argument("--generations", type=int, default=5)
    parser.add_argument("--pop", type=int, default=8, help="Text conveyor population size.")
    parser.add_argument(
        "--layers",
        default="text",
        help="Active channels, comma-separated: text,json,prose,colormap,depth,heatmap.",
    )
    parser.add_argument(
        "--llm-backend",
        default="fake",
        choices=("fake", "ollama", "openrouter"),
        help="Prose renderer backend (fake = deterministic, hermetic).",
    )
    parser.add_argument("--model", default="", help="LLM model name for the prose backend.")
    parser.add_argument(
        "--n-vision", type=int, default=1, help="Vision conveyors per image modality."
    )
    parser.add_argument(
        "--updates", type=int, default=30, help="Inner-loop policy updates per cohort."
    )
    parser.add_argument("--episodes-per-update", type=int, default=6)
    parser.add_argument("--max-steps", type=int, default=60)
    parser.add_argument("--dim", type=int, default=96, help="Text-encoder feature width.")
    parser.add_argument(
        "--max-tokens", type=int, default=48, help="Prose token budget (bandwidth)."
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--relics-dir", default="relics")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    # Imported here so `--help` works even without the RL extra (torch) installed.
    from dungeon.evolve.outer import evolve

    dungeon = load_map_file(args.map) if args.map else simple_arena()
    layers = tuple(s.strip() for s in args.layers.split(",") if s.strip())
    result = evolve(
        generations=args.generations,
        pop_size=args.pop,
        dungeon=dungeon,
        layers=layers,
        llm_backend=args.llm_backend,
        model=args.model,
        n_vision_per_modality=args.n_vision,
        max_steps=args.max_steps,
        max_tokens=args.max_tokens,
        dim=args.dim,
        updates=args.updates,
        episodes_per_update=args.episodes_per_update,
        seed=args.seed,
        relics_dir=args.relics_dir,
        log=True,
    )

    last = result.stats[-1]
    best = max(range(len(last.fitness)), key=lambda j: last.fitness[j]) if last.fitness else -1
    ablation = "  ".join(f"{label}={r:+.2f}" for label, r in result.ablation.items())
    print(
        f"\nDone. {len(result.stats)} generations, layers={','.join(layers)}. "
        f"Final best lens: #{best} (F_j={last.fitness[best]:+.2f}). "
        f"Relics → {args.relics_dir}/gen_0..gen_{len(result.stats) - 1}."
    )
    print(f"Ablation (R per stack): {ablation}")


if __name__ == "__main__":
    main()
