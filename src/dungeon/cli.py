"""The single entrypoint for Fuzzy Dungeon: ``uv run dungeon <command>``.

Every command ends identically — a streamed playback that snapshots a relic and writes the
outcome log (:func:`dungeon.sim.play`). They differ only in how the world is driven:

- ``run``      — scripted ECS systems (no learning, gene-less relic)
- ``generate`` — author a fresh map, then run it scripted
- ``train``    — Phase-1 REINFORCE on one prose lens, then play the trained hero
- ``evolve``   — Phase-2/3 trust-weighted evolution, then showcase the best hero (``--loop`` to
                 keep playing, with the live trust HUD + traversal heatmap)

The learned commands import torch lazily, so ``run``/``generate`` work without the RL extra.
"""

import argparse
import asyncio
import json
from pathlib import Path

from dungeon.generate_map import (
    DEFAULT_DOORS,
    DEFAULT_DOORS_OPEN,
    DEFAULT_HEIGHT,
    DEFAULT_HEROES,
    DEFAULT_MONSTERS,
    DEFAULT_SEED,
    DEFAULT_TREASURE,
    DEFAULT_WIDTH,
    generate,
)
from dungeon.sim import Driver
from dungeon.worldmap import DungeonMap, load_map_file

DEFAULT_MAP = Path("maps/dungeon.json")
POLICY_NET_CHOICES = ("mlp", "deep", "residual")


def _add_demo_args(p: argparse.ArgumentParser) -> None:
    """Flags shared by every command: where to stream and where to persist."""
    p.add_argument("--no-viewer", action="store_true", help="Run headless (still persists).")
    p.add_argument("--no-wait", action="store_true", help="Start without waiting for a viewer.")
    p.add_argument("--host", default="localhost", help="Websocket bridge host.")
    p.add_argument("--port", type=int, default=8765, help="Websocket bridge port.")
    p.add_argument("--hz", type=float, default=10.0, help="Ticks per second (0 = unthrottled).")
    p.add_argument(
        "--stalemate-ticks",
        type=int,
        default=120,
        help=(
            "End playback after this many ticks with no movement, health, loot, "
            "or death changes (0 disables)."
        ),
    )
    p.add_argument("--relics-dir", default="relics", help="Directory for relic snapshots.")
    p.add_argument("--outcomes", default="outcomes.json", help="Path for the outcome log.")


def _add_training_agent_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--rl-heroes",
        type=int,
        default=1,
        help=(
            "Number of heroes controlled by the learned policy. Multiple heroes share the same "
            "policy action each step."
        ),
    )
    p.add_argument(
        "--scripted-heroes",
        type=int,
        default=0,
        help="Number of extra scripted hero allies to keep in training arenas.",
    )


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def _positive_odd_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0 or parsed % 2 == 0:
        raise argparse.ArgumentTypeError("must be a positive odd integer")
    return parsed


def _goal_counts(args: argparse.Namespace) -> dict[str, int]:
    from dungeon.evolve import goals as goal_rules

    return {
        goal_rules.KILL: args.slayers,
        goal_rules.LOOT: args.looters,
        goal_rules.SURVIVE: args.survivors,
    }


def _play(
    driver: Driver,
    dungeon: DungeonMap,
    args: argparse.Namespace,
    *,
    relic_name: str | None,
    **extra,
) -> None:
    """Run any driver through the one playback loop, always with the live traversal heatmap."""
    from dungeon.sim import heatmap_streamer, play

    asyncio.run(
        play(
            driver,
            dungeon,
            relic_name=relic_name,
            on_tick=heatmap_streamer(dungeon.width, dungeon.height),
            relics_dir=args.relics_dir,
            outcomes_path=args.outcomes,
            viewer=not args.no_viewer,
            wait_for_client=not args.no_wait,
            host=args.host,
            port=args.port,
            hz=args.hz,
            stalemate_ticks=args.stalemate_ticks,
            **extra,
        )
    )


def _generated_default_dungeon(seed: int = DEFAULT_SEED) -> DungeonMap:
    """Build the normal procedural dungeon used when learned commands are run without --map."""
    spec = generate(
        seed,
        DEFAULT_WIDTH,
        DEFAULT_HEIGHT,
        n_heroes=DEFAULT_HEROES,
        n_monsters=DEFAULT_MONSTERS,
        n_treasure=DEFAULT_TREASURE,
        n_doors=DEFAULT_DOORS,
        doors_open=DEFAULT_DOORS_OPEN,
    )
    return DungeonMap(
        width=spec["width"],
        height=spec["height"],
        seed=spec["seed"],
        tiles=spec["tiles"],
        spawns=spec["spawns"],
    )


def _learned_default_dungeon(map_path: str | Path = DEFAULT_MAP) -> DungeonMap:
    """Use the generated project map for learned commands, falling back if it is absent."""
    path = Path(map_path)
    if path.exists():
        return load_map_file(path)
    return _generated_default_dungeon()


def _run(args: argparse.Namespace) -> None:
    from dungeon.sim import ScriptedDriver

    dungeon = load_map_file(args.map)
    _play(ScriptedDriver(dungeon, max_ticks=args.ticks), dungeon, args, relic_name="gen_0")


def _generate(args: argparse.Namespace) -> None:
    from dungeon.sim import ScriptedDriver

    spec = generate(
        args.seed,
        args.width,
        args.height,
        n_heroes=args.heroes,
        n_monsters=args.monsters,
        n_treasure=args.treasure,
        n_doors=args.doors,
        doors_open=args.doors_open,
    )
    out = Path(args.map)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(spec, indent=2))
    n = spec["spawns"]
    print(
        f"Wrote {out} ({args.width}x{args.height}, seed {args.seed}): "
        f"{len(n['heroes'])} heroes, {len(n['monsters'])} monsters, "
        f"{len(n['treasure'])} treasure, {len(n['doors'])} doors"
    )

    dungeon = load_map_file(out)
    _play(ScriptedDriver(dungeon, max_ticks=args.ticks), dungeon, args, relic_name="gen_0")


def _train(args: argparse.Namespace) -> None:
    from dungeon.conveyor.template import TemplateProseConveyor
    from dungeon.rl.env import DungeonEnv
    from dungeon.rl.play import PolicyDriver
    from dungeon.rl.reinforce import train

    dungeon = load_map_file(args.map) if args.map else _learned_default_dungeon()
    conveyor = TemplateProseConveyor(max_tokens=args.max_tokens)
    result = train(
        DungeonEnv(
            dungeon,
            conveyor,
            max_steps=args.max_steps,
            n_rl_heroes=args.rl_heroes,
            n_scripted_heroes=args.scripted_heroes,
        ),
        dim=args.dim,
        updates=args.updates,
        episodes_per_update=args.episodes_per_update,
        lr=args.lr,
        gamma=args.gamma,
        entropy_coef=args.entropy,
        seed=args.seed,
        policy_net=args.policy_net,
        log=True,
    )
    first = result.returns[0] if result.returns else 0.0
    last = result.returns[-1] if result.returns else 0.0
    print(f"Trained: mean return {first:+.3f} -> {last:+.3f} (improved: {result.improved})")

    play_env = DungeonEnv(
        dungeon,
        conveyor,
        max_steps=args.max_steps,
        n_rl_heroes=args.rl_heroes,
        n_scripted_heroes=args.scripted_heroes,
    )
    driver = PolicyDriver(play_env, result.policy, args.dim)
    _play(driver, dungeon, args, relic_name="gen_0")


def _evolve(args: argparse.Namespace) -> None:
    from dungeon.bridge.schema import build_trust_frame
    from dungeon.evolve.env import TrustArena
    from dungeon.evolve.outer import evolve
    from dungeon.evolve.play import TrustDriver, trust_channels

    dungeon = load_map_file(args.map) if args.map else _learned_default_dungeon()
    layers = tuple(s.strip() for s in args.layers.split(",") if s.strip())
    if not args.no_viewer:
        asyncio.run(_evolve_live(args, dungeon, layers))
        return

    result = evolve(
        generations=args.generations,
        pop_size=args.pop,
        dungeon=dungeon,
        layers=layers,
        llm_backend=args.llm_backend,
        model=args.model,
        n_vision_per_modality=args.n_vision,
        indexed_size=args.indexed_size,
        purpose_size=args.purpose_size,
        max_steps=args.max_steps,
        max_tokens=args.max_tokens,
        dim=args.dim,
        updates=args.updates,
        episodes_per_update=args.episodes_per_update,
        policy_net=args.policy_net,
        survivor_flee_reward=args.survivor_flee_reward,
        survivor_terminal_health_reward=args.survivor_health_bonus,
        parking_penalty=args.parking_penalty,
        parking_turns=args.parking_turns,
        n_rl_heroes=args.rl_heroes,
        n_scripted_heroes=args.scripted_heroes,
        goal_counts=_goal_counts(args),
        seed=args.seed,
        relics_dir=args.relics_dir,
        log=True,
    )
    # Genome relics (genes + trust) were written per generation by evolve(); the playback below
    # only records the showcase deeds (relic_name=None), then streams the best hero live.
    last = result.stats[-1]
    best = max(last.returns, key=lambda name: last.returns[name])
    goal = next(g for g in result.goals if g.name == best)
    arena = TrustArena(
        dungeon,
        result.lenses,
        goal,
        max_steps=result.max_steps,
        survivor_flee_reward=args.survivor_flee_reward,
        survivor_terminal_health_reward=args.survivor_health_bonus,
        parking_penalty=args.parking_penalty,
        parking_turns=args.parking_turns,
        n_rl_heroes=args.rl_heroes,
        n_scripted_heroes=args.scripted_heroes,
        terminate_on_goal=False,
        terminate_on_max_steps=False,
    )
    driver = TrustDriver(arena, result.policies[best], result.dim)
    sticky = build_trust_frame(goal.name, trust_channels(result.lenses, last.channel_trust[best]))
    print(f"Showcasing the best '{goal.name}' hero" + (" on a loop." if args.loop else "."))
    # The traversal heatmap is attached by _play for every mode; evolve adds the trust HUD on top.
    _play(
        driver,
        dungeon,
        args,
        relic_name=None,
        episodes=args.show_episodes,
        loop=args.loop,
        sticky=sticky,
    )


async def _evolve_live(
    args: argparse.Namespace, dungeon: DungeonMap, layers: tuple[str, ...]
) -> None:
    from dungeon.bridge.schema import build_evolution_frame, build_heatmap_frame, build_trust_frame
    from dungeon.bridge.server import SceneBridge
    from dungeon.clock import Clock
    from dungeon.evolve.env import TrustArena
    from dungeon.evolve.outer import GenerationStats, evolve
    from dungeon.evolve.play import TrustDriver, trust_channels
    from dungeon.outcomes import OutcomeLog
    from dungeon.sim import heatmap_streamer, play
    from dungeon.worldmap import populate_world
    from relics import World

    display_world = World()
    populate_world(display_world, dungeon)
    bridge = SceneBridge(
        dungeon,
        display_world,
        OutcomeLog(),
        Clock(),
        host=args.host,
        port=args.port,
    )
    await bridge.start()
    print(f"Viewer bridge live at ws://{args.host}:{args.port}")
    if not args.no_wait:
        print("Waiting for a viewer to connect... (open the Vite app)")
        await bridge.wait_for_client()

    loop = asyncio.get_running_loop()
    frames: asyncio.Queue[dict] = asyncio.Queue()

    def on_generation(stat: GenerationStats, tmap) -> None:
        frame = build_evolution_frame(
            generation=stat.generation,
            generations=args.generations,
            phase="generation-complete",
            conveyor_names=stat.conveyor_names,
            fitness=stat.fitness,
            returns=stat.returns,
            transfer=stat.transfer,
        )
        loop.call_soon_threadsafe(frames.put_nowait, frame)
        if tmap is not None:
            loop.call_soon_threadsafe(frames.put_nowait, build_heatmap_frame(tmap))

    task = asyncio.create_task(
        asyncio.to_thread(
            evolve,
            generations=args.generations,
            pop_size=args.pop,
            dungeon=dungeon,
            layers=layers,
            llm_backend=args.llm_backend,
            model=args.model,
            n_vision_per_modality=args.n_vision,
            indexed_size=args.indexed_size,
            purpose_size=args.purpose_size,
            max_steps=args.max_steps,
            max_tokens=args.max_tokens,
            dim=args.dim,
            updates=args.updates,
            episodes_per_update=args.episodes_per_update,
            policy_net=args.policy_net,
            survivor_flee_reward=args.survivor_flee_reward,
            survivor_terminal_health_reward=args.survivor_health_bonus,
            parking_penalty=args.parking_penalty,
            parking_turns=args.parking_turns,
            n_rl_heroes=args.rl_heroes,
            n_scripted_heroes=args.scripted_heroes,
            goal_counts=_goal_counts(args),
            seed=args.seed,
            relics_dir=args.relics_dir,
            log=True,
            on_generation=on_generation,
        )
    )

    while not task.done() or not frames.empty():
        try:
            frame = await asyncio.wait_for(frames.get(), timeout=0.1)
        except TimeoutError:
            continue
        await bridge.push_sticky(frame)

    result = await task
    last = result.stats[-1]
    best = max(last.returns, key=lambda name: last.returns[name])
    goal = next(g for g in result.goals if g.name == best)
    arena = TrustArena(
        dungeon,
        result.lenses,
        goal,
        max_steps=result.max_steps,
        survivor_flee_reward=args.survivor_flee_reward,
        survivor_terminal_health_reward=args.survivor_health_bonus,
        parking_penalty=args.parking_penalty,
        parking_turns=args.parking_turns,
        n_rl_heroes=args.rl_heroes,
        n_scripted_heroes=args.scripted_heroes,
        terminate_on_goal=False,
        terminate_on_max_steps=False,
    )
    driver = TrustDriver(arena, result.policies[best], result.dim)
    await bridge.push_sticky(
        build_evolution_frame(
            generation=last.generation,
            generations=args.generations,
            phase="showcase",
            conveyor_names=last.conveyor_names,
            fitness=last.fitness,
            returns=last.returns,
            transfer=last.transfer,
        )
    )
    sticky = build_trust_frame(goal.name, trust_channels(result.lenses, last.channel_trust[best]))
    print(f"Showcasing the best '{goal.name}' hero" + (" on a loop." if args.loop else "."))
    await play(
        driver,
        dungeon,
        relic_name=None,
        on_tick=heatmap_streamer(dungeon.width, dungeon.height),
        relics_dir=args.relics_dir,
        outcomes_path=args.outcomes,
        viewer=True,
        wait_for_client=False,
        host=args.host,
        port=args.port,
        hz=args.hz,
        stalemate_ticks=args.stalemate_ticks,
        episodes=args.show_episodes,
        loop=args.loop,
        sticky=sticky,
        bridge=bridge,
    )


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="dungeon", description="Fuzzy Dungeon.")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run the scripted dungeon simulation.")
    run.add_argument("--map", default="maps/dungeon.json", help="Dungeon JSON map.")
    run.add_argument("--ticks", type=int, default=500, help="Maximum ticks before the run ends.")
    _add_demo_args(run)
    run.set_defaults(func=_run)

    gen = sub.add_parser("generate", help="Author a fresh map, then run it scripted.")
    gen.add_argument("--map", default="maps/dungeon.json", help="Where to write the new map.")
    gen.add_argument("--seed", type=int, default=DEFAULT_SEED)
    gen.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    gen.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    gen.add_argument("--heroes", type=int, default=DEFAULT_HEROES)
    gen.add_argument("--monsters", type=int, default=DEFAULT_MONSTERS)
    gen.add_argument("--treasure", type=int, default=DEFAULT_TREASURE)
    gen.add_argument(
        "--doors",
        type=int,
        default=DEFAULT_DOORS,
        help="Extra doors to place beyond the guaranteed entrance door.",
    )
    gen.add_argument(
        "--doors-open",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_DOORS_OPEN,
        help="Whether generated doors start open; use --no-doors-open for blockers.",
    )
    gen.add_argument("--ticks", type=int, default=500, help="Maximum ticks before the run ends.")
    _add_demo_args(gen)
    gen.set_defaults(func=_generate)

    train = sub.add_parser("train", help="Phase-1 REINFORCE on the prose lens, then play.")
    train.add_argument("--map", default=None, help="Dungeon JSON map (default: built-in arena).")
    train.add_argument("--updates", type=int, default=60)
    train.add_argument("--episodes-per-update", type=int, default=8)
    train.add_argument("--max-steps", type=int, default=60)
    train.add_argument("--dim", type=int, default=128, help="Text-encoder feature width.")
    train.add_argument(
        "--policy-net",
        "--network",
        dest="policy_net",
        default="mlp",
        choices=POLICY_NET_CHOICES,
        help="Hero policy network architecture.",
    )
    train.add_argument("--max-tokens", type=int, default=48, help="Prose token budget.")
    train.add_argument("--lr", type=float, default=0.01)
    train.add_argument("--gamma", type=float, default=0.99)
    train.add_argument("--entropy", type=float, default=0.01)
    train.add_argument("--seed", type=int, default=0)
    _add_training_agent_args(train)
    _add_demo_args(train)
    train.set_defaults(func=_train)

    evolve = sub.add_parser("evolve", help="Phase-2/3 evolution, then showcase the best hero.")
    evolve.add_argument("--map", default=None, help="Dungeon JSON map (default: built-in arena).")
    evolve.add_argument("--generations", type=int, default=5)
    evolve.add_argument("--pop", type=int, default=8, help="Text conveyor population size.")
    evolve.add_argument(
        "--layers",
        default="text",
        help="Active channels: text,json,prose,colormap,indexed,purpose,depth,heatmap.",
    )
    evolve.add_argument(
        "--llm-backend", default="fake", choices=("fake", "ollama", "openrouter"),
        help="Prose renderer backend (fake = deterministic, hermetic).",
    )
    evolve.add_argument("--model", default="", help="LLM model name for the prose backend.")
    evolve.add_argument("--n-vision", type=int, default=1, help="Vision conveyors per modality.")
    evolve.add_argument(
        "--indexed-size",
        type=_positive_odd_int,
        default=7,
        help="NxN crop size for the indexed integer image layer.",
    )
    evolve.add_argument(
        "--purpose-size",
        type=_positive_odd_int,
        default=7,
        help="NxN crop size for the purpose image layer.",
    )
    evolve.add_argument("--updates", type=int, default=30, help="Inner-loop updates per cohort.")
    evolve.add_argument("--episodes-per-update", type=int, default=6)
    evolve.add_argument("--max-steps", type=int, default=60)
    evolve.add_argument("--dim", type=int, default=96, help="Text-encoder feature width.")
    evolve.add_argument(
        "--policy-net",
        "--network",
        dest="policy_net",
        default="mlp",
        choices=POLICY_NET_CHOICES,
        help="Hero policy network architecture.",
    )
    evolve.add_argument(
        "--survivor-flee-reward",
        type=float,
        default=0.1,
        help="Reward per tile that a survivor increases distance from the nearest monster.",
    )
    evolve.add_argument(
        "--survivor-health-bonus",
        type=float,
        default=2.0,
        help="Terminal survivor reward multiplier for remaining health fraction.",
    )
    evolve.add_argument(
        "--parking-penalty",
        "--survivor-parking-penalty",
        type=float,
        dest="parking_penalty",
        default=0.0,
        help="Penalty applied when the learned hero repeatedly ends ticks on the same cell.",
    )
    evolve.add_argument(
        "--parking-turns",
        "--survivor-parking-turns",
        type=int,
        dest="parking_turns",
        default=3,
        help="Stationary tick streak before the parking penalty starts.",
    )
    evolve.add_argument("--max-tokens", type=int, default=48, help="Prose token budget.")
    evolve.add_argument("--seed", type=int, default=0)
    evolve.add_argument(
        "--slayers",
        type=_non_negative_int,
        default=1,
        help="Number of kill-goal cohorts to train per generation.",
    )
    evolve.add_argument(
        "--looters",
        type=_non_negative_int,
        default=1,
        help="Number of loot-goal cohorts to train per generation.",
    )
    evolve.add_argument(
        "--survivors",
        type=_non_negative_int,
        default=1,
        help="Number of survival-goal cohorts to train per generation; use 0 to disable.",
    )
    _add_training_agent_args(evolve)
    evolve.add_argument("--loop", action="store_true", help="Keep playing the best hero forever.")
    evolve.add_argument("--show-episodes", type=int, default=1, help="Showcase episodes to play.")
    _add_demo_args(evolve)
    evolve.set_defaults(func=_evolve)

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    try:
        args.func(args)
    except KeyboardInterrupt:
        print("\nInterrupted — exiting.")


if __name__ == "__main__":
    main()
