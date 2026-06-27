"""Watch a trained, genetically-evolved hero play live in the browser viewer.

This bridges the otherwise-headless evolve loop to the Three.js viewer. We seed a conveyor
population, train *one* cohort (a policy **and** a softmax trust over the whole lens stack) for a
chosen goal, then stream that hero acting on its learned trust to the viewer — looping episodes
forever. The hero's per-channel trust is sent once as a sticky HUD frame; a traversal heatmap of
where the hero actually walks is accumulated live and streamed as the overlay, growing each tick.

Training happens up front, synchronously (the inner loop drives episodes via ``asyncio.run``, which
cannot nest inside the bridge's event loop); only the streaming playback is async.

    uv run dungeon-watch --goal looter --layers text,colormap,depth,heatmap
"""

import argparse
import asyncio
import random
from collections import Counter

import torch
from torch.distributions import Categorical

from dungeon.bridge import SceneBridge
from dungeon.bridge.schema import build_heatmap_frame, build_trust_frame
from dungeon.clock import Clock
from dungeon.components import Goal, Position
from dungeon.conveyor.lens import Lens
from dungeon.evolve.channels import build_features
from dungeon.evolve.env import TrustArena
from dungeon.evolve.goals import default_goals
from dungeon.evolve.inner import train_cohort
from dungeon.evolve.outer import make_adapter
from dungeon.evolve.population import Population
from dungeon.render import heatmap as hm
from dungeon.rl.env import hero_entity, simple_arena
from dungeon.rl.trust_policy import MultiModalTrustPolicy
from dungeon.worldmap import DungeonMap, load_map_file

HEATMAP_EVERY = 3  # stream the (growing) traversal overlay every N ticks


def _trust_channels(lenses: list[Lens], trust: dict[str, float]) -> list[tuple[str, float]]:
    """Pair each lens with its learned weight, labelled by modality (deduped when repeated)."""
    counts = Counter(lens.modality for lens in lenses)
    seen: dict[str, int] = {}
    out: list[tuple[str, float]] = []
    for lens in lenses:
        m = lens.modality
        if counts[m] > 1:
            seen[m] = seen.get(m, 0) + 1
            label = f"{m}#{seen[m]}"
        else:
            label = m
        out.append((label, trust.get(lens.name, 0.0)))
    return out


def _choose(logits: torch.Tensor, *, sample: bool) -> int:
    if sample:
        return int(Categorical(logits=logits).sample().item())
    return int(torch.argmax(logits).item())


async def _serve(
    *,
    dungeon: DungeonMap,
    lenses: list[Lens],
    goal: Goal,
    policy: MultiModalTrustPolicy,
    dim: int,
    max_steps: int,
    trust_channels: list[tuple[str, float]],
    host: str,
    port: int,
    hz: float,
    sample: bool,
) -> None:
    clock = Clock()
    arena = TrustArena(dungeon, lenses, goal, max_steps=max_steps)
    obs = await arena.reset()  # builds the first world the bridge points at

    # The traversal overlay: where the hero actually walks, accumulated live across episodes.
    tmap = hm.blank(dungeon.width, dungeon.height)

    bridge = SceneBridge(dungeon, arena.world, arena.outcome, clock, host=host, port=port)
    await bridge.start()
    print(f"Viewer bridge live at ws://{host}:{port} — open the Vite app to watch.")
    await bridge.wait_for_client()
    await bridge.push_sticky(build_trust_frame(goal.name, trust_channels))

    delay = 1.0 / hz if hz > 0 else 0.0
    episode = 0
    while True:
        episode += 1
        bridge.retarget(arena.world, arena.outcome)
        clock.tick = 0
        await bridge.broadcast()
        done = False
        info: dict = {}
        while not done:
            text_feats, image_layers = build_features(obs, arena.spec, dim)
            logits = policy(text_feats, image_layers).detach()
            obs, _, done, info = await arena.step(_choose(logits, sample=sample))
            clock.tick += 1
            hero = hero_entity(arena.world, arena.hero_id)
            if hero is not None:
                pos = hero.get_component(Position)
                tmap = hm.accumulate(tmap, [(pos.x, pos.y)], 1.0)
            await bridge.broadcast()
            if clock.tick % HEATMAP_EVERY == 0:
                await bridge.send_frame(build_heatmap_frame(tmap))
            if delay:
                await asyncio.sleep(delay)
        await bridge.send_frame(build_heatmap_frame(tmap))  # final overlay for this run
        if info.get("satisfied"):
            outcome = "won"
        elif not info.get("alive"):
            outcome = "died"
        else:
            outcome = "timeout"
        print(f"episode {episode}: {outcome} in {clock.tick} steps")
        await asyncio.sleep(0.8)  # hold the final frame before the next run
        obs = await arena.reset()


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="dungeon-watch",
        description="Train one evolved hero and stream it playing live in the viewer, on a loop.",
    )
    p.add_argument("--map", default="maps/dungeon.json", help="Map JSON to play on.")
    p.add_argument("--arena", action="store_true", help="Use the built-in small arena, not --map.")
    p.add_argument("--goal", default="looter", help="Goal to train: looter / slayer / survivor.")
    p.add_argument("--layers", default="text,colormap,depth,heatmap", help="Active lens stack.")
    p.add_argument("--llm-backend", default="fake", help="Prose backend: fake/ollama/openrouter.")
    p.add_argument("--model", default="", help="LLM model name (prose layer only).")
    p.add_argument("--pop", type=int, default=6, help="Conveyor pool size per modality.")
    p.add_argument("--updates", type=int, default=20, help="REINFORCE updates during warmup.")
    p.add_argument("--episodes", type=int, default=6, help="Episodes per update.")
    p.add_argument("--dim", type=int, default=96, help="Feature dim (must match heads).")
    p.add_argument("--max-steps", type=int, default=150, help="Max steps per episode.")
    p.add_argument("--max-tokens", type=int, default=48, help="Text slice token budget.")
    p.add_argument("--hz", type=float, default=6.0, help="Playback ticks per second.")
    p.add_argument("--greedy", action="store_true", help="Act greedily (argmax), not sampling.")
    p.add_argument("--host", default="localhost", help="Websocket bridge host.")
    p.add_argument("--port", type=int, default=8765, help="Websocket bridge port.")
    p.add_argument("--seed", type=int, default=0, help="RNG seed.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    dungeon = simple_arena() if args.arena else load_map_file(args.map)
    rng = random.Random(args.seed)
    layers = tuple(m.strip() for m in args.layers.split(",") if m.strip())

    n_monsters = len(dungeon.spawns.get("monsters", []))
    n_treasure = len(dungeon.spawns.get("treasure", []))
    goals = default_goals(n_monsters, n_treasure, args.max_steps)
    goal = next((g for g in goals if g.name == args.goal), goals[0])

    adapter = make_adapter(args.llm_backend)
    pop = Population.seed(
        pop_size=args.pop,
        goals=goals,
        rng=rng,
        width=dungeon.width,
        height=dungeon.height,
        layers=layers,
        max_tokens=args.max_tokens,
        model=args.model,
    )
    lenses = pop.lenses(adapter)

    print(
        f"Training a '{goal.name}' hero over {len(lenses)} lenses "
        f"({', '.join(lens.modality for lens in lenses)}) — this is the warmup..."
    )
    train_arena = TrustArena(dungeon, lenses, goal, max_steps=args.max_steps)
    cohort = train_cohort(
        train_arena,
        dim=args.dim,
        updates=args.updates,
        episodes_per_update=args.episodes,
        seed=args.seed,
    )
    channels = _trust_channels(lenses, cohort.trust)
    print("Trained. Learned trust: " + ", ".join(f"{lbl}={w:.2f}" for lbl, w in channels))

    try:
        asyncio.run(
            _serve(
                dungeon=dungeon,
                lenses=lenses,
                goal=goal,
                policy=cohort.policy,
                dim=args.dim,
                max_steps=args.max_steps,
                trust_channels=channels,
                host=args.host,
                port=args.port,
                hz=args.hz,
                sample=not args.greedy,
            )
        )
    except KeyboardInterrupt:
        print("\nInterrupted — exiting.")


if __name__ == "__main__":
    main()
