"""Recording & recreating what each agent saw — without storing pixels as the record.

Every lens is a pure function ``channel = render(world-state, gene)``, and the genes + memory map
live in the ``gen_n`` relic, so the canonical record is just *relic + seed + prose cache*:
:func:`replay` rebuilds the lenses from a snapshot and re-renders an episode's channels
deterministically (prose comes from the persisted cache, or the deterministic ``FakeAdapter``).
:class:`ObservationRecorder` is the optional, disk-heavy "save as we go" path — materialized
frames for "movies of their deeds," never the source of truth.
"""

from __future__ import annotations

import asyncio
import json
import random
from pathlib import Path

import numpy as np

from dungeon.components import ConveyorGene, Goal, LensGene, MemoryGene, TraversalMap
from dungeon.conveyor.lens import Lens, MemoryLens, TextLens, VisionLens
from dungeon.conveyor.llm import CachingAdapter, FakeAdapter
from dungeon.conveyor.llm.base import LLMAdapter
from dungeon.evolve.channels import Observation
from dungeon.evolve.env import TrustArena
from dungeon.evolve.population import load_generation
from dungeon.rl.env import N_ACTIONS
from dungeon.worldmap import DungeonMap
from relics import World


def lenses_from_world(
    world: World, adapter: LLMAdapter | None, *, max_tokens: int = 48, model: str = ""
) -> list[Lens]:
    """Rebuild the lens stack (text, then vision, then memory) from a loaded generation world."""
    out: list[Lens] = []
    for entity in world.query().with_all([ConveyorGene]).execute_entities():
        gene = entity.get_component(ConveyorGene)
        out.append(
            TextLens(
                str(entity.id),
                gene,
                modality=gene.modality,
                max_tokens=max_tokens,
                adapter=adapter,
                model=model,
            )
        )
    for entity in world.query().with_all([LensGene]).execute_entities():
        out.append(VisionLens(str(entity.id), entity.get_component(LensGene)))
    for entity in world.query().with_all([MemoryGene, TraversalMap]).execute_entities():
        out.append(
            MemoryLens(
                str(entity.id),
                entity.get_component(MemoryGene),
                entity.get_component(TraversalMap),
            )
        )
    return out


def load_prose_cache(relics_dir: str | Path, name: str) -> dict[str, str]:
    """Read a generation's persisted slice→prose cache (empty if none)."""
    path = Path(relics_dir) / f"{name}.prose.json"
    return json.loads(path.read_text()) if path.exists() else {}


async def _replay(arena: TrustArena, seed: int) -> list[Observation]:
    rng = random.Random(seed)
    obs = await arena.reset()
    frames = [obs]
    done = False
    while not done:
        obs, _, done, _ = await arena.step(rng.randrange(N_ACTIONS))
        if not done:
            frames.append(obs)
    return frames


def replay(
    dungeon: DungeonMap,
    relics_dir: str | Path,
    name: str,
    goal: Goal,
    *,
    seed: int,
    max_steps: int = 60,
    max_tokens: int = 48,
    model: str = "",
) -> list[Observation]:
    """Recreate an episode's per-tick channel stack from a snapshot, deterministically.

    The trajectory is seed-driven (so the record needs no saved policy) and every channel is
    re-rendered from ground truth — the genes, not stored pixels, are the record.
    """
    world = load_generation(name, str(relics_dir))
    adapter = CachingAdapter(FakeAdapter())
    adapter.load(load_prose_cache(relics_dir, name))
    lenses = lenses_from_world(world, adapter, max_tokens=max_tokens, model=model)
    arena = TrustArena(dungeon, lenses, goal, max_steps=max_steps)
    return asyncio.run(_replay(arena, seed))


class ObservationRecorder:
    """Optional save-as-we-go dump of recreated frames (disk-heavy; off by default)."""

    def __init__(self, out_dir: str | Path) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def dump_episode(
        self, name: str, frames: list[Observation], actions: list[int] | None = None
    ) -> None:
        """Write text channels to ``<name>.jsonl`` and image channels to ``<name>.npz``."""
        text_rows = [
            {"step": i, "action": (actions[i] if actions and i < len(actions) else None), **f.text}
            for i, f in enumerate(frames)
        ]
        (self.out_dir / f"{name}.jsonl").write_text(
            "\n".join(json.dumps(row) for row in text_rows)
        )
        images = {
            f"{i}:{chan}": arr
            for i, f in enumerate(frames)
            for chan, arr in f.images.items()
        }
        if images:
            np.savez_compressed(str(self.out_dir / f"{name}.npz"), **images)  # type: ignore[arg-type]
