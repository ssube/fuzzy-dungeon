"""Recreate, don't store: channels are pure functions of world-state + gene, so a snapshot
recreates what each agent saw. The determinism *contract* is the pure-render property — the same
world-state renders the same channel every time — which is what lets the genes (not stored pixels)
be the record.
"""

import asyncio
import random

import numpy as np

from dungeon.components import LensGene
from dungeon.conveyor.lens import VisionLens
from dungeon.conveyor.llm import CachingAdapter, FakeAdapter
from dungeon.evolve.goals import default_goals
from dungeon.evolve.population import Population, load_generation
from dungeon.evolve.record import lenses_from_world, replay
from dungeon.render import layers
from dungeon.rl.env import build_arena, simple_arena


def _snapshot(tmp_path) -> tuple:
    dungeon = simple_arena()
    goals = default_goals(
        len(dungeon.spawns.get("monsters", [])), len(dungeon.spawns.get("treasure", [])), 15
    )
    pop = Population.seed(
        pop_size=2,
        goals=goals,
        rng=random.Random(0),
        width=dungeon.width,
        height=dungeon.height,
        layers=("text", "prose", "colormap", "heatmap"),
    )
    pop.snapshot("gen_0", str(tmp_path))
    return dungeon, goals


async def _render_all(lenses, world, dungeon, hero_id) -> dict:
    return {lens.name: await lens.produce(world, dungeon, hero_id) for lens in lenses}


def test_pure_render_is_deterministic(tmp_path) -> None:
    dungeon, _ = _snapshot(tmp_path)
    world = load_generation("gen_0", str(tmp_path))
    lenses = lenses_from_world(world, CachingAdapter(FakeAdapter()))
    handle = build_arena(dungeon)
    a = asyncio.run(_render_all(lenses, handle.world, dungeon, handle.hero_id))
    b = asyncio.run(_render_all(lenses, handle.world, dungeon, handle.hero_id))
    for k, va in a.items():
        if isinstance(va, np.ndarray):
            assert np.array_equal(va, b[k])
        else:
            assert va == b[k]


def test_sharp_vision_lens_equals_the_direct_render() -> None:
    # A fully-transparent lens (no shader) must reproduce the ground-truth colormap exactly —
    # the "calculate the image from the world state" property the record relies on.
    dungeon = simple_arena()
    handle = build_arena(dungeon)
    gene = LensGene(modality="colormap", blur=0.0, mask=0.0, bit_depth=256, crop=7)
    via_lens = asyncio.run(VisionLens("v", gene).produce(handle.world, dungeon, handle.hero_id))
    direct = layers.color_index_map(handle.world, dungeon, handle.hero_id, k=7)
    assert np.array_equal(via_lens, direct)


def test_replay_recreates_per_tick_channels(tmp_path) -> None:
    dungeon, goals = _snapshot(tmp_path)
    frames = replay(dungeon, str(tmp_path), "gen_0", goals[0], seed=3, max_steps=10)
    assert frames, "replay should yield at least the reset frame"
    first = frames[0]
    assert len(first.text) == 2  # one text + one prose conveyor
    assert "colormap" not in first.images  # keyed by entity id, not modality
    assert len(first.images) == 2  # colormap + heatmap image channels
