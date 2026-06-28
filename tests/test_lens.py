"""Lenses are pluggable per-channel conveyors: json/text/prose are distinct; prose is cached."""

import asyncio

import numpy as np

from dungeon.components import ConveyorGene, Door, LensGene, Position
from dungeon.conveyor.lens import TextLens, VisionLens
from dungeon.conveyor.llm import CachingAdapter, FakeAdapter
from dungeon.prefabs import DOOR_PREFAB, MONSTER_PREFAB, TREASURE_PREFAB
from dungeon.render.layers import PURPOSE_INDEX
from dungeon.render.palette import INDEX
from dungeon.rl.env import build_arena, simple_arena

_GENE = ConveyorGene(emphasis=(2.0, 1.0, 1.0), radius=8, max_entities=4)


def _world():
    dungeon = simple_arena()
    handle = build_arena(dungeon)
    return handle.world, dungeon, handle.hero_id


def test_text_json_prose_are_distinct_representations() -> None:
    world, dungeon, hid = _world()
    adapter = CachingAdapter(FakeAdapter())
    text = asyncio.run(TextLens("c", _GENE, modality="text").produce(world, dungeon, hid))
    js = asyncio.run(TextLens("c", _GENE, modality="json").produce(world, dungeon, hid))
    prose = asyncio.run(
        TextLens("c", _GENE, modality="prose", adapter=adapter, model="m").produce(
            world, dungeon, hid
        )
    )
    assert js.startswith("{") and "entities" in js  # json: raw structured slice
    assert "\n" in text and not text.startswith("{")  # text: keyword word-list
    assert prose.startswith("you see")  # prose: natural-language (fake renderer)
    assert text != js != prose != text


def test_prose_is_cached_and_replays_from_the_cache() -> None:
    world, dungeon, hid = _world()
    adapter = CachingAdapter(FakeAdapter())
    lens = TextLens("c", _GENE, modality="prose", adapter=adapter, model="m")
    first = asyncio.run(lens.produce(world, dungeon, hid))
    second = asyncio.run(lens.produce(world, dungeon, hid))
    assert first == second
    assert len(adapter.cache) == 1  # the repeat was a cache hit, not a second call

    class Boom:
        async def complete(self, *, system: str, prompt: str, model: str, max_tokens: int) -> str:
            raise AssertionError("the live backend must not be called when the cache has it")

    replayed = CachingAdapter(Boom())
    replayed.load(adapter.dump())
    lens2 = TextLens("c", _GENE, modality="prose", adapter=replayed, model="m")
    assert asyncio.run(lens2.produce(world, dungeon, hid)) == first


def test_indexed_vision_lens_returns_integer_surroundings() -> None:
    world, dungeon, hid = _world()
    lens = VisionLens(
        "idx", LensGene(modality="indexed", blur=0.0, mask=0.0, bit_depth=256, crop=3)
    )
    arr = asyncio.run(lens.produce(world, dungeon, hid))

    assert arr.shape == (3, 3, 1)
    assert np.issubdtype(arr.dtype, np.integer)
    assert arr[1, 1, 0] == INDEX["hero"]
    assert arr[1, 0, 0] == INDEX["wall"]
    assert arr[1, 2, 0] == INDEX["floor"]


def test_purpose_vision_lens_embeds_tile_purposes() -> None:
    world, dungeon, hid = _world()
    world.spawn(MONSTER_PREFAB, {Position: Position(2, 3)})
    world.spawn(TREASURE_PREFAB, {Position: Position(1, 2)})
    world.spawn(DOOR_PREFAB, {Position: Position(1, 4), Door: Door(open=False)})
    world.spawn(DOOR_PREFAB, {Position: Position(2, 2), Door: Door(open=True)})
    lens = VisionLens(
        "purpose", LensGene(modality="purpose", blur=0.0, mask=0.0, bit_depth=256, crop=3)
    )

    arr = asyncio.run(lens.produce(world, dungeon, hid))

    blocking = PURPOSE_INDEX["blocking"]
    interactive = PURPOSE_INDEX["interactive"]
    danger = PURPOSE_INDEX["danger"]
    loot = PURPOSE_INDEX["loot"]
    assert arr.shape == (3, 3, 4)
    assert arr[1, 0, blocking] == 1.0  # wall
    assert arr[1, 2, interactive] == 1.0  # monster
    assert arr[1, 2, danger] == 1.0
    assert arr[0, 1, interactive] == 1.0  # treasure
    assert arr[0, 1, loot] == 1.0
    assert arr[2, 1, interactive] == 1.0  # closed door
    assert arr[2, 1, blocking] == 1.0
    assert arr[0, 2, interactive] == 1.0  # open door
    assert arr[0, 2, blocking] == 0.0
