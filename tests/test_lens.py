"""Lenses are pluggable per-channel conveyors: json/text/prose are distinct; prose is cached."""

import asyncio

from dungeon.components import ConveyorGene
from dungeon.conveyor.lens import TextLens
from dungeon.conveyor.llm import CachingAdapter, FakeAdapter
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
