from dungeon.conveyor import LLMAdapter, OllamaAdapter, OpenRouterAdapter, ProseConveyor
from dungeon.conveyor.base import Conveyor
from relics import Entity, World
from tests.conftest import make_world, spawn_agent, spawn_treasure


class FakeAdapter:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def complete(self, *, system: str, prompt: str, model: str, max_tokens: int) -> str:
        self.calls.append(
            {"system": system, "prompt": prompt, "model": model, "max_tokens": max_tokens}
        )
        return "A goblin lurks to the east."


def build_scene() -> tuple[World, Entity]:
    world = make_world()
    hero = spawn_agent(world, "heroes", 5, 5, hp=18)
    spawn_agent(world, "monsters", 6, 5, hp=9)  # adjacent, in radius
    spawn_treasure(world, 5, 7, value=120)  # in radius
    spawn_agent(world, "monsters", 30, 30)  # far, beyond radius
    return world, hero


def test_adapters_satisfy_protocol() -> None:
    # Structural check only; no network calls.
    assert isinstance(FakeAdapter(), LLMAdapter)
    assert OllamaAdapter is not None and OpenRouterAdapter is not None


def test_gather_slice_is_bounded_and_relevant() -> None:
    world, hero = build_scene()
    conveyor = ProseConveyor(FakeAdapter(), model="test", radius=8, max_entities=3)
    text = conveyor.gather_slice(world, hero.id)
    assert text.startswith("self: hero at (5,5)")
    assert "monster at (6,5)" in text  # nearby monster included
    assert "treasure at (5,7)" in text
    assert "(30,30)" not in text  # far monster excluded by radius


def test_gather_slice_respects_entity_cap() -> None:
    world = make_world()
    hero = spawn_agent(world, "heroes", 0, 0)
    for i in range(1, 6):
        spawn_agent(world, "monsters", i, 0)
    conveyor = ProseConveyor(FakeAdapter(), model="test", radius=20, max_entities=2)
    listed = conveyor.gather_slice(world, hero.id).count("\n- ")
    assert listed == 2


async def test_project_calls_adapter_with_cap() -> None:
    world, hero = build_scene()
    adapter = FakeAdapter()
    conveyor = ProseConveyor(adapter, model="llama3", max_tokens=64)
    out = await conveyor.project(world, hero.id)
    assert out == "A goblin lurks to the east."
    assert adapter.calls[0]["model"] == "llama3"
    assert adapter.calls[0]["max_tokens"] == 64
    assert isinstance(conveyor, Conveyor)
