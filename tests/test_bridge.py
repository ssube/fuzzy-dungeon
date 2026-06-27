from dungeon.bridge.schema import build_init_frame, build_state_frame
from dungeon.components import Intent
from dungeon.outcomes import DeathEvent
from dungeon.worldmap import DungeonMap
from tests.conftest import make_world, spawn_agent, spawn_treasure


def test_init_frame_carries_map() -> None:
    dungeon = DungeonMap(width=3, height=2, seed=1, tiles=["###", "#.#"], spawns={})
    frame = build_init_frame(dungeon)
    assert frame["type"] == "init"
    assert frame["width"] == 3
    assert frame["tiles"] == ["###", "#.#"]


def test_state_frame_kinds_and_payload() -> None:
    world = make_world()
    hero = spawn_agent(world, "heroes", 1, 1, hp=20, intent=Intent())
    spawn_agent(world, "monsters", 2, 2)
    spawn_treasure(world, 3, 3)

    frame = build_state_frame(world, tick=4, new_deaths=[DeathEvent("x", "monsters", 5, 5, 4)])
    assert frame["type"] == "state"
    assert frame["tick"] == 4
    kinds = sorted(e["kind"] for e in frame["entities"])
    assert kinds == ["hero", "monster", "treasure"]

    hero_frame = next(e for e in frame["entities"] if e["id"] == str(hero.id))
    assert hero_frame["kind"] == "hero"  # not "heroe"
    assert hero_frame["shape"] == "cube"
    assert hero_frame["hp"] == 20 and hero_frame["hp_max"] == 20
    assert frame["deaths"][0]["team"] == "monsters"

    shapes = {e["kind"]: e["shape"] for e in frame["entities"]}
    assert shapes == {"hero": "cube", "monster": "sphere", "treasure": "tube"}
