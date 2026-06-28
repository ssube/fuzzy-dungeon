from dungeon.bridge.schema import (
    build_evolution_frame,
    build_heatmap_frame,
    build_init_frame,
    build_state_frame,
)
from dungeon.components import Door, Intent, Position, TraversalMap
from dungeon.outcomes import DeathEvent
from dungeon.prefabs import DOOR_PREFAB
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


def test_state_frame_carries_door_open_state() -> None:
    world = make_world()
    door = world.spawn(DOOR_PREFAB, {Position: Position(1, 1), Door: Door(open=False)})

    frame = build_state_frame(world, tick=1, new_deaths=[])
    door_frame = next(e for e in frame["entities"] if e["id"] == str(door.id))

    assert door_frame["kind"] == "door"
    assert door_frame["open"] is False


def test_evolution_frame_ranks_fitness_and_names_best() -> None:
    frame = build_evolution_frame(
        generation=1,
        generations=3,
        phase="generation-complete",
        conveyor_names=["a", "b", "c"],
        fitness=[0.5, 2.0, -1.0],
        returns={"slayer": 1.25},
        transfer=-0.5,
    )

    assert frame["type"] == "evolution"
    assert frame["generation"] == 1
    assert frame["generations"] == 3
    assert frame["best"] == {"id": "b", "score": 2.0, "rank": 1}
    assert [row["rank"] for row in frame["fitness"]] == [2, 1, 3]
    assert frame["returns"] == {"slayer": 1.25}
    assert frame["transfer"] == -0.5


def test_heatmap_frame_log_compresses_hotspots() -> None:
    frame = build_heatmap_frame(TraversalMap(width=3, height=1, cells=(0.0, 1.0, 100.0)))

    assert frame["type"] == "heatmap"
    assert frame["cells"][0] == 0.0
    assert frame["cells"][2] == 1.0
    assert frame["cells"][1] > 0.1
