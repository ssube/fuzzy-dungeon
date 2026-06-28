import json
import random
from pathlib import Path

from dungeon.components import AgentTag, Door, Position, Team, Treasure
from dungeon.generate_map import (
    _adjacent_to_room,
    _contains,
    _is_room_cell,
    _place_spawns,
    generate,
)
from dungeon.grid import Grid
from dungeon.worldmap import build_grid, load_map_file, populate_world
from relics import World


def write_map(tmp_path: Path, seed: int = 1337) -> Path:
    dungeon = generate(seed, 40, 24)
    path = tmp_path / "dungeon.json"
    path.write_text(json.dumps(dungeon))
    return path


def test_generate_is_deterministic() -> None:
    assert generate(7, 40, 24) == generate(7, 40, 24)


def test_generate_includes_at_least_one_door() -> None:
    for seed in range(20):
        dungeon = generate(seed, 40, 24)
        assert len(dungeon["spawns"]["doors"]) >= 1


def test_generated_heroes_start_in_first_door_room() -> None:
    rooms = [(2, 2, 5, 4), (12, 2, 5, 4)]
    tiles = [list("#" * 20) for _ in range(10)]
    for room in rooms:
        x, y, w, h = room
        for cy in range(y, y + h):
            for cx in range(x, x + w):
                tiles[cy][cx] = "."
    spawns = _place_spawns(
        tiles,
        rooms,
        set(),
        random.Random(7),
        n_heroes=3,
        n_monsters=2,
        n_treasure=1,
        n_doors=0,
        doors_open=True,
    )
    first_door = spawns["doors"][0]
    door_cell = (first_door["x"], first_door["y"])

    assert not _contains(rooms[0], door_cell)
    assert _adjacent_to_room(rooms[0], door_cell)
    assert tiles[door_cell[1]][door_cell[0]] == "."
    for hero in spawns["heroes"]:
        assert _contains(rooms[0], (hero["x"], hero["y"]))
        assert (hero["x"], hero["y"]) != door_cell


def test_generated_doors_are_hallway_cells_not_room_cells() -> None:
    rooms = [(2, 2, 4, 4), (10, 2, 4, 4), (18, 2, 4, 4), (26, 2, 4, 4)]
    corridor_cells = {(x, 4) for x in range(6, 10)} | {(x, 4) for x in range(14, 18)} | {
        (x, 4) for x in range(22, 26)
    }
    tiles = [list("#" * 32) for _ in range(10)]
    for room in rooms:
        x, y, w, h = room
        for cy in range(y, y + h):
            for cx in range(x, x + w):
                tiles[cy][cx] = "."
    for cx, cy in corridor_cells:
        tiles[cy][cx] = "."

    spawns = _place_spawns(
        tiles,
        rooms,
        corridor_cells,
        random.Random(2),
        n_heroes=3,
        n_monsters=2,
        n_treasure=1,
        n_doors=2,
        doors_open=True,
    )
    occupied = {
        (item["x"], item["y"])
        for kind in ("heroes", "monsters", "treasure")
        for item in spawns[kind]
    }
    for door in spawns["doors"]:
        cell = (door["x"], door["y"])
        assert tiles[cell[1]][cell[0]] == "."
        assert not _is_room_cell(rooms, cell)
        assert cell not in occupied
    assert len(spawns["doors"]) == 3


def test_generate_controls_extra_door_count_and_start_state() -> None:
    dungeon = generate(7, 40, 24, n_doors=2, doors_open=False)
    doors = dungeon["spawns"]["doors"]
    assert len(doors) == 3
    assert all(not door["open"] and not door["locked"] for door in doors)


def test_load_dimensions_and_tiles(tmp_path: Path) -> None:
    dungeon = load_map_file(write_map(tmp_path))
    assert dungeon.width == 40
    assert dungeon.height == 24
    assert len(dungeon.tiles) == 24
    assert all(len(row) == 40 for row in dungeon.tiles)


def test_populate_spawns_entities(tmp_path: Path) -> None:
    dungeon = load_map_file(write_map(tmp_path))
    world = World()
    populate_world(world, dungeon)

    agents = list(world.query().with_all([AgentTag]).execute_entities())
    treasure = list(world.query().with_all([Treasure]).execute_entities())
    doors = list(world.query().with_all([Door]).execute_entities())
    expected_agents = len(dungeon.spawns["heroes"]) + len(dungeon.spawns["monsters"])
    assert len(agents) == expected_agents
    assert len(treasure) == len(dungeon.spawns["treasure"])
    assert len(doors) == len(dungeon.spawns["doors"])


def test_no_entity_spawns_inside_a_wall(tmp_path: Path) -> None:
    dungeon = load_map_file(write_map(tmp_path))
    world = World()
    populate_world(world, dungeon)
    grid: Grid = build_grid(dungeon)
    for entity in world.query().with_all([Position]).execute_entities():
        pos = entity.get_component(Position)
        assert grid.walkable(pos.x, pos.y), f"{entity.id} spawned on a wall at {pos}"


def test_hero_can_reach_treasure(tmp_path: Path) -> None:
    dungeon = load_map_file(write_map(tmp_path))
    world = World()
    populate_world(world, dungeon)
    grid = build_grid(dungeon)

    hero = next(
        e
        for e in world.query().with_all([Team]).execute_entities()
        if e.get_component(Team).team_id == "heroes"
    )
    start = (hero.get_component(Position).x, hero.get_component(Position).y)
    for chest in world.query().with_all([Treasure]).execute_entities():
        goal = (chest.get_component(Position).x, chest.get_component(Position).y)
        assert grid.next_step(start, goal, blocked=set()) is not None
