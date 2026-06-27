import json
from pathlib import Path

from dungeon.components import AgentTag, Position, Team, Treasure
from dungeon.generate_map import generate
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
    expected_agents = len(dungeon.spawns["heroes"]) + len(dungeon.spawns["monsters"])
    assert len(agents) == expected_agents
    assert len(treasure) == len(dungeon.spawns["treasure"])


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
