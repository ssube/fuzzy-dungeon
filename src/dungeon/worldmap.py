"""Load a frozen dungeon map (JSON) and populate a Relics world from it.

The map is fixed for the duration of a run/stage: it is generated once (see
``generate_map.py``), committed to ``maps/dungeon.json``, and consumed here
unchanged. We warp the lens, not the dungeon.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dungeon.components import (
    Attack,
    Health,
    Locked,
    Position,
    Treasure,
)
from dungeon.grid import Grid
from dungeon.prefabs import (
    DOOR_PREFAB,
    HERO_PREFAB,
    MONSTER_PREFAB,
    TREASURE_PREFAB,
    register_prefabs,
)
from relics import World

WALL = "#"
FLOOR = "."


@dataclass(frozen=True)
class DungeonMap:
    width: int
    height: int
    seed: int
    tiles: list[str]
    spawns: dict[str, list[dict[str, Any]]]


def load_map_file(path: str | Path) -> DungeonMap:
    data = json.loads(Path(path).read_text())
    return DungeonMap(
        width=data["width"],
        height=data["height"],
        seed=data.get("seed", 0),
        tiles=data["tiles"],
        spawns=data.get("spawns", {}),
    )


def build_grid(dungeon: DungeonMap) -> Grid:
    walls = {
        (x, y) for y, row in enumerate(dungeon.tiles) for x, char in enumerate(row) if char == WALL
    }
    return Grid(dungeon.width, dungeon.height, walls)


def populate_world(world: World, dungeon: DungeonMap) -> None:
    """Register prefabs and spawn every entity described by the map."""

    register_prefabs(world)

    for h in dungeon.spawns.get("heroes", []):
        hp = h.get("hp", 20)
        world.spawn(
            HERO_PREFAB,
            {
                Position: Position(h["x"], h["y"]),
                Health: Health(hp, hp),
                Attack: Attack(h.get("attack", 5)),
            },
        )

    for m in dungeon.spawns.get("monsters", []):
        hp = m.get("hp", 12)
        world.spawn(
            MONSTER_PREFAB,
            {
                Position: Position(m["x"], m["y"]),
                Health: Health(hp, hp),
                Attack: Attack(m.get("attack", 3)),
            },
        )

    for t in dungeon.spawns.get("treasure", []):
        world.spawn(
            TREASURE_PREFAB,
            {
                Position: Position(t["x"], t["y"]),
                Treasure: Treasure(t.get("value", 100)),
            },
        )

    # Doors are decorative markers in Phase 0 (they do not block movement yet);
    # the Locked component exists so later phases can gate paths on it.
    for d in dungeon.spawns.get("doors", []):
        door = world.spawn(DOOR_PREFAB, {Position: Position(d["x"], d["y"])})
        if not d.get("locked", False):
            door.remove_component(Locked)
