"""Prefab registration for the dungeon's entity archetypes.

Default component values live here; per-entity specifics (position, hp, treasure
value) come in as spawn overrides from the map loader.
"""

from dungeon.components import (
    AgentTag,
    Attack,
    Door,
    Health,
    Hero,
    Locked,
    Monster,
    Position,
    Shape,
    Team,
    Treasure,
)
from relics import World

HERO_PREFAB = "hero"
MONSTER_PREFAB = "monster"
TREASURE_PREFAB = "treasure"
DOOR_PREFAB = "door"


def register_prefabs(world: World) -> None:
    """Register the four archetypes the map loader spawns."""

    world.register_prefab(
        HERO_PREFAB,
        {
            Position: Position(0, 0),
            Health: Health(20, 20),
            Team: Team("heroes"),
            Hero: Hero(),
            Attack: Attack(5),
            AgentTag: AgentTag("scripted"),
            Shape: Shape("cube"),
        },
    )
    world.register_prefab(
        MONSTER_PREFAB,
        {
            Position: Position(0, 0),
            Health: Health(12, 12),
            Team: Team("monsters"),
            Monster: Monster(),
            Attack: Attack(3),
            AgentTag: AgentTag("scripted"),
            Shape: Shape("sphere"),
        },
    )
    world.register_prefab(
        TREASURE_PREFAB,
        {
            Position: Position(0, 0),
            Treasure: Treasure(100),
            Shape: Shape("tube"),
        },
    )
    world.register_prefab(
        DOOR_PREFAB,
        {
            Position: Position(0, 0),
            Door: Door(),
            Locked: Locked(),
            Shape: Shape("cube"),
        },
    )
