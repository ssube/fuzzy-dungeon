"""Wire format for the viewer.

Two frame kinds, both plain JSON dicts:

- ``init``: sent once per connection — the static map (tile rows).
- ``state``: sent every tick — entity snapshots plus deaths since the last frame.

The format is deliberately minimal and viewer-agnostic so both the 2D and 3D
Three.js scenes can read it directly, and so a future headless renderer can reuse it.
"""

from typing import Any

from dungeon.components import AgentTag, Health, Locked, Position, Shape, Team, Treasure
from dungeon.outcomes import DeathEvent
from dungeon.worldmap import DungeonMap
from relics import Entity, World


def build_init_frame(dungeon: DungeonMap) -> dict[str, Any]:
    return {
        "type": "init",
        "width": dungeon.width,
        "height": dungeon.height,
        "tiles": dungeon.tiles,
    }


_TEAM_KIND = {"heroes": "hero", "monsters": "monster"}


def _kind(entity: Entity) -> str:
    if entity.has_component(Treasure):
        return "treasure"
    if entity.has_component(Locked):
        return "door"
    if entity.has_component(AgentTag) and entity.has_component(Team):
        return _TEAM_KIND.get(entity.get_component(Team).team_id, "other")
    return "other"


def _entity_frame(entity: Entity) -> dict[str, Any]:
    pos = entity.get_component(Position)
    frame: dict[str, Any] = {
        "id": str(entity.id),
        "kind": _kind(entity),
        "x": pos.x,
        "y": pos.y,
    }
    if entity.has_component(Shape):
        frame["shape"] = entity.get_component(Shape).shape
    if entity.has_component(Team):
        frame["team"] = entity.get_component(Team).team_id
    if entity.has_component(Health):
        health = entity.get_component(Health)
        frame["hp"] = health.current
        frame["hp_max"] = health.maximum
    return frame


def build_state_frame(world: World, tick: int, new_deaths: list[DeathEvent]) -> dict[str, Any]:
    entities = [_entity_frame(e) for e in world.query().with_all([Position]).execute_entities()]
    return {
        "type": "state",
        "tick": tick,
        "entities": entities,
        "deaths": [vars(d) for d in new_deaths],
    }
