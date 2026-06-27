"""Shared test helpers for building small worlds and driving a single system."""

from dungeon.components import (
    Attack,
    Health,
    Intent,
    Position,
    Treasure,
)
from dungeon.prefabs import HERO_PREFAB, MONSTER_PREFAB, TREASURE_PREFAB, register_prefabs
from relics import Entity, System, World


def make_world() -> World:
    world = World()
    register_prefabs(world)
    return world


def spawn_agent(
    world: World,
    team: str,
    x: int,
    y: int,
    *,
    hp: int = 10,
    attack: int = 5,
    intent: Intent | None = None,
) -> Entity:
    prefab = HERO_PREFAB if team == "heroes" else MONSTER_PREFAB
    entity = world.spawn(
        prefab,
        {Position: Position(x, y), Health: Health(hp, hp), Attack: Attack(attack)},
    )
    if intent is not None:
        entity.add_component(intent)
    return entity


def spawn_treasure(world: World, x: int, y: int, value: int = 100) -> Entity:
    return world.spawn(TREASURE_PREFAB, {Position: Position(x, y), Treasure: Treasure(value)})


def run_system(system: System, world: World) -> None:
    """Drive a single system's process() over its query, bypassing tick ordering."""
    system.world = world
    entities = list(system.query().execute_entities())
    system.process(entities, [], 0.1)
