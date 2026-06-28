"""Scripted agent controller: turns world state into per-agent movement intents.

This is the non-learning placeholder for the RL policy of later phases. Heroes hunt
monsters then loot treasure; monsters chase heroes within an aggro radius. The split
mirrors the planning/action separation in the spec: this system *plans* (writes an
``Intent``); the movement and combat systems *act* on it.
"""

from relics.query import QueryBuilder

from dungeon.components import (
    AgentTag,
    Dead,
    Door,
    Health,
    Hero,
    Intent,
    Monster,
    Position,
    Treasure,
)
from dungeon.grid import Cell, Grid
from dungeon.util import replace_component
from relics import Entity, System

MONSTER_AGGRO_RADIUS = 8


def _cell(entity: Entity) -> Cell:
    pos = entity.get_component(Position)
    return (pos.x, pos.y)


def _manhattan(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _nearest(origin: Cell, candidates: list[Entity]) -> Entity | None:
    """Closest candidate by Manhattan distance, ties broken by entity id for determinism."""
    if not candidates:
        return None
    return min(candidates, key=lambda e: (_manhattan(origin, _cell(e)), str(e.id)))


class ScriptedAISystem(System):
    def __init__(self, grid: Grid) -> None:
        super().__init__()
        self.grid = grid

    def query(self) -> QueryBuilder:
        return self.q.with_all([AgentTag, Position, Health]).with_none([Dead])

    def process(self, entities: list[Entity], components: list, delta: float) -> None:
        living = entities
        occupied = {_cell(e) for e in living}
        closed_doors = {
            _cell(e)
            for e in self.world.query().with_all([Door, Position]).execute_entities()
            if not e.get_component(Door).open
        }
        heroes = [e for e in living if e.has_component(Hero)]
        monsters = [e for e in living if e.has_component(Monster)]
        treasure = list(self.world.query().with_all([Treasure, Position]).execute_entities())

        for agent in living:
            if agent.has_component(Hero):
                goal = self._hero_goal(agent, monsters, treasure)
            else:
                goal = self._monster_goal(agent, heroes)
            self._set_intent(agent, goal, occupied, closed_doors)

    def _hero_goal(
        self, hero: Entity, monsters: list[Entity], treasure: list[Entity]
    ) -> tuple[Cell, bool] | None:
        """Nearest monster (combat) first, else nearest chest (loot). The flag is ``True`` for a
        combat target — loot targets must be *stepped onto*, not held-and-attacked."""
        origin = _cell(hero)
        target = _nearest(origin, monsters)
        if target is not None:
            return _cell(target), True
        target = _nearest(origin, treasure)
        if target is not None:
            return _cell(target), False
        return None

    def _monster_goal(self, monster: Entity, heroes: list[Entity]) -> tuple[Cell, bool] | None:
        origin = _cell(monster)
        target = _nearest(origin, heroes)
        if target is None or _manhattan(origin, _cell(target)) > MONSTER_AGGRO_RADIUS:
            return None
        return _cell(target), True

    def _set_intent(
        self,
        agent: Entity,
        goal: tuple[Cell, bool] | None,
        occupied: set[Cell],
        closed_doors: set[Cell],
    ) -> None:
        origin = _cell(agent)
        if goal is None:
            intent = Intent()
        else:
            cell, combat = goal
            if _manhattan(origin, cell) <= 1:
                # Adjacent to the target: hold position and act — strike if it's an enemy,
                # loot if it's a chest. Both resolve by adjacency (see Combat/Movement).
                intent = Intent(attack=True) if combat else Intent(loot=True)
            else:
                blocked = occupied - {origin}
                step = self.grid.next_step(origin, cell, blocked)
                if step is None:
                    intent = Intent()
                elif step in closed_doors:
                    intent = Intent(open=True)
                else:
                    intent = Intent(dx=step[0] - origin[0], dy=step[1] - origin[1])

        if agent.has_component(Intent):
            replace_component(agent, intent)
        else:
            agent.add_component(intent)
