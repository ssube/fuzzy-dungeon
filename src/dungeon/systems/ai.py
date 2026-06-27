"""Scripted agent controller: turns world state into per-agent movement intents.

This is the non-learning placeholder for the RL policy of later phases. Heroes hunt
monsters then loot treasure; monsters chase heroes within an aggro radius. The split
mirrors the planning/action separation in the spec: this system *plans* (writes an
``Intent``); the movement and combat systems *act* on it.
"""

from relics.query import QueryBuilder

from dungeon.components import AgentTag, Dead, Health, Intent, Position, Team, Treasure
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
        return self.q.with_all([AgentTag, Position, Team, Health]).with_none([Dead])

    def process(self, entities: list[Entity], components: list, delta: float) -> None:
        living = entities
        occupied = {_cell(e) for e in living}
        heroes = [e for e in living if e.get_component(Team).team_id == "heroes"]
        monsters = [e for e in living if e.get_component(Team).team_id == "monsters"]
        treasure = list(self.world.query().with_all([Treasure, Position]).execute_entities())

        for agent in living:
            team = agent.get_component(Team).team_id
            if team == "heroes":
                goal = self._hero_goal(agent, monsters, treasure)
            else:
                goal = self._monster_goal(agent, heroes)
            self._set_intent(agent, goal, occupied)

    def _hero_goal(
        self, hero: Entity, monsters: list[Entity], treasure: list[Entity]
    ) -> Cell | None:
        origin = _cell(hero)
        target = _nearest(origin, monsters)
        if target is None:
            target = _nearest(origin, treasure)
        return _cell(target) if target is not None else None

    def _monster_goal(self, monster: Entity, heroes: list[Entity]) -> Cell | None:
        origin = _cell(monster)
        target = _nearest(origin, heroes)
        if target is None or _manhattan(origin, _cell(target)) > MONSTER_AGGRO_RADIUS:
            return None
        return _cell(target)

    def _set_intent(self, agent: Entity, goal: Cell | None, occupied: set[Cell]) -> None:
        origin = _cell(agent)
        if goal is None:
            intent = Intent()
        elif _manhattan(origin, goal) <= 1:
            # Adjacent (or on top of) the target: hold position; combat resolves the strike.
            intent = Intent(attack=True)
        else:
            blocked = occupied - {origin}
            step = self.grid.next_step(origin, goal, blocked)
            if step is None:
                intent = Intent()
            else:
                intent = Intent(dx=step[0] - origin[0], dy=step[1] - origin[1])

        if agent.has_component(Intent):
            replace_component(agent, intent)
        else:
            agent.add_component(intent)
