"""Resolve door-opening intents."""

from dataclasses import replace

from relics.query import QueryBuilder

from dungeon.components import AgentTag, Dead, Door, Intent, Locked, Position
from dungeon.grid import Cell
from dungeon.systems.ai import ScriptedAISystem
from dungeon.util import replace_component
from relics import Entity, RunOrder, System


def _cell(entity: Entity) -> Cell:
    pos = entity.get_component(Position)
    return (pos.x, pos.y)


def _adjacent(a: Cell, b: Cell) -> bool:
    return abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1


class DoorOpenSystem(System):
    """Open one adjacent closed, unlocked door when an agent chooses ``Intent(open=True)``."""

    def deps(self) -> dict:
        return {RunOrder.AFTER: [ScriptedAISystem]}

    def query(self) -> QueryBuilder:
        return self.q.with_all([AgentTag, Position, Intent]).with_none([Dead])

    def process(self, entities: list[Entity], components: list, delta: float) -> None:
        doors = [
            door
            for door in self.world.query().with_all([Door, Position]).execute_entities()
            if not door.get_component(Door).open and not door.has_component(Locked)
        ]
        if not doors:
            return

        for agent in sorted(entities, key=_cell):
            if not agent.get_component(Intent).open:
                continue
            origin = _cell(agent)
            candidates = [door for door in doors if _adjacent(origin, _cell(door))]
            if not candidates:
                continue
            door = min(candidates, key=_cell)
            replace_component(door, replace(door.get_component(Door), open=True))
            doors.remove(door)
