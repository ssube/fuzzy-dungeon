"""Apply movement intents to the grid. Combat and looting are separate, ordered systems."""

from dataclasses import replace

from relics.query import QueryBuilder

from dungeon.components import AgentTag, Dead, Door, Intent, Position
from dungeon.grid import Cell, Grid
from dungeon.systems.ai import ScriptedAISystem
from dungeon.util import replace_component
from relics import Entity, System


class MovementSystem(System):
    def __init__(self, grid: Grid) -> None:
        super().__init__()
        self.grid = grid

    def deps(self) -> dict:
        from dungeon.systems.doors import DoorOpenSystem
        from relics import RunOrder

        return {RunOrder.AFTER: [DoorOpenSystem, ScriptedAISystem]}

    def query(self) -> QueryBuilder:
        return self.q.with_all([AgentTag, Position, Intent]).with_none([Dead])

    def process(self, entities: list[Entity], components: list, delta: float) -> None:
        # Reserve cells as agents move so two never land on the same tile this tick.
        occupied: set[Cell] = {
            (e.get_component(Position).x, e.get_component(Position).y) for e in entities
        }
        occupied.update(
            (door.get_component(Position).x, door.get_component(Position).y)
            for door in self.world.query().with_all([Door, Position]).execute_entities()
            if not door.get_component(Door).open
        )

        # Resolve in a deterministic, cross-process-stable order (positions are unique and
        # map-derived, unlike the set-iteration order of the query result) so that two agents
        # contending for a cell always settle the same way — required for reproducible replay.
        def _cell_key(e: Entity) -> Cell:
            pos = e.get_component(Position)
            return (pos.x, pos.y)

        for agent in sorted(entities, key=_cell_key):
            intent = agent.get_component(Intent)
            # attack/loot hold position to act on an adjacent target; a zero step is a no-op.
            if intent.attack or intent.loot or intent.open or (intent.dx == 0 and intent.dy == 0):
                continue
            pos = agent.get_component(Position)
            here: Cell = (pos.x, pos.y)
            target: Cell = (pos.x + intent.dx, pos.y + intent.dy)
            if not self.grid.walkable(*target) or target in occupied:
                continue
            occupied.discard(here)
            occupied.add(target)
            replace_component(agent, replace(pos, x=target[0], y=target[1]))
