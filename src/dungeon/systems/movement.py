"""Apply movement intents to the grid, and pick up treasure heroes step onto."""

from dataclasses import replace

from relics.query import QueryBuilder

from dungeon.components import AgentTag, Dead, Intent, Position, Team, Treasure
from dungeon.grid import Cell, Grid
from dungeon.outcomes import OutcomeLog
from dungeon.systems.ai import ScriptedAISystem
from dungeon.util import replace_component
from relics import Entity, System


class MovementSystem(System):
    def __init__(self, grid: Grid, outcome: OutcomeLog) -> None:
        super().__init__()
        self.grid = grid
        self.outcome = outcome

    def deps(self) -> dict:
        from relics import RunOrder

        return {RunOrder.AFTER: [ScriptedAISystem]}

    def query(self) -> QueryBuilder:
        return self.q.with_all([AgentTag, Position, Intent]).with_none([Dead])

    def process(self, entities: list[Entity], components: list, delta: float) -> None:
        # Reserve cells as agents move so two never land on the same tile this tick.
        occupied: set[Cell] = {
            (e.get_component(Position).x, e.get_component(Position).y) for e in entities
        }

        for agent in entities:
            intent = agent.get_component(Intent)
            if intent.attack or (intent.dx == 0 and intent.dy == 0):
                continue
            pos = agent.get_component(Position)
            here: Cell = (pos.x, pos.y)
            target: Cell = (pos.x + intent.dx, pos.y + intent.dy)
            if not self.grid.walkable(*target) or target in occupied:
                continue
            occupied.discard(here)
            occupied.add(target)
            replace_component(agent, replace(pos, x=target[0], y=target[1]))
            self._maybe_loot(agent, target)

    def _maybe_loot(self, agent: Entity, cell: Cell) -> None:
        if agent.get_component(Team).team_id != "heroes":
            return
        for chest in list(self.world.query().with_all([Treasure, Position]).execute_entities()):
            cpos = chest.get_component(Position)
            if (cpos.x, cpos.y) == cell:
                self.outcome.record_treasure(str(agent.id), chest.get_component(Treasure).value)
                self.world.remove(chest)
