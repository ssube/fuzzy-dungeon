"""Resolve looting: a hero that *chose* to loot collects a nearby unlocked chest.

The loot counterpart to combat, ordered after movement. Looting is gated on the agent's own
``Intent(loot=True)`` — the agent decides; we never loot on its behalf — and skips ``Locked``
chests. A chosen loot reaches a chest within ``LOOT_RANGE`` (manhattan).
"""

from relics.query import QueryBuilder

from dungeon.components import Dead, Hero, Intent, Locked, Position, Treasure
from dungeon.outcomes import OutcomeLog
from dungeon.systems.movement import MovementSystem
from relics import Entity, RunOrder, System

LOOT_RANGE = 1  # manhattan distance a chosen loot reaches


class LootSystem(System):
    def __init__(self, outcome: OutcomeLog) -> None:
        super().__init__()
        self.outcome = outcome

    def deps(self) -> dict:
        return {RunOrder.AFTER: [MovementSystem]}

    def query(self) -> QueryBuilder:
        return self.q.with_all([Hero, Position, Intent]).with_none([Dead])

    def process(self, entities: list[Entity], components: list, delta: float) -> None:
        looters = [e for e in entities if e.get_component(Intent).loot]
        if not looters:
            return
        chests = list(
            self.world.query().with_all([Treasure, Position]).with_none([Locked]).execute_entities()
        )

        def _key(e: Entity) -> tuple[int, int]:
            pos = e.get_component(Position)
            return (pos.x, pos.y)

        for hero in sorted(looters, key=_key):
            hx, hy = _key(hero)
            for chest in chests:
                cpos = chest.get_component(Position)
                if abs(cpos.x - hx) + abs(cpos.y - hy) <= LOOT_RANGE:
                    self.outcome.record_treasure(str(hero.id), chest.get_component(Treasure).value)
                    self.world.remove(chest)
                    chests.remove(chest)
                    break  # one chosen loot collects one chest
