"""Relics observers that turn world events into instrumentation.

Wiring instrumentation through observers from Phase 0 is a spec requirement. The
death observer fires when a ``Dead`` marker is added: it records the death (for the
outcome log and the viewer's death feed) and removes the corpse from the world.
"""

from dungeon.clock import Clock
from dungeon.components import Dead, Position, Team
from dungeon.outcomes import OutcomeLog
from relics import OnComponentAdded


def make_death_observer(outcome: OutcomeLog, clock: Clock) -> OnComponentAdded:
    """Build a death observer bound to this run's outcome log and tick clock."""

    class DeathObserver(OnComponentAdded):
        component_type = Dead

        def on_component_added(self, entity, component) -> None:  # noqa: ANN001
            team = entity.get_component(Team).team_id if entity.has_component(Team) else "?"
            pos = entity.get_component(Position) if entity.has_component(Position) else None
            x, y = (pos.x, pos.y) if pos else (-1, -1)
            outcome.record_death(str(entity.id), team, x, y, clock.tick)
            self.world.remove(entity)

    return DeathObserver()
