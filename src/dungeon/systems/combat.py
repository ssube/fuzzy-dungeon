"""Resolve melee combat by post-move adjacency, gated on the attacker's intent.

An agent only strikes when it *chose* to — ``Intent(attack=True)`` — never on its behalf; this
keeps combat as autonomous as looting. (An agent can still be a *victim* regardless of its own
intent.) Damage is computed against a single snapshot of positions and healths, then applied
together, so the outcome doesn't depend on the order agents are processed. An agent that drops to
zero health gets a ``Dead`` marker; the death observer logs it and removes it at end of tick.
"""

from dataclasses import replace

from relics.query import QueryBuilder

from dungeon.components import Attack, Dead, Health, Intent, Position, Team
from dungeon.grid import Cell
from dungeon.outcomes import OutcomeLog
from dungeon.systems.movement import MovementSystem
from dungeon.util import replace_component
from relics import Entity, System

_NEIGHBORS: tuple[Cell, ...] = ((1, 0), (-1, 0), (0, 1), (0, -1))


class CombatSystem(System):
    def __init__(self, outcome: OutcomeLog) -> None:
        super().__init__()
        self.outcome = outcome

    def deps(self) -> dict:
        from relics import RunOrder

        return {RunOrder.AFTER: [MovementSystem]}

    def query(self) -> QueryBuilder:
        return self.q.with_all([Position, Team, Attack, Health]).with_none([Dead])

    def process(self, entities: list[Entity], components: list, delta: float) -> None:
        by_cell: dict[Cell, Entity] = {
            (e.get_component(Position).x, e.get_component(Position).y): e for e in entities
        }

        # Accumulate damage and the last attacker (for kill credit) per victim.
        damage: dict[str, int] = {}
        attacker_of: dict[str, Entity] = {}
        victims: dict[str, Entity] = {}

        for attacker in entities:
            if not (attacker.has_component(Intent) and attacker.get_component(Intent).attack):
                continue  # only an agent that chose to attack strikes
            target = self._adjacent_enemy(attacker, by_cell)
            if target is None:
                continue
            vid = str(target.id)
            damage[vid] = damage.get(vid, 0) + attacker.get_component(Attack).power
            attacker_of[vid] = attacker
            victims[vid] = target

        for vid, dmg in damage.items():
            victim = victims[vid]
            health = victim.get_component(Health)
            new_current = health.current - dmg
            replace_component(victim, replace(health, current=new_current))
            if new_current <= 0:
                victim.add_component(Dead())
                self._credit_kill(attacker_of[vid], victim)

    def _adjacent_enemy(self, attacker: Entity, by_cell: dict[Cell, Entity]) -> Entity | None:
        pos = attacker.get_component(Position)
        team = attacker.get_component(Team).team_id
        for dx, dy in _NEIGHBORS:
            other = by_cell.get((pos.x + dx, pos.y + dy))
            if other is not None and other.get_component(Team).team_id != team:
                return other
        return None

    def _credit_kill(self, attacker: Entity, victim: Entity) -> None:
        if (
            attacker.get_component(Team).team_id == "heroes"
            and victim.get_component(Team).team_id == "monsters"
        ):
            self.outcome.record_kill(str(attacker.id))
