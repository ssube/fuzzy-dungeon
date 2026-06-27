"""Per-hero outcome accounting and a death-event log.

Kills and treasure are credited directly by the combat/movement systems (they know
the actor). Deaths are recorded as instrumentation events — fed both to the final
log and to the websocket bridge so the viewer can show who died where.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

from dungeon.components import Health, Team
from relics import World


@dataclass(frozen=True)
class DeathEvent:
    entity_id: str
    team: str
    x: int
    y: int
    tick: int


@dataclass
class HeroOutcome:
    hero_id: str
    kills: int
    treasure: int
    hp_left: int
    survived: bool


@dataclass
class OutcomeLog:
    kills: dict[str, int] = field(default_factory=dict)
    treasure: dict[str, int] = field(default_factory=dict)
    deaths: list[DeathEvent] = field(default_factory=list)

    def record_kill(self, hero_id: str) -> None:
        self.kills[hero_id] = self.kills.get(hero_id, 0) + 1

    def record_treasure(self, hero_id: str, value: int) -> None:
        self.treasure[hero_id] = self.treasure.get(hero_id, 0) + value

    def record_death(self, entity_id: str, team: str, x: int, y: int, tick: int) -> None:
        self.deaths.append(DeathEvent(entity_id, team, x, y, tick))

    def finalize(self, world: World) -> list[HeroOutcome]:
        """Build per-hero outcomes: survivors from the live world, plus the fallen."""

        dead_ids = {d.entity_id for d in self.deaths}
        outcomes: list[HeroOutcome] = []

        # Survivors still in the world.
        survivor_ids: set[str] = set()
        for entity in world.query().with_all([Team, Health]).execute_entities():
            if entity.get_component(Team).team_id != "heroes":
                continue
            hero_id = str(entity.id)
            survivor_ids.add(hero_id)
            outcomes.append(
                HeroOutcome(
                    hero_id=hero_id,
                    kills=self.kills.get(hero_id, 0),
                    treasure=self.treasure.get(hero_id, 0),
                    hp_left=entity.get_component(Health).current,
                    survived=True,
                )
            )

        # Heroes that died (removed from the world) are reconstructed from kill/treasure ledgers.
        for hero_id in dead_ids | self.kills.keys() | self.treasure.keys():
            if hero_id in survivor_ids or not hero_id.startswith("hero"):
                continue
            outcomes.append(
                HeroOutcome(
                    hero_id=hero_id,
                    kills=self.kills.get(hero_id, 0),
                    treasure=self.treasure.get(hero_id, 0),
                    hp_left=0,
                    survived=False,
                )
            )
        return outcomes

    def write_json(self, path: str | Path, world: World) -> None:
        outcomes = self.finalize(world)
        payload = {
            "heroes": [vars(o) for o in outcomes],
            "deaths": [vars(d) for d in self.deaths],
            "summary": {
                "heroes_total": len(outcomes),
                "heroes_survived": sum(1 for o in outcomes if o.survived),
                "monsters_killed": sum(o.kills for o in outcomes),
                "treasure_collected": sum(o.treasure for o in outcomes),
            },
        }
        Path(path).write_text(json.dumps(payload, indent=2))
