"""A single-agent RL environment wrapping the Phase 0 ECS dungeon.

One learning hero is driven by a policy; everything else (monsters) keeps running
the scripted AI. The hero observes **only** the conveyor's prose — never raw ECS
state — which is the whole point of the lens. Reward is computed from ground truth
(reward is part of the environment, not the observation).

Stepping reuses the real tick pipeline so deaths are handled by the existing death
observer. A small :class:`RLOverrideSystem` slots between the scripted AI and
movement (``AFTER`` AI, ``BEFORE`` movement) and overwrites just the learning
hero's intent with the chosen action.
"""

from typing import Any

from relics.query import QueryBuilder

from dungeon.clock import Clock
from dungeon.components import AgentTag, Dead, Health, Intent, Position, Team, Treasure
from dungeon.conveyor.template import TemplateProseConveyor
from dungeon.observers import make_death_observer
from dungeon.outcomes import OutcomeLog
from dungeon.systems import CombatSystem, MovementSystem, ScriptedAISystem
from dungeon.util import replace_component
from dungeon.worldmap import DungeonMap, build_grid, populate_world
from relics import Entity, EntityId, RunOrder, System, World

TICK_DELTA = 0.1

# Action index -> intent. Combat is adjacency-driven, so "attack" just means hold
# position next to an enemy and let the combat system resolve the strike.
ACTIONS: tuple[Intent, ...] = (
    Intent(),  # wait
    Intent(dy=-1),  # north
    Intent(dy=1),  # south
    Intent(dx=1),  # east
    Intent(dx=-1),  # west
    Intent(attack=True),  # attack / hold
)
ACTION_NAMES: tuple[str, ...] = ("wait", "north", "south", "east", "west", "attack")
N_ACTIONS = len(ACTIONS)


class RLOverrideSystem(System):
    """Overwrite the learning hero's intent with the policy's chosen action."""

    def __init__(self) -> None:
        super().__init__()
        self.hero_id: EntityId | None = None
        self.pending_action: int = 0

    def deps(self) -> dict:
        return {RunOrder.AFTER: [ScriptedAISystem], RunOrder.BEFORE: [MovementSystem]}

    def query(self) -> QueryBuilder:
        return self.q.with_all([AgentTag, Position, Intent]).with_none([Dead])

    def process(self, entities: list[Entity], components: list, delta: float) -> None:
        for entity in entities:
            if entity.id == self.hero_id:
                replace_component(entity, ACTIONS[self.pending_action])
                return


def simple_arena() -> DungeonMap:
    """A small bordered room: one hero, two weak monsters, one chest. Deterministic."""

    width, height = 9, 7
    tiles = [
        "".join("#" if (x in (0, width - 1) or y in (0, height - 1)) else "." for x in range(width))
        for y in range(height)
    ]
    spawns: dict[str, list[dict[str, Any]]] = {
        "heroes": [{"x": 1, "y": 3, "hp": 20, "attack": 5}],
        "monsters": [
            {"x": 7, "y": 2, "hp": 8, "attack": 2},
            {"x": 7, "y": 4, "hp": 8, "attack": 2},
        ],
        "treasure": [{"x": 4, "y": 5, "value": 100}],
    }
    return DungeonMap(width=width, height=height, seed=0, tiles=tiles, spawns=spawns)


class DungeonEnv:
    """Gym-style single-hero environment over the ECS. Observations are prose."""

    def __init__(
        self,
        dungeon: DungeonMap,
        conveyor: TemplateProseConveyor | None = None,
        *,
        max_steps: int = 60,
        step_penalty: float = -0.01,
        approach_reward: float = 0.1,
        kill_reward: float = 1.0,
        treasure_reward: float = 1.0,
        hp_coef: float = 0.5,
        death_penalty: float = -1.0,
        clear_bonus: float = 2.0,
    ) -> None:
        self.dungeon = dungeon
        self.conveyor = conveyor or TemplateProseConveyor()
        self.max_steps = max_steps
        self.step_penalty = step_penalty
        self.approach_reward = approach_reward
        self.kill_reward = kill_reward
        self.treasure_reward = treasure_reward
        self.hp_coef = hp_coef
        self.death_penalty = death_penalty
        self.clear_bonus = clear_bonus

        self.world: World
        self.outcome: OutcomeLog
        self._override: RLOverrideSystem
        self.hero_id: EntityId
        self._hero_key: str
        self._hero_max_hp: int
        self.steps: int = 0

    # --- lifecycle ---------------------------------------------------------

    def reset(self) -> str:
        world = World()
        populate_world(world, self.dungeon)
        grid = build_grid(self.dungeon)

        outcome = OutcomeLog()
        override = RLOverrideSystem()
        world.register_system(ScriptedAISystem(grid))
        world.register_system(override)
        world.register_system(MovementSystem(grid, outcome))
        world.register_system(CombatSystem(outcome))
        world.observe(make_death_observer(outcome, Clock()))

        hero = next(
            e
            for e in world.query().with_all([Team, Health, Position]).execute_entities()
            if e.get_component(Team).team_id == "heroes"
        )

        self.world = world
        self.outcome = outcome
        self._override = override
        self.hero_id = hero.id
        self._hero_key = str(hero.id)
        self._hero_max_hp = hero.get_component(Health).maximum
        self._override.hero_id = hero.id
        self.steps = 0
        return self._obs()

    def step(self, action: int) -> tuple[str, float, bool, dict[str, Any]]:
        prev_hp = self._hero_hp()
        prev_kills = self.outcome.kills.get(self._hero_key, 0)
        prev_treasure = self.outcome.treasure.get(self._hero_key, 0)
        prev_dist = self._nearest_objective_dist()

        self._override.pending_action = action
        self.world.tick(TICK_DELTA)
        self.steps += 1

        reward = self.step_penalty
        done = False

        if not self._hero_alive():
            reward += self.death_penalty
            done = True
        else:
            kills = self.outcome.kills.get(self._hero_key, 0)
            treasure = self.outcome.treasure.get(self._hero_key, 0)
            reward += self.kill_reward * (kills - prev_kills)
            reward += self.treasure_reward * (treasure - prev_treasure) / 100.0
            reward += self.hp_coef * (self._hero_hp() - prev_hp) / self._hero_max_hp
            new_dist = self._nearest_objective_dist()
            if prev_dist is not None and new_dist is not None:
                reward += self.approach_reward * (prev_dist - new_dist)
            if self._cleared():
                reward += self.clear_bonus
                done = True

        if self.steps >= self.max_steps:
            done = True

        info = {"steps": self.steps, "cleared": self._cleared(), "alive": self._hero_alive()}
        obs = "" if done else self._obs()
        return obs, reward, done, info

    # --- helpers -----------------------------------------------------------

    def _obs(self) -> str:
        return self.conveyor.render(self.world, self.hero_id)

    def _hero_alive(self) -> bool:
        return self._hero_entity() is not None

    def _hero_entity(self) -> Entity | None:
        for e in self.world.query().with_all([Position]).execute_entities():
            if e.id == self.hero_id:
                return e
        return None

    def _hero_hp(self) -> int:
        hero = self._hero_entity()
        return hero.get_component(Health).current if hero is not None else 0

    def _objectives(self) -> list[tuple[int, int]]:
        # An objective is a monster (enemy Team) or a chest (Treasure) — by component.
        cells: list[tuple[int, int]] = []
        for e in self.world.query().with_all([Position]).execute_entities():
            is_monster = e.has_component(Team) and e.get_component(Team).team_id == "monsters"
            if is_monster or e.has_component(Treasure):
                pos = e.get_component(Position)
                cells.append((pos.x, pos.y))
        return cells

    def _nearest_objective_dist(self) -> int | None:
        hero = self._hero_entity()
        if hero is None:
            return None
        hp = hero.get_component(Position)
        objectives = self._objectives()
        if not objectives:
            return 0
        return min(abs(ox - hp.x) + abs(oy - hp.y) for ox, oy in objectives)

    def _cleared(self) -> bool:
        return not self._objectives()
