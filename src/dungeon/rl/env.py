"""RL environments wrapping the Phase 0 ECS dungeon.

One policy-controlled hero is the rewarded/observed learner. Training arenas can keep additional
policy-controlled heroes, which share the same action, and/or scripted hero allies; monsters keep
running the scripted AI. The learner observes **only** the conveyor's prose — never raw ECS state —
which is the whole point of the lens. Reward is computed from ground truth (reward is part of the
environment, not the observation).

Stepping reuses the real tick pipeline so deaths are handled by the existing death
observer. A small :class:`RLOverrideSystem` slots between the scripted AI and
movement (``AFTER`` AI, ``BEFORE`` movement) and overwrites selected heroes'
intents with the chosen action.

The arena-construction and world-query helpers below are shared with the Phase 2
trust arena (:mod:`dungeon.evolve.env`); :class:`DungeonEnv` is the Phase 1 caller.
"""

from dataclasses import dataclass
from typing import Any

from relics.query import QueryBuilder

from dungeon.clock import Clock
from dungeon.components import AgentTag, Dead, Health, Hero, Intent, Monster, Position, Treasure
from dungeon.conveyor.template import TemplateProseConveyor
from dungeon.observers import make_death_observer
from dungeon.outcomes import OutcomeLog
from dungeon.spatial import attach_position_index
from dungeon.systems import (
    CombatSystem,
    DoorOpenSystem,
    LootSystem,
    MovementSystem,
    ScriptedAISystem,
)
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
    Intent(loot=True),  # loot a nearby chest / hold
    Intent(open=True),  # open a nearby door / hold
)
ACTION_NAMES: tuple[str, ...] = ("wait", "north", "south", "east", "west", "attack", "loot", "open")
N_ACTIONS = len(ACTIONS)


class RLOverrideSystem(System):
    """Overwrite selected heroes' intents with the policy's chosen action."""

    def __init__(self) -> None:
        super().__init__()
        self.hero_ids: set[EntityId] = set()
        self.pending_action: int = 0
        self.pending_actions: dict[EntityId, int] = {}

    def deps(self) -> dict:
        return {RunOrder.AFTER: [ScriptedAISystem], RunOrder.BEFORE: [DoorOpenSystem]}

    def query(self) -> QueryBuilder:
        return self.q.with_all([AgentTag, Position, Intent]).with_none([Dead])

    def process(self, entities: list[Entity], components: list, delta: float) -> None:
        for entity in entities:
            if entity.id in self.hero_ids:
                action = self.pending_actions.get(entity.id, self.pending_action)
                replace_component(entity, ACTIONS[action])


# --- shared arena machinery (used by DungeonEnv and the Phase 2 trust arena) ----------


@dataclass
class ArenaHandle:
    """Everything a stepping loop needs after building a fresh arena world."""

    world: World
    outcome: OutcomeLog
    override: RLOverrideSystem
    hero_id: EntityId
    rl_hero_ids: tuple[EntityId, ...]
    scripted_hero_ids: tuple[EntityId, ...]
    hero_key: str
    hero_max_hp: int


def _hero_sort_key(entity: Entity) -> tuple[int, int, str]:
    pos = entity.get_component(Position)
    return (pos.y, pos.x, str(entity.id))


def build_arena(
    dungeon: DungeonMap,
    *,
    n_rl_heroes: int = 1,
    n_scripted_heroes: int | None = None,
) -> ArenaHandle:
    """Build a fresh world, removing surplus heroes at the entity level before systems attach."""
    if n_rl_heroes < 1:
        raise ValueError("n_rl_heroes must be at least 1")
    if n_scripted_heroes is not None and n_scripted_heroes < 0:
        raise ValueError("n_scripted_heroes must be non-negative")

    world = World()
    populate_world(world, dungeon)
    heroes = sorted(world.query().with_all([Hero, Position]).execute_entities(), key=_hero_sort_key)
    if len(heroes) < n_rl_heroes:
        raise ValueError(f"requested {n_rl_heroes} RL heroes, but map only has {len(heroes)}")
    rl_heroes = heroes[:n_rl_heroes]
    scripted_pool = heroes[n_rl_heroes:]
    scripted_heroes = (
        scripted_pool if n_scripted_heroes is None else scripted_pool[:n_scripted_heroes]
    )
    keep_ids = {hero.id for hero in [*rl_heroes, *scripted_heroes]}
    for hero in heroes:
        if hero.id not in keep_ids:
            world.remove(hero)

    attach_position_index(world, dungeon.width, dungeon.height)
    grid = build_grid(dungeon)

    outcome = OutcomeLog()
    override = RLOverrideSystem()
    world.register_system(ScriptedAISystem(grid))
    world.register_system(override)
    world.register_system(DoorOpenSystem())
    world.register_system(MovementSystem(grid))
    world.register_system(CombatSystem(outcome))
    world.register_system(LootSystem(outcome))
    world.observe(make_death_observer(outcome, Clock()))

    hero = rl_heroes[0]
    override.hero_ids = {controlled.id for controlled in rl_heroes}
    return ArenaHandle(
        world=world,
        outcome=outcome,
        override=override,
        hero_id=hero.id,
        rl_hero_ids=tuple(controlled.id for controlled in rl_heroes),
        scripted_hero_ids=tuple(scripted.id for scripted in scripted_heroes),
        hero_key=str(hero.id),
        hero_max_hp=hero.get_component(Health).maximum,
    )


def hero_alive(world: World, hero_id: EntityId) -> bool:
    return hero_id in world.query().with_all([Hero]).with_none([Dead]).execute_ids()


def hero_entity(world: World, hero_id: EntityId) -> Entity | None:
    return world.get_entity(hero_id) if hero_alive(world, hero_id) else None


def hero_hp(world: World, hero_id: EntityId) -> int:
    hero = hero_entity(world, hero_id)
    return hero.get_component(Health).current if hero is not None else 0


def monster_cells(world: World) -> list[tuple[int, int]]:
    living = world.query().with_all([Monster]).with_none([Dead]).execute_entities()
    return [(p.x, p.y) for e in living for p in [e.get_component(Position)]]


def treasure_cells(world: World) -> list[tuple[int, int]]:
    chests = world.query().with_all([Treasure, Position]).execute_entities()
    return [(p.x, p.y) for e in chests for p in [e.get_component(Position)]]


def nearest_dist(origin: Position, cells: list[tuple[int, int]]) -> int | None:
    """Manhattan distance to the nearest cell; ``0`` if none remain, ``None`` if no origin."""
    if not cells:
        return 0
    return min(abs(cx - origin.x) + abs(cy - origin.y) for cx, cy in cells)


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
    """Gym-style environment over the ECS. The first RL hero is observed and rewarded."""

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
        n_rl_heroes: int = 1,
        n_scripted_heroes: int | None = 0,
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
        self.n_rl_heroes = n_rl_heroes
        self.n_scripted_heroes = n_scripted_heroes

        self.world: World
        self.outcome: OutcomeLog
        self._override: RLOverrideSystem
        self.hero_id: EntityId
        self.rl_hero_ids: tuple[EntityId, ...]
        self._hero_key: str
        self._hero_max_hp: int
        self.steps: int = 0

    # --- lifecycle ---------------------------------------------------------

    def reset(self) -> str:
        arena = build_arena(
            self.dungeon,
            n_rl_heroes=self.n_rl_heroes,
            n_scripted_heroes=self.n_scripted_heroes,
        )
        self.world = arena.world
        self.outcome = arena.outcome
        self._override = arena.override
        self.hero_id = arena.hero_id
        self.rl_hero_ids = arena.rl_hero_ids
        self._hero_key = arena.hero_key
        self._hero_max_hp = arena.hero_max_hp
        self.steps = 0
        return self._obs()

    def reset_all(self) -> dict[EntityId, str]:
        self.reset()
        return self._all_obs()

    def step(self, action: int) -> tuple[str, float, bool, dict[str, Any]]:
        obs, reward, done, info = self.step_many({self.hero_id: action})
        return obs.get(self.hero_id, ""), reward, done, info

    def step_many(
        self, actions: dict[EntityId, int]
    ) -> tuple[dict[EntityId, str], float, bool, dict[str, Any]]:
        prev_hp = self._hero_hp()
        prev_kills = self.outcome.kills.get(self._hero_key, 0)
        prev_treasure = self.outcome.treasure.get(self._hero_key, 0)
        prev_dist = self._nearest_objective_dist()

        self._override.pending_actions = {
            hero_id: action for hero_id, action in actions.items() if hero_id in self.rl_hero_ids
        }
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
        obs = {} if done else self._all_obs()
        return obs, reward, done, info

    # --- helpers -----------------------------------------------------------

    def _obs(self) -> str:
        return self.conveyor.render(self.world, self.hero_id)

    def _all_obs(self) -> dict[EntityId, str]:
        return {
            hero_id: self.conveyor.render(self.world, hero_id)
            for hero_id in self.rl_hero_ids
            if hero_alive(self.world, hero_id)
        }

    def _hero_alive(self) -> bool:
        return hero_alive(self.world, self.hero_id)

    def _hero_entity(self) -> Entity | None:
        return hero_entity(self.world, self.hero_id)

    def _hero_hp(self) -> int:
        return hero_hp(self.world, self.hero_id)

    def _objectives(self) -> list[tuple[int, int]]:
        # Objectives = living monsters (Monster ∩ not-Dead) plus every remaining chest.
        return monster_cells(self.world) + treasure_cells(self.world)

    def _nearest_objective_dist(self) -> int | None:
        hero = self._hero_entity()
        if hero is None:
            return None
        return nearest_dist(hero.get_component(Position), self._objectives())

    def _cleared(self) -> bool:
        return not self._objectives()
