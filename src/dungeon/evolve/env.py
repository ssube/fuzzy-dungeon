"""The Phase-2 arena: one hero, a *pool* of conveyors, one concrete goal.

Differs from the Phase-1 :class:`~dungeon.rl.env.DungeonEnv` in exactly two ways, reusing
its tick machinery (:func:`~dungeon.rl.env.build_arena` and the world-query helpers):

1. **Observation is a list** — one prose per conveyor in the pool. The trust policy encodes
   each and learns a weight over them, so the hero is choosing *whom to believe*.
2. **Reward is goal-conditioned** — shaped toward the hero's concrete :class:`Goal`
   condition (kills / chests / survival), with a terminal bonus when that condition is met.
"""

from collections.abc import Sequence
from typing import Any

from dungeon.components import Goal, Position
from dungeon.conveyor.genome import GenomeConveyor
from dungeon.evolve import goals as goal_rules
from dungeon.rl.env import (
    TICK_DELTA,
    ArenaHandle,
    build_arena,
    hero_alive,
    hero_entity,
    hero_hp,
    monster_cells,
    nearest_dist,
    treasure_cells,
)
from dungeon.worldmap import DungeonMap
from relics import EntityId, World


class TrustArena:
    """Single-hero env over a conveyor *pool*, rewarded toward one concrete goal."""

    def __init__(
        self,
        dungeon: DungeonMap,
        conveyors: Sequence[GenomeConveyor],
        goal: Goal,
        *,
        max_steps: int = 60,
        step_penalty: float = -0.01,
        approach_reward: float = 0.1,
        kill_reward: float = 1.0,
        treasure_reward: float = 1.0,
        survive_tick: float = 0.05,
        hp_coef: float = 0.5,
        death_penalty: float = -1.0,
        clear_bonus: float = 2.0,
    ) -> None:
        self.dungeon = dungeon
        self.conveyors = list(conveyors)
        self.goal = goal
        self.max_steps = max_steps
        self.step_penalty = step_penalty
        self.approach_reward = approach_reward
        self.kill_reward = kill_reward
        self.treasure_reward = treasure_reward
        self.survive_tick = survive_tick
        self.hp_coef = hp_coef
        self.death_penalty = death_penalty
        self.clear_bonus = clear_bonus

        self.world: World
        self.hero_id: EntityId
        self._handle: ArenaHandle
        self._hero_key: str
        self._hero_max_hp: int
        self._initial_treasure: int
        self.steps: int = 0

    @property
    def n_conveyors(self) -> int:
        return len(self.conveyors)

    # --- lifecycle ---------------------------------------------------------

    def reset(self) -> list[str]:
        handle = build_arena(self.dungeon)
        self._handle = handle
        self.world = handle.world
        self.hero_id = handle.hero_id
        self._hero_key = handle.hero_key
        self._hero_max_hp = handle.hero_max_hp
        self._initial_treasure = len(treasure_cells(self.world))
        self.steps = 0
        return self._obs()

    def step(self, action: int) -> tuple[list[str], float, bool, dict[str, Any]]:
        prev_hp = hero_hp(self.world, self.hero_id)
        prev_kills = self._kills()
        prev_collected = self._collected()
        prev_dist = self._goal_dist()

        self._handle.override.pending_action = action
        self.world.tick(TICK_DELTA)
        self.steps += 1

        reward = self.step_penalty
        done = False
        alive = hero_alive(self.world, self.hero_id)

        if not alive:
            reward += self.death_penalty
            done = True
        else:
            reward += self._goal_progress_reward(prev_kills, prev_collected)
            new_dist = self._goal_dist()
            if prev_dist is not None and new_dist is not None:
                reward += self.approach_reward * (prev_dist - new_dist)
            hp_delta = hero_hp(self.world, self.hero_id) - prev_hp
            reward += self.hp_coef * hp_delta / self._hero_max_hp
            if self._satisfied(alive):
                reward += self.clear_bonus
                done = True

        if self.steps >= self.max_steps:
            done = True

        info = {"steps": self.steps, "satisfied": self._satisfied(alive), "alive": alive}
        obs = [] if done else self._obs()
        return obs, reward, done, info

    # --- goal evaluation (concrete, query-backed) --------------------------

    def _kills(self) -> int:
        return self._handle.outcome.kills.get(self._hero_key, 0)

    def _collected(self) -> int:
        return self._initial_treasure - len(treasure_cells(self.world))

    def _satisfied(self, alive: bool) -> bool:
        return goal_rules.satisfied(
            self.goal,
            kills=self._kills(),
            collected=self._collected(),
            steps=self.steps,
            alive=alive,
        )

    def _goal_progress_reward(self, prev_kills: int, prev_collected: int) -> float:
        if self.goal.kind == goal_rules.KILL:
            return self.kill_reward * (self._kills() - prev_kills)
        if self.goal.kind == goal_rules.LOOT:
            return self.treasure_reward * (self._collected() - prev_collected)
        return self.survive_tick  # SURVIVE: a small reward for each tick lived

    def _goal_cells(self) -> list[tuple[int, int]]:
        if goal_rules.approaches_monsters(self.goal):
            return monster_cells(self.world)
        if goal_rules.approaches_treasure(self.goal):
            return treasure_cells(self.world)
        return []  # survivor has no objective to approach

    def _goal_dist(self) -> int | None:
        hero = hero_entity(self.world, self.hero_id)
        cells = self._goal_cells()
        if hero is None or not cells:
            return None
        return nearest_dist(hero.get_component(Position), cells)

    # --- observation -------------------------------------------------------

    def _obs(self) -> list[str]:
        return [conv.render(self.world, self.hero_id) for conv in self.conveyors]
