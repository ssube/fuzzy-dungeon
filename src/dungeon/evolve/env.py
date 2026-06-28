"""The Phase-3 arena: one hero, a *stack of trusted lenses*, one concrete goal.

Reuses the Phase-1 tick machinery (:func:`~dungeon.rl.env.build_arena` and the world-query
helpers) and differs in two ways:

1. **Observation is a channel stack** — each lens (text or image) renders one channel; the trust
   policy encodes them and learns a weight over the union, so the hero chooses *which lens to
   believe*. Rendering is async because the ``prose`` lens awaits an LLM.
2. **Reward is goal-conditioned** — shaped toward the hero's concrete :class:`Goal` condition
   (kills / chests / survival), with a terminal bonus when met.

The hero's visited cells are tracked each episode so the outer loop can deposit return-weighted
mass into the shared traversal map (the stigmergy memory lens).
"""

from collections.abc import Sequence
from typing import Any

from dungeon.components import Dead, Goal, Hero, Monster, Position, Treasure
from dungeon.conveyor.lens import Lens
from dungeon.evolve import goals as goal_rules
from dungeon.evolve.channels import Observation, StackSpec, stack_spec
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
    """Single-hero env over a *lens stack*, rewarded toward one concrete goal."""

    def __init__(
        self,
        dungeon: DungeonMap,
        lenses: Sequence[Lens],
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
        survivor_flee_reward: float = 0.1,
        survivor_terminal_health_reward: float = 2.0,
        survivor_parking_penalty: float = 0.0,
        survivor_parking_turns: int = 3,
        terminate_on_goal: bool = True,
        terminate_on_max_steps: bool = True,
    ) -> None:
        self.dungeon = dungeon
        self.lenses = list(lenses)
        self.spec: StackSpec = stack_spec(self.lenses)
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
        self.survivor_flee_reward = survivor_flee_reward
        self.survivor_terminal_health_reward = survivor_terminal_health_reward
        self.survivor_parking_penalty = survivor_parking_penalty
        self.survivor_parking_turns = survivor_parking_turns
        self.terminate_on_goal = terminate_on_goal
        self.terminate_on_max_steps = terminate_on_max_steps

        self.world: World
        self.hero_id: EntityId
        self._handle: ArenaHandle
        self._hero_key: str
        self._hero_max_hp: int
        self._initial_treasure: int
        self._survivor_parking_streak: int = 0
        self.steps: int = 0
        self.visited: set[tuple[int, int]] = set()

    @property
    def outcome(self):
        """The current episode's outcome log (deaths/kills/treasure), set by :meth:`reset`."""
        return self._handle.outcome

    # --- lifecycle ---------------------------------------------------------

    async def reset(self) -> Observation:
        handle = build_arena(self.dungeon)
        self._handle = handle
        self.world = handle.world
        self.hero_id = handle.hero_id
        self._hero_key = handle.hero_key
        self._hero_max_hp = handle.hero_max_hp
        self._initial_treasure = len(treasure_cells(self.world))
        self._survivor_parking_streak = 0
        self.steps = 0
        self.visited = set()
        self._mark_visited()
        return await self._obs()

    async def step(self, action: int) -> tuple[Observation, float, bool, dict[str, Any]]:
        prev_hp = hero_hp(self.world, self.hero_id)
        prev_kills = self._kills()
        prev_collected = self._collected()
        prev_dist = self._goal_dist()
        survivor_goal = self._survival_goal()
        prev_threat_dist = self._threat_dist() if survivor_goal else None
        prev_pos = self._hero_pos() if survivor_goal else None

        self._handle.override.pending_action = action
        self.world.tick(TICK_DELTA)
        self.steps += 1

        reward = self.step_penalty
        done = False
        alive = hero_alive(self.world, self.hero_id)

        satisfied = self._satisfied(alive)
        game_done = self._game_done()

        if not alive:
            reward += self.death_penalty
            done = True
        else:
            self._mark_visited()
            reward += self._goal_progress_reward(prev_kills, prev_collected)
            if survivor_goal:
                reward += self._survivor_distance_reward(prev_threat_dist)
                reward += self._survivor_parking_reward(prev_pos)
            else:
                new_dist = self._goal_dist()
                if prev_dist is not None and new_dist is not None:
                    reward += self.approach_reward * (prev_dist - new_dist)
            hp_delta = hero_hp(self.world, self.hero_id) - prev_hp
            reward += self.hp_coef * hp_delta / self._hero_max_hp
            if satisfied:
                reward += self.clear_bonus
            if self.terminate_on_goal and satisfied:
                done = True

        if game_done:
            done = True

        if self.terminate_on_max_steps and self.steps >= self.max_steps:
            done = True

        if done and alive and self._survival_goal():
            reward += (
                self.survivor_terminal_health_reward
                * hero_hp(self.world, self.hero_id)
                / self._hero_max_hp
            )

        info = {
            "steps": self.steps,
            "satisfied": satisfied,
            "game_done": game_done,
            "alive": alive,
        }
        obs = Observation() if done else await self._obs()
        return obs, reward, done, info

    def _mark_visited(self) -> None:
        hero = hero_entity(self.world, self.hero_id)
        if hero is not None:
            pos = hero.get_component(Position)
            self.visited.add((pos.x, pos.y))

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

    def _game_done(self) -> bool:
        a_hero = next(self.world.query().with_all([Hero]).with_none([Dead]).execute_ids(), None)
        a_monster = next(
            self.world.query().with_all([Monster]).with_none([Dead]).execute_ids(), None
        )
        if a_hero is None or a_monster is None:
            return True
        if self._initial_treasure > 0:
            return next(self.world.query().with_all([Treasure]).execute_ids(), None) is None
        return False

    def _goal_progress_reward(self, prev_kills: int, prev_collected: int) -> float:
        if self.goal.kind == goal_rules.KILL:
            return self.kill_reward * (self._kills() - prev_kills)
        if self.goal.kind == goal_rules.LOOT:
            return self.treasure_reward * (self._collected() - prev_collected)
        return self.survive_tick  # SURVIVE: a small reward for each tick lived

    def _survival_goal(self) -> bool:
        return self.goal.kind == goal_rules.SURVIVE

    def _hero_pos(self) -> tuple[int, int] | None:
        hero = hero_entity(self.world, self.hero_id)
        if hero is None:
            return None
        pos = hero.get_component(Position)
        return (pos.x, pos.y)

    def _threat_dist(self) -> int | None:
        hero = hero_entity(self.world, self.hero_id)
        if hero is None:
            return None
        return nearest_dist(hero.get_component(Position), monster_cells(self.world))

    def _survivor_distance_reward(self, prev_threat_dist: int | None) -> float:
        new_threat_dist = self._threat_dist()
        if prev_threat_dist is None or new_threat_dist is None:
            return 0.0
        return self.survivor_flee_reward * (new_threat_dist - prev_threat_dist)

    def _survivor_parking_reward(self, prev_pos: tuple[int, int] | None) -> float:
        if prev_pos is None:
            return 0.0
        if self._hero_pos() == prev_pos:
            self._survivor_parking_streak += 1
        else:
            self._survivor_parking_streak = 0
        if (
            self.survivor_parking_penalty <= 0.0
            or self._survivor_parking_streak < self.survivor_parking_turns
        ):
            return 0.0
        return -self.survivor_parking_penalty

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

    async def _obs(self) -> Observation:
        obs = Observation()
        for lens in self.lenses:
            value = await lens.produce(self.world, self.dungeon, self.hero_id)
            if lens.kind == "text":
                obs.text[lens.name] = value  # type: ignore[assignment]
            else:
                obs.images[lens.name] = value  # type: ignore[assignment]
        return obs
