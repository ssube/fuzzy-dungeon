"""The outer evolutionary loop: aggregate trust-weighted success, evolve the conveyors.

Each generation: build the conveyor pool from the population's genes; for every goal, run
the inner loop to learn a policy + trust over the pool; record each cohort's edges onto its
delegate; read conveyor fitness ``F_j = Σ_i w_ij·R_i`` off the graph; snapshot the world as
``gen_n``; then truncation-select + mutate the genes into the next generation. We *observe*
whether degenerate (e.g. fixated) conveyors emerge and fade — we do not target it.
"""

import random
from dataclasses import dataclass, field
from pathlib import Path

from dungeon.evolve.env import TrustArena
from dungeon.evolve.goals import default_goals
from dungeon.evolve.inner import train_cohort
from dungeon.evolve.metrics import cross_goal_transfer
from dungeon.evolve.population import Population
from dungeon.rl.env import simple_arena
from dungeon.worldmap import DungeonMap


@dataclass
class GenerationStats:
    generation: int
    fitness: list[float]  # F_j across the conveyor pool, read from the graph
    returns: dict[str, float]  # R_i per goal
    trust: dict[str, list[float]]  # w_i per goal (over the pool)
    transfer: float  # cross-goal (goal-swap) transfer metric


@dataclass
class EvolveResult:
    population: Population
    stats: list[GenerationStats] = field(default_factory=list)


def evolve(
    *,
    generations: int = 5,
    pop_size: int = 8,
    dungeon: DungeonMap | None = None,
    max_steps: int = 60,
    max_tokens: int = 48,
    dim: int = 96,
    updates: int = 30,
    episodes_per_update: int = 6,
    seed: int = 0,
    relics_dir: str | Path = "relics",
    log: bool = False,
) -> EvolveResult:
    rng = random.Random(seed)
    dungeon = dungeon or simple_arena()
    n_monsters = len(dungeon.spawns.get("monsters", []))
    n_treasure = len(dungeon.spawns.get("treasure", []))
    goals = default_goals(n_monsters, n_treasure, max_steps)

    pop = Population.seed(pop_size=pop_size, goals=goals, rng=rng, max_tokens=max_tokens)
    Path(relics_dir).mkdir(parents=True, exist_ok=True)
    result = EvolveResult(population=pop)

    for gen in range(generations):
        conveyors = pop.conveyors()
        returns: dict[str, float] = {}
        trust: dict[str, list[float]] = {}
        policies = {}

        for i, goal in enumerate(goals):
            arena = TrustArena(dungeon, conveyors, goal, max_steps=max_steps)
            cohort = train_cohort(
                arena,
                dim=dim,
                updates=updates,
                episodes_per_update=episodes_per_update,
                seed=seed + gen * 100 + i,
            )
            pop.record_cohort(goal, cohort.achieved_return, cohort.trust)
            returns[goal.name] = cohort.achieved_return
            trust[goal.name] = cohort.trust
            policies[goal.name] = cohort.policy

        fitness = pop.fitness()
        transfer = cross_goal_transfer(
            dungeon, conveyors, policies[goals[0].name], goals[-1], dim, max_steps=max_steps
        )
        pop.snapshot(f"gen_{gen}", str(relics_dir))
        result.stats.append(
            GenerationStats(gen, fitness, returns, trust, transfer)
        )

        if log:
            best = max(range(len(fitness)), key=lambda j: fitness[j])
            fj = " ".join(f"{f:+.2f}" for f in fitness)
            rs = " ".join(f"{n}={r:+.2f}" for n, r in returns.items())
            print(
                f"gen {gen}: F_j=[{fj}]  best=conv{best}  R[{rs}]  "
                f"swap-transfer={transfer:+.2f}"
            )

        if gen < generations - 1:
            pop.select_and_mutate(fitness, rng)

    return result
