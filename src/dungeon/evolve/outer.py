"""The outer evolutionary loop: aggregate trust-weighted success, evolve the lenses.

Each generation: build the lens stack from the population's genes; for every goal, run the inner
loop to learn a policy + trust over the *whole* stack; deposit each cohort's return-weighted path
into the shared memory map; record each cohort's edges onto its delegate; read conveyor fitness
``F_j = Σ_i w_ij·R_i`` off the graph (over every lens, none privileged); decay the memory map;
snapshot the world as ``gen_n`` (plus the prose cache, the one non-recomputable channel); then
truncation-select + mutate each gene-type pool. Degenerate (e.g. fixated) lenses are *observed*,
not targeted.
"""

import json
import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from dungeon.components import Goal, TraversalMap
from dungeon.conveyor.lens import Lens
from dungeon.conveyor.llm import CachingAdapter, FakeAdapter, OllamaAdapter, OpenRouterAdapter
from dungeon.conveyor.llm.base import LLMAdapter
from dungeon.evolve.env import TrustArena
from dungeon.evolve.goals import default_goals
from dungeon.evolve.inner import rollout, train_cohort
from dungeon.evolve.metrics import ablation_sweep, cross_goal_transfer
from dungeon.evolve.population import DEFAULT_LAYERS, Population
from dungeon.rl.env import simple_arena
from dungeon.rl.trust_policy import MultiModalTrustPolicy
from dungeon.worldmap import DungeonMap


@dataclass
class GenerationStats:
    generation: int
    fitness: list[float]  # F_j over every lens, read from the graph
    conveyor_names: list[str]  # channel id per fitness entry (canonical order)
    returns: dict[str, float]  # R_i per goal
    channel_trust: dict[str, dict[str, float]]  # per goal: trust over all channels
    transfer: float  # cross-goal (goal-swap) transfer metric
    seeds: dict[str, int]  # per-goal cohort seed (for exact replay)


@dataclass
class EvolveResult:
    population: Population
    stats: list[GenerationStats] = field(default_factory=list)
    ablation: dict[str, float] = field(default_factory=dict)
    # The final generation's trained heroes, kept so a caller can showcase the best one live.
    policies: dict[str, MultiModalTrustPolicy] = field(default_factory=dict)
    lenses: list[Lens] = field(default_factory=list)
    goals: list[Goal] = field(default_factory=list)
    dim: int = 0
    max_steps: int = 0


def make_adapter(backend: str) -> CachingAdapter:
    """Wrap the chosen prose backend in a cache (hermetic ``fake`` for tests; real otherwise)."""
    base: LLMAdapter
    if backend == "fake":
        base = FakeAdapter()
    elif backend == "openrouter":
        base = OpenRouterAdapter()
    else:
        base = OllamaAdapter()
    return CachingAdapter(base)


def _ablation_stacks(layers: tuple[str, ...]) -> list[tuple[str, set[str]]]:
    active = set(layers)
    text_mods = active & {"text", "json", "prose"}
    stacks: list[tuple[str, set[str]]] = [("text", text_mods)]
    for m in ("colormap", "indexed", "purpose", "depth", "heatmap"):
        if m in active:
            stacks.append((f"+{m}", text_mods | {m}))
    stacks.append(("all", active))
    return stacks


def evolve(
    *,
    generations: int = 5,
    pop_size: int = 8,
    dungeon: DungeonMap | None = None,
    layers: tuple[str, ...] = DEFAULT_LAYERS,
    llm_backend: str = "fake",
    model: str = "",
    n_vision_per_modality: int = 1,
    indexed_size: int = 7,
    purpose_size: int = 7,
    deposit_rollouts: int = 3,
    max_steps: int = 60,
    max_tokens: int = 48,
    dim: int = 96,
    updates: int = 30,
    episodes_per_update: int = 6,
    policy_net: str = "mlp",
    survivor_flee_reward: float = 0.1,
    survivor_terminal_health_reward: float = 2.0,
    parking_penalty: float = 0.0,
    parking_turns: int = 3,
    n_rl_heroes: int = 1,
    n_scripted_heroes: int | None = 0,
    goal_counts: Mapping[str, int] | None = None,
    seed: int = 0,
    relics_dir: str | Path = "relics",
    log: bool = False,
    on_generation: Callable[[GenerationStats, TraversalMap | None], None] | None = None,
) -> EvolveResult:
    rng = random.Random(seed)
    dungeon = dungeon or simple_arena()
    n_monsters = len(dungeon.spawns.get("monsters", []))
    n_treasure = len(dungeon.spawns.get("treasure", []))
    goals = default_goals(n_monsters, n_treasure, max_steps, counts=goal_counts)
    if not goals:
        raise ValueError("at least one goal cohort is required")
    adapter = make_adapter(llm_backend)

    pop = Population.seed(
        pop_size=pop_size,
        goals=goals,
        rng=rng,
        width=dungeon.width,
        height=dungeon.height,
        layers=layers,
        n_vision_per_modality=n_vision_per_modality,
        indexed_size=indexed_size,
        purpose_size=purpose_size,
        max_tokens=max_tokens,
        model=model,
    )
    Path(relics_dir).mkdir(parents=True, exist_ok=True)
    result = EvolveResult(population=pop)

    for gen in range(generations):
        lenses = pop.lenses(adapter)
        returns: dict[str, float] = {}
        channel_trust: dict[str, dict[str, float]] = {}
        seeds: dict[str, int] = {}
        policies: dict[str, MultiModalTrustPolicy] = {}

        for i, goal in enumerate(goals):
            cohort_seed = seed + gen * 100 + i
            arena = TrustArena(
                dungeon,
                lenses,
                goal,
                max_steps=max_steps,
                survivor_flee_reward=survivor_flee_reward,
                survivor_terminal_health_reward=survivor_terminal_health_reward,
                parking_penalty=parking_penalty,
                parking_turns=parking_turns,
                n_rl_heroes=n_rl_heroes,
                n_scripted_heroes=n_scripted_heroes,
            )
            cohort = train_cohort(
                arena,
                dim=dim,
                updates=updates,
                episodes_per_update=episodes_per_update,
                policy_net=policy_net,
                seed=cohort_seed,
            )
            pop.record_cohort(goal, cohort.achieved_return, cohort.trust)
            for _ in range(deposit_rollouts):
                ret, visited = rollout(arena, cohort.policy, dim)
                pop.deposit(visited, ret)
            returns[goal.name] = cohort.achieved_return
            channel_trust[goal.name] = cohort.trust
            seeds[goal.name] = cohort_seed
            policies[goal.name] = cohort.policy

        fitness = pop.fitness()
        transfer = cross_goal_transfer(
            dungeon,
            lenses,
            policies[goals[0].name],
            goals[-1],
            dim,
            max_steps=max_steps,
            survivor_flee_reward=survivor_flee_reward,
            survivor_terminal_health_reward=survivor_terminal_health_reward,
            parking_penalty=parking_penalty,
            parking_turns=parking_turns,
            n_rl_heroes=n_rl_heroes,
            n_scripted_heroes=n_scripted_heroes,
        )
        pop.forget()
        pop.snapshot(f"gen_{gen}", str(relics_dir))
        (Path(relics_dir) / f"gen_{gen}.prose.json").write_text(json.dumps(adapter.dump()))

        stat = GenerationStats(
            generation=gen,
            fitness=fitness,
            conveyor_names=[str(c) for c in pop.conveyor_ids],
            returns=returns,
            channel_trust=channel_trust,
            transfer=transfer,
            seeds=seeds,
        )
        result.stats.append(stat)

        if log:
            best = max(range(len(fitness)), key=lambda j: fitness[j]) if fitness else -1
            fj = " ".join(f"{f:+.2f}" for f in fitness)
            rs = " ".join(f"{n}={r:+.2f}" for n, r in returns.items())
            print(f"gen {gen}: F_j=[{fj}]  best=#{best}  R[{rs}]  swap-transfer={transfer:+.2f}")

        if on_generation is not None:
            on_generation(stat, pop.traversal())

        if gen < generations - 1:
            pop.select_and_mutate(fitness, rng)
        else:
            # Keep the last generation's trained heroes + the lenses they trained on, so the
            # caller can rebuild a TrustArena and showcase the best hero in the viewer.
            result.policies = policies
            result.lenses = lenses
            result.goals = goals
            result.dim = dim
            result.max_steps = max_steps

    result.ablation = ablation_sweep(
        dungeon,
        pop.lenses(adapter),
        goals[0],
        dim,
        stacks=_ablation_stacks(layers),
        max_steps=max_steps,
        updates=max(5, updates // 3),
        episodes_per_update=max(2, episodes_per_update // 2),
        policy_net=policy_net,
        survivor_flee_reward=survivor_flee_reward,
        survivor_terminal_health_reward=survivor_terminal_health_reward,
        parking_penalty=parking_penalty,
        parking_turns=parking_turns,
        n_rl_heroes=n_rl_heroes,
        n_scripted_heroes=n_scripted_heroes,
        seed=seed,
    )
    return result
