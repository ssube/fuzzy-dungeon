"""The falsifiability gate: goal-agnostic fidelity, plus the per-layer ablation comparison.

Two measurements, neither tied to one goal:

- **cross-goal (goal-swap) transfer** — a policy trained for goal G1 against a frozen lens stack,
  evaluated *unchanged* under goal G2. A lens that encoded only G1's answers transfers poorly; one
  that surfaced shared world structure lets the swapped-goal agent still do something sensible.
- **ablation sweep** — train a cohort under several lens subsets (the toggleable stack) and report
  mean return per subset: the controlled perception↔agency test for "which channel helps."

Superstition is *observed*, not asserted: the heatmap arm of an ablation simply shows up here as a
return number, to be read alongside the others — no test claims it must rise or fall.
"""

from collections.abc import Sequence

from dungeon.components import Goal
from dungeon.conveyor.lens import Lens
from dungeon.evolve.env import TrustArena
from dungeon.evolve.inner import rollout, train_cohort
from dungeon.rl.trust_policy import MultiModalTrustPolicy
from dungeon.worldmap import DungeonMap


def evaluate_policy(
    arena: TrustArena, policy: MultiModalTrustPolicy, dim: int, *, episodes: int = 8
) -> float:
    """Mean episode return of a frozen policy in ``arena`` (sampled actions, no gradient)."""
    totals = [rollout(arena, policy, dim)[0] for _ in range(episodes)]
    return sum(totals) / len(totals)


def cross_goal_transfer(
    dungeon: DungeonMap,
    lenses: Sequence[Lens],
    policy: MultiModalTrustPolicy,
    eval_goal: Goal,
    dim: int,
    *,
    max_steps: int = 60,
    episodes: int = 8,
    survivor_flee_reward: float = 0.1,
    survivor_terminal_health_reward: float = 2.0,
    parking_penalty: float = 0.0,
    parking_turns: int = 3,
    n_rl_heroes: int = 1,
    n_scripted_heroes: int | None = 0,
) -> float:
    """Evaluate a policy trained for one goal under ``eval_goal``, on the frozen lens stack."""
    arena = TrustArena(
        dungeon,
        lenses,
        eval_goal,
        max_steps=max_steps,
        survivor_flee_reward=survivor_flee_reward,
        survivor_terminal_health_reward=survivor_terminal_health_reward,
        parking_penalty=parking_penalty,
        parking_turns=parking_turns,
        n_rl_heroes=n_rl_heroes,
        n_scripted_heroes=n_scripted_heroes,
    )
    return evaluate_policy(arena, policy, dim, episodes=episodes)


def ablation_sweep(
    dungeon: DungeonMap,
    lenses: Sequence[Lens],
    goal: Goal,
    dim: int,
    *,
    stacks: Sequence[tuple[str, set[str]]],
    max_steps: int = 60,
    updates: int = 10,
    episodes_per_update: int = 4,
    policy_net: str = "mlp",
    survivor_flee_reward: float = 0.1,
    survivor_terminal_health_reward: float = 2.0,
    parking_penalty: float = 0.0,
    parking_turns: int = 3,
    n_rl_heroes: int = 1,
    n_scripted_heroes: int | None = 0,
    seed: int = 0,
) -> dict[str, float]:
    """Train a fresh cohort under each ``(label, active-modalities)`` subset; return R per stack."""
    results: dict[str, float] = {}
    for label, mods in stacks:
        subset = [lens for lens in lenses if lens.modality in mods]
        if not subset:
            continue
        arena = TrustArena(
            dungeon,
            subset,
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
            seed=seed,
        )
        results[label] = cohort.achieved_return
    return results
