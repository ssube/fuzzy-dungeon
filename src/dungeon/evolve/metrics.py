"""The falsifiability gate: a fidelity metric independent of any single goal.

The spec insists we pin down a goal-agnostic fidelity measure before Phase 2 ships, or the
central claim ("the lens tends toward truth/balance") is untestable. We implement the
cheapest of its candidates — **cross-goal (goal-swap) transfer**: take a policy trained for
goal G1 against the frozen conveyor pool, evaluate it *unchanged* under a different goal G2,
and report the achieved return. A lens that encoded only G1's answers transfers poorly; one
that surfaced shared world structure lets the swapped-goal agent still do something sensible.
(Probe-recoverability is the natural next metric; deferred to keep Phase 2 bounded.)
"""

from collections.abc import Sequence

from torch.distributions import Categorical

from dungeon.components import Goal
from dungeon.conveyor.genome import GenomeConveyor
from dungeon.evolve.env import TrustArena
from dungeon.evolve.inner import _encode_obs
from dungeon.rl.trust_policy import TrustPolicyNet
from dungeon.worldmap import DungeonMap


def evaluate_policy(
    arena: TrustArena, policy: TrustPolicyNet, dim: int, *, episodes: int = 8
) -> float:
    """Mean episode return of a frozen policy in ``arena`` (sampled actions, no gradient)."""

    totals: list[float] = []
    for _ in range(episodes):
        obs = arena.reset()
        done = False
        total = 0.0
        while not done:
            logits = policy(_encode_obs(obs, dim)).detach()
            action = int(Categorical(logits=logits).sample().item())
            obs, reward, done, _ = arena.step(action)
            total += reward
        totals.append(total)
    return sum(totals) / len(totals)


def cross_goal_transfer(
    dungeon: DungeonMap,
    conveyors: Sequence[GenomeConveyor],
    policy: TrustPolicyNet,
    eval_goal: Goal,
    dim: int,
    *,
    max_steps: int = 60,
    episodes: int = 8,
) -> float:
    """Evaluate a policy trained for one goal under ``eval_goal``, on the frozen conveyors."""

    arena = TrustArena(dungeon, conveyors, eval_goal, max_steps=max_steps)
    return evaluate_policy(arena, policy, dim, episodes=episodes)
