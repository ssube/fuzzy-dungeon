"""The inner loop: a hero learns a policy *and* a trust weighting over the conveyor pool.

REINFORCE, like the Phase-1 trainer, but the observation each step is a *list* of proses
(one per conveyor). Each is encoded by the same hashed text head; the :class:`TrustPolicyNet`
combines them under a learned softmax trust and picks an action. After training we read off
the cohort's achieved return ``R_i`` and its trust vector ``w_i`` — the two quantities the
outer loop aggregates into conveyor fitness ``F_j = Σ_i w_ij·R_i``.
"""

from dataclasses import dataclass, field

import numpy as np
import torch
from torch.distributions import Categorical

from dungeon.evolve.env import TrustArena
from dungeon.rl.encode import encode_prose
from dungeon.rl.env import N_ACTIONS
from dungeon.rl.trust_policy import TrustPolicyNet


@dataclass
class CohortResult:
    policy: TrustPolicyNet
    trust: list[float]  # w_ij over the conveyor pool (learned, sums to 1)
    achieved_return: float  # R_i: mean episode return over a held-out eval batch
    returns: list[float] = field(default_factory=list)  # mean training return per update


def _rewards_to_go(rewards: list[float], gamma: float) -> list[float]:
    out: list[float] = []
    acc = 0.0
    for r in reversed(rewards):
        acc = r + gamma * acc
        out.append(acc)
    out.reverse()
    return out


def _encode_obs(obs: list[str], dim: int) -> torch.Tensor:
    """Stack the per-conveyor proses into a ``[n_conveyors, dim]`` feature matrix."""
    feats = np.stack([encode_prose(o, dim) for o in obs])
    return torch.from_numpy(feats)


def _run_episode(
    arena: TrustArena, policy: TrustPolicyNet, dim: int, *, grad: bool
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[float]]:
    obs = arena.reset()
    logps: list[torch.Tensor] = []
    entropies: list[torch.Tensor] = []
    rewards: list[float] = []
    done = False
    while not done:
        features = _encode_obs(obs, dim)
        logits = policy(features) if grad else policy(features).detach()
        dist = Categorical(logits=logits)
        action = dist.sample()
        if grad:
            logps.append(dist.log_prob(action))
            entropies.append(dist.entropy())
        obs, reward, done, _ = arena.step(int(action.item()))
        rewards.append(reward)
    return logps, entropies, rewards


def train_cohort(
    arena: TrustArena,
    *,
    dim: int = 96,
    updates: int = 40,
    episodes_per_update: int = 6,
    eval_episodes: int = 8,
    lr: float = 0.02,
    gamma: float = 0.99,
    entropy_coef: float = 0.01,
    seed: int = 0,
) -> CohortResult:
    torch.manual_seed(seed)
    policy = TrustPolicyNet(dim, arena.n_conveyors, N_ACTIONS)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    result = CohortResult(policy=policy, trust=[], achieved_return=0.0)

    for _ in range(updates):
        batch_logps: list[torch.Tensor] = []
        batch_entropies: list[torch.Tensor] = []
        batch_returns: list[float] = []
        episode_totals: list[float] = []

        for _ in range(episodes_per_update):
            logps, entropies, rewards = _run_episode(arena, policy, dim, grad=True)
            batch_logps.extend(logps)
            batch_entropies.extend(entropies)
            batch_returns.extend(_rewards_to_go(rewards, gamma))
            episode_totals.append(sum(rewards))

        returns = torch.tensor(batch_returns, dtype=torch.float32)
        advantages = (returns - returns.mean()) / (returns.std() + 1e-8)
        logp = torch.stack(batch_logps)
        entropy = torch.stack(batch_entropies).mean()
        loss = -(logp * advantages).mean() - entropy_coef * entropy

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        result.returns.append(sum(episode_totals) / len(episode_totals))

    # R_i: mean return over a held-out eval batch (sampled, no gradient).
    eval_totals = [
        sum(_run_episode(arena, policy, dim, grad=False)[2]) for _ in range(eval_episodes)
    ]
    result.achieved_return = sum(eval_totals) / len(eval_totals)
    result.trust = policy.trust_weights.tolist()
    return result
