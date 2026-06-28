"""The inner loop: a hero learns a policy *and* a trust weighting over the lens stack.

REINFORCE, like the Phase-1 trainer, but each step's observation is the whole channel stack
(text + image lenses). Text channels are hash-encoded, image channels run through per-modality
CV heads, and the :class:`MultiModalTrustPolicy` combines them under one learned softmax trust
before picking an action. Rollouts are async (the ``prose`` lens awaits an LLM); after training we
read off the cohort's return ``R_i`` and its per-channel trust ``w_i`` — the quantities the outer
loop aggregates into ``F_j = Σ_i w_ij·R_i`` over *every* lens.
"""

import asyncio
from dataclasses import dataclass, field

import torch
from torch.distributions import Categorical

from dungeon.evolve.channels import build_features
from dungeon.evolve.env import TrustArena
from dungeon.rl.env import N_ACTIONS
from dungeon.rl.trust_policy import MultiModalTrustPolicy, build_multimodal_policy_net


@dataclass
class CohortResult:
    policy: MultiModalTrustPolicy
    trust: dict[str, float]  # channel name (conveyor entity id) -> learned weight, sums to 1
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


async def _run_episode(
    arena: TrustArena, policy: MultiModalTrustPolicy, dim: int, *, grad: bool
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[float]]:
    obs = await arena.reset_all()
    logps: list[torch.Tensor] = []
    entropies: list[torch.Tensor] = []
    rewards: list[float] = []
    done = False
    while not done:
        step_logps: list[torch.Tensor] = []
        step_entropies: list[torch.Tensor] = []
        actions: dict = {}
        for hero_id, hero_obs in obs.items():
            text_feats, image_layers = build_features(hero_obs, arena.spec, dim)
            logits = policy(text_feats, image_layers)
            if not grad:
                logits = logits.detach()
            dist = Categorical(logits=logits)
            action = dist.sample()
            actions[hero_id] = int(action.item())
            if grad:
                step_logps.append(dist.log_prob(action))
                step_entropies.append(dist.entropy())
        if not actions:
            break
        if grad:
            logps.append(torch.stack(step_logps).sum())
            entropies.append(torch.stack(step_entropies).mean())
        obs, reward, done, _ = await arena.step_many(actions)
        rewards.append(reward)
    return logps, entropies, rewards


def rollout(arena: TrustArena, policy: MultiModalTrustPolicy, dim: int) -> tuple[float, set]:
    """Run one sampled episode; return ``(total return, visited cells)`` for heatmap deposition."""
    _, _, rewards = asyncio.run(_run_episode(arena, policy, dim, grad=False))
    return sum(rewards), set(arena.visited)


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
    policy_net: str = "mlp",
) -> CohortResult:
    torch.manual_seed(seed)
    spec = arena.spec
    policy = build_multimodal_policy_net(
        policy_net, dim, len(spec.text_names), spec.image_specs, N_ACTIONS
    )
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    result = CohortResult(policy=policy, trust={}, achieved_return=0.0)

    for _ in range(updates):
        batch_logps: list[torch.Tensor] = []
        batch_entropies: list[torch.Tensor] = []
        batch_returns: list[float] = []
        episode_totals: list[float] = []

        for _ in range(episodes_per_update):
            logps, entropies, rewards = asyncio.run(_run_episode(arena, policy, dim, grad=True))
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
        sum(asyncio.run(_run_episode(arena, policy, dim, grad=False))[2])
        for _ in range(eval_episodes)
    ]
    result.achieved_return = sum(eval_totals) / len(eval_totals)
    result.trust = dict(zip(spec.channel_names, policy.trust_weights.tolist(), strict=True))
    return result
