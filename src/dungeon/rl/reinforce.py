"""REINFORCE training: heroes improve at clearing the dungeon through the prose lens.

The inner loop of the spec's two-loop design (conveyor fixed, agent does RL). Each
episode the hero acts on encoded prose only; we collect log-probs and rewards,
form discounted reward-to-go, normalize advantages across the batch, and take one
policy-gradient step. No trust, one conveyor, one goal — that is all Phase 1.
"""

from dataclasses import dataclass, field

import torch
from torch import nn
from torch.distributions import Categorical

from dungeon.rl.encode import encode_prose
from dungeon.rl.env import N_ACTIONS, DungeonEnv
from dungeon.rl.policy import build_policy_net


@dataclass
class TrainResult:
    policy: nn.Module
    returns: list[float] = field(default_factory=list)  # mean episode return per update

    @property
    def improved(self) -> bool:
        """True if the last fifth of updates out-returns the first fifth."""
        n = max(1, len(self.returns) // 5)
        return sum(self.returns[-n:]) / n > sum(self.returns[:n]) / n


def _rewards_to_go(rewards: list[float], gamma: float) -> list[float]:
    out: list[float] = []
    acc = 0.0
    for r in reversed(rewards):
        acc = r + gamma * acc
        out.append(acc)
    out.reverse()
    return out


def _run_episode(
    env: DungeonEnv, policy: nn.Module, dim: int
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[float]]:
    obs = env.reset_all()
    logps: list[torch.Tensor] = []
    entropies: list[torch.Tensor] = []
    rewards: list[float] = []
    done = False
    while not done:
        step_logps: list[torch.Tensor] = []
        step_entropies: list[torch.Tensor] = []
        actions: dict = {}
        for hero_id, hero_obs in obs.items():
            features = torch.from_numpy(encode_prose(hero_obs, dim))
            dist = Categorical(logits=policy(features))
            action = dist.sample()
            actions[hero_id] = int(action.item())
            step_logps.append(dist.log_prob(action))
            step_entropies.append(dist.entropy())
        if not actions:
            break
        logps.append(torch.stack(step_logps).sum())
        entropies.append(torch.stack(step_entropies).mean())
        obs, reward, done, _ = env.step_many(actions)
        rewards.append(reward)
    return logps, entropies, rewards


def train(
    env: DungeonEnv,
    *,
    dim: int = 128,
    updates: int = 60,
    episodes_per_update: int = 8,
    lr: float = 0.01,
    gamma: float = 0.99,
    entropy_coef: float = 0.01,
    seed: int = 0,
    policy_net: str = "mlp",
    log: bool = False,
) -> TrainResult:
    torch.manual_seed(seed)
    policy = build_policy_net(policy_net, dim, N_ACTIONS)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    result = TrainResult(policy=policy)

    for update in range(updates):
        batch_logps: list[torch.Tensor] = []
        batch_entropies: list[torch.Tensor] = []
        batch_returns: list[float] = []
        episode_totals: list[float] = []

        for _ in range(episodes_per_update):
            logps, entropies, rewards = _run_episode(env, policy, dim)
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

        mean_return = sum(episode_totals) / len(episode_totals)
        result.returns.append(mean_return)
        if log:
            print(f"update {update + 1:3d}/{updates}  mean_return {mean_return:+.3f}")

    return result
