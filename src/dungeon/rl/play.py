"""The Phase-1 driver: step a DungeonEnv with a trained REINFORCE policy, greedily.

The single-conveyor counterpart of the scripted and trust drivers, run by the same
:func:`dungeon.sim.play` loop. Its relic is a plain world snapshot (no genes — Phase 1 has none).
"""

import torch
from torch import nn

from dungeon.clock import Clock
from dungeon.outcomes import OutcomeLog
from dungeon.rl.encode import encode_prose
from dungeon.rl.env import DungeonEnv
from relics import World


class PolicyDriver:
    """Drives a DungeonEnv with a fixed prose-lens policy, greedily, one tick per :meth:`step`."""

    def __init__(self, env: DungeonEnv, policy: nn.Module, dim: int) -> None:
        self.env = env
        self.policy = policy
        self.dim = dim
        self.clock = Clock()
        self.world: World
        self.outcome: OutcomeLog

    async def begin_episode(self) -> None:
        self._obs = self.env.reset_all()
        self.world = self.env.world
        self.outcome = self.env.outcome

    async def step(self) -> bool:
        actions = {}
        with torch.no_grad():
            for hero_id, obs in self._obs.items():
                features = torch.from_numpy(encode_prose(obs, self.dim))
                actions[hero_id] = int(torch.argmax(self.policy(features)).item())
        self._obs, _, done, _ = self.env.step_many(actions)
        return done
