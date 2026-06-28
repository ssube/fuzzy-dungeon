"""The evolved-hero driver and its trust HUD.

A :class:`TrustDriver` steps a :class:`TrustArena` with an already-trained
``MultiModalTrustPolicy`` — the Phase-3 counterpart of the scripted driver, run by the same
:func:`dungeon.sim.play` loop. :func:`trust_channels` builds the per-channel trust HUD that only
the evolved demo has to show (the traversal heatmap is shared by every mode, in ``sim``). Greedy,
so the showcase is deterministic.
"""

from collections import Counter

import torch

from dungeon.clock import Clock
from dungeon.conveyor.lens import Lens
from dungeon.evolve.channels import build_features
from dungeon.evolve.env import TrustArena
from dungeon.outcomes import OutcomeLog
from dungeon.rl.trust_policy import MultiModalTrustPolicy
from relics import World


class TrustDriver:
    """Drives a TrustArena with a fixed trust policy, greedily, one tick per :meth:`step`."""

    def __init__(self, arena: TrustArena, policy: MultiModalTrustPolicy, dim: int) -> None:
        self.arena = arena
        self.policy = policy
        self.dim = dim
        self.clock = Clock()
        self.world: World
        self.outcome: OutcomeLog

    async def begin_episode(self) -> None:
        self._obs = await self.arena.reset_all()
        self.world = self.arena.world
        self.outcome = self.arena.outcome

    async def step(self) -> bool:
        actions = {}
        with torch.no_grad():
            for hero_id, obs in self._obs.items():
                text_feats, image_layers = build_features(obs, self.arena.spec, self.dim)
                logits = self.policy(text_feats, image_layers)
                actions[hero_id] = int(torch.argmax(logits).item())
        self._obs, _, done, _ = await self.arena.step_many(actions)
        self.world = self.arena.world
        self.outcome = self.arena.outcome
        return done


def trust_channels(lenses: list[Lens], trust: dict[str, float]) -> list[tuple[str, float]]:
    """Pair each lens with its learned weight, labelled by modality (deduped when repeated)."""
    counts = Counter(lens.modality for lens in lenses)
    seen: dict[str, int] = {}
    out: list[tuple[str, float]] = []
    for lens in lenses:
        m = lens.modality
        if counts[m] > 1:
            seen[m] = seen.get(m, 0) + 1
            label = f"{m}#{seen[m]}"
        else:
            label = m
        out.append((label, trust.get(lens.name, 0.0)))
    return out
