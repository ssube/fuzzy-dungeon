"""The evolved-hero driver and its viewer extras (trust HUD + live traversal heatmap).

A :class:`TrustDriver` steps a :class:`TrustArena` with an already-trained
``MultiModalTrustPolicy`` — the Phase-3 counterpart of the scripted driver. The same
:func:`dungeon.sim.play` loop runs it; these helpers just supply the two evolved-only frames the
loop streams as extras: the per-channel trust HUD (sticky) and the growing traversal heatmap
(per-tick). Greedy, so the showcase is deterministic.
"""

from collections import Counter

import torch

from dungeon.bridge import SceneBridge
from dungeon.bridge.schema import build_heatmap_frame
from dungeon.clock import Clock
from dungeon.components import Position
from dungeon.conveyor.lens import Lens
from dungeon.evolve.channels import build_features
from dungeon.evolve.env import TrustArena
from dungeon.outcomes import OutcomeLog
from dungeon.render import heatmap as hm
from dungeon.rl.env import hero_entity
from dungeon.rl.trust_policy import MultiModalTrustPolicy
from relics import World

HEATMAP_EVERY = 3  # stream the (growing) traversal overlay every N ticks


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
        self._obs = await self.arena.reset()
        self.world = self.arena.world
        self.outcome = self.arena.outcome

    async def step(self) -> bool:
        text_feats, image_layers = build_features(self._obs, self.arena.spec, self.dim)
        with torch.no_grad():
            logits = self.policy(text_feats, image_layers)
        self._obs, _, done, _ = await self.arena.step(int(torch.argmax(logits).item()))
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


def heatmap_streamer(width: int, height: int, *, every: int = HEATMAP_EVERY):
    """A per-tick hook that accumulates where the hero walks and streams the growing overlay."""
    tmap = hm.blank(width, height)

    async def on_tick(driver: TrustDriver, bridge: SceneBridge | None) -> None:
        nonlocal tmap
        hero = hero_entity(driver.world, driver.arena.hero_id)
        if hero is not None:
            pos = hero.get_component(Position)
            tmap = hm.accumulate(tmap, [(pos.x, pos.y)], 1.0)
        if bridge is not None and driver.clock.tick % every == 0:
            await bridge.send_frame(build_heatmap_frame(tmap))

    return on_tick
