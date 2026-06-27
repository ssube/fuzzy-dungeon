"""A conveyor whose behavior is a *genome*: how it allocates a fixed prose budget.

The Phase-1 :class:`~dungeon.conveyor.template.TemplateProseConveyor` reports the nearest
entities by raw proximity. A :class:`GenomeConveyor` instead prioritizes which nearby
entities spend the (capped) token budget by an emphasis weight per kind — that allocation
*is* the trainable conveyance for Phase 2's evolutionary outer loop. There is deliberately
no honesty/lie axis: the only thing that varies is what to emphasize within the cap, so a
conveyor that serves heterogeneous goals well is one whose allocation is balanced.

The genome lives in the world as a :class:`~dungeon.components.ConveyorGene` component on a
conveyor entity; :func:`from_gene` builds the projector for it.
"""

from __future__ import annotations

import random

from dungeon.components import ConveyorGene, Health, Position
from dungeon.conveyor.template import (
    GOAL_LINE,
    _bearing,
    _bucket_distance,
    _bucket_health,
    _kind,
)
from dungeon.spatial import nearby
from relics import EntityId, World

# Bandwidth bounds the genome may explore. Caps are clamped here so mutation stays sane and a
# conveyor can never widen its own perception without limit (the bandwidth constraint).
RADIUS_RANGE = (2, 12)
MAX_ENTITIES_RANGE = (1, 8)
EMPHASIS_RANGE = (0.0, 4.0)

# Order of the emphasis tuple; index aligns with ConveyorGene.emphasis.
_EMPHASIS_KINDS: tuple[str, ...] = ("monster", "treasure", "hero")


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _emphasis_for(kind: str, emphasis: tuple[float, float, float]) -> float:
    return emphasis[_EMPHASIS_KINDS.index(kind)] if kind in _EMPHASIS_KINDS else 0.0


class GenomeConveyor:
    """Render capped, directional prose, choosing *what to include* from a genome.

    Satisfies the :class:`~dungeon.conveyor.base.Conveyor` protocol (``render``/``project``).
    ``max_tokens`` is the shared length cap; the genome's ``radius``/``max_entities`` and
    emphasis decide which entities fill it.
    """

    def __init__(self, gene: ConveyorGene, *, max_tokens: int = 48) -> None:
        self.gene = gene
        self.max_tokens = max_tokens

    def render(self, world: World, observer_id: EntityId) -> str:
        observer = world.get_entity(observer_id)
        opos = observer.get_component(Position)
        lines = [GOAL_LINE]

        if observer.has_component(Health):
            lines.append(f"self health {_bucket_health(observer.get_component(Health))}")

        # Score each in-range entity by emphasis-weighted proximity, then keep the top
        # max_entities. Nearer + higher-emphasis kinds win the budget.
        scored: list[tuple[float, int, EntityId]] = []
        for dist, eid in nearby(world, observer_id, self.gene.radius):
            weight = _emphasis_for(_kind(world, eid), self.gene.emphasis)
            if weight <= 0.0:
                continue
            score = weight / (1 + dist)
            scored.append((score, dist, eid))

        # Sort by score desc, then distance asc, then id for a stable, deterministic order.
        scored.sort(key=lambda t: (-t[0], t[1], str(t[2])))
        for _, dist, eid in scored[: self.gene.max_entities]:
            pos = world.get_entity(eid).get_component(Position)
            parts = [_kind(world, eid)]
            if dist <= 1:
                parts.append("adjacent")
            parts.extend(_bearing(pos.x - opos.x, pos.y - opos.y))
            parts.append(_bucket_distance(dist))
            lines.append(" ".join(parts))

        return self._cap("\n".join(lines))

    def _cap(self, text: str) -> str:
        tokens = text.split()
        if len(tokens) <= self.max_tokens:
            return text
        return " ".join(tokens[: self.max_tokens])

    async def project(self, world: World, observer_id: EntityId) -> str:
        return self.render(world, observer_id)


def from_gene(gene: ConveyorGene, *, max_tokens: int = 48) -> GenomeConveyor:
    """Build the projector for a conveyor entity's genome."""
    return GenomeConveyor(gene, max_tokens=max_tokens)


def random_gene(rng: random.Random) -> ConveyorGene:
    """Seed a population member: random emphasis + bandwidth within the legal ranges."""
    emphasis = (
        rng.uniform(*EMPHASIS_RANGE),
        rng.uniform(*EMPHASIS_RANGE),
        rng.uniform(*EMPHASIS_RANGE),
    )
    return ConveyorGene(
        emphasis=emphasis,
        radius=rng.randint(*RADIUS_RANGE),
        max_entities=rng.randint(*MAX_ENTITIES_RANGE),
    )


def mutate_gene(gene: ConveyorGene, rng: random.Random, *, scale: float = 0.5) -> ConveyorGene:
    """A mutated child: gaussian jitter on emphasis, +/-1 on the bandwidth caps, all clamped."""
    emphasis = tuple(
        _clamp(w + rng.gauss(0.0, scale), *EMPHASIS_RANGE) for w in gene.emphasis
    )
    radius = int(_clamp(gene.radius + rng.choice((-1, 0, 1)), *RADIUS_RANGE))
    max_entities = int(_clamp(gene.max_entities + rng.choice((-1, 0, 1)), *MAX_ENTITIES_RANGE))
    return ConveyorGene(
        emphasis=(emphasis[0], emphasis[1], emphasis[2]),
        radius=radius,
        max_entities=max_entities,
    )
