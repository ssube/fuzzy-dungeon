"""A conveyor whose behavior is a *genome*: how it allocates a fixed prose budget.

The Phase-1 :class:`~dungeon.conveyor.template.TemplateProseConveyor` reports the nearest
entities by raw proximity. A :class:`GenomeConveyor` instead prioritizes which nearby
entities spend the (capped) token budget by an emphasis weight per kind — that allocation
*is* the trainable conveyance for Phase 2's evolutionary outer loop. There is deliberately
no honesty/lie axis: the only thing that varies is what to emphasize within the cap, so a
conveyor that serves heterogeneous goals well is one whose allocation is balanced.

The genome lives in the world as a :class:`~dungeon.components.ConveyorGene` component on a
conveyor entity; :func:`from_gene` builds the projector for it. Phase 3 reuses the genome's
:func:`gather` once and renders it into the ``text`` (keyword) or ``json`` channel; the ``prose``
channel feeds the same slice to an LLM (see :mod:`dungeon.conveyor.lens`).
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass

from dungeon.components import ConveyorGene, Health, LensGene, MemoryGene, Position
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

# Vision lens (LensGene) bandwidth/fidelity exploration ranges.
BLUR_RANGE = (0.0, 2.0)
MASK_RANGE = (0.0, 0.5)
BIT_DEPTH_CHOICES = (2, 4, 8, 256)
CROP_CHOICES = (5, 7, 9)
# Memory lens (MemoryGene) ranges.
DECAY_RANGE = (0.0, 0.1)
MEM_BLUR_RANGE = (0.0, 1.5)
NOISE_RANGE = (0.0, 0.2)


@dataclass(frozen=True)
class Entry:
    """One perceived entity in a gathered slice: its kind and relative offset/distance."""

    kind: str
    dx: int
    dy: int
    dist: int


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _emphasis_for(kind: str, emphasis: tuple[float, float, float]) -> float:
    return emphasis[_EMPHASIS_KINDS.index(kind)] if kind in _EMPHASIS_KINDS else 0.0


def gather(
    world: World, observer_id: EntityId, gene: ConveyorGene
) -> tuple[str | None, list[Entry]]:
    """The genome's slice: ``(self health bucket | None, emphasis-prioritized entries)``.

    Scores each in-range entity by emphasis-weighted proximity, keeps the top ``max_entities``.
    This is the single ground-truth read every text channel (``text``/``json``/``prose``) renders
    from, so they stay consistent interpretations of one slice.
    """
    observer = world.get_entity(observer_id)
    opos = observer.get_component(Position)
    self_hp = (
        _bucket_health(observer.get_component(Health)) if observer.has_component(Health) else None
    )

    scored: list[tuple[float, int, EntityId]] = []
    for dist, eid in nearby(world, observer_id, gene.radius):
        weight = _emphasis_for(_kind(world, eid), gene.emphasis)
        if weight <= 0.0:
            continue
        scored.append((weight / (1 + dist), dist, eid))
    scored.sort(key=lambda t: (-t[0], t[1], str(t[2])))

    entries: list[Entry] = []
    for _, dist, eid in scored[: gene.max_entities]:
        pos = world.get_entity(eid).get_component(Position)
        entries.append(Entry(_kind(world, eid), pos.x - opos.x, pos.y - opos.y, dist))
    return self_hp, entries


def as_text(self_hp: str | None, entries: list[Entry]) -> str:
    """The ``text`` channel: a keyword word-list (e.g. ``"monster east near"``)."""
    lines = [GOAL_LINE]
    if self_hp is not None:
        lines.append(f"self health {self_hp}")
    for e in entries:
        parts = [e.kind]
        if e.dist <= 1:
            parts.append("adjacent")
        parts.extend(_bearing(e.dx, e.dy))
        parts.append(_bucket_distance(e.dist))
        lines.append(" ".join(parts))
    return "\n".join(lines)


def as_json(self_hp: str | None, entries: list[Entry]) -> str:
    """The ``json`` channel: the raw structured slice."""
    return json.dumps(
        {
            "goal": "clear the dungeon",
            "self": {"health": self_hp},
            "entities": [{"kind": e.kind, "dx": e.dx, "dy": e.dy, "dist": e.dist} for e in entries],
        }
    )


def cap_tokens(text: str, max_tokens: int) -> str:
    """Truncate to ``max_tokens`` whitespace tokens — the literal length cap."""
    tokens = text.split()
    return text if len(tokens) <= max_tokens else " ".join(tokens[:max_tokens])


class GenomeConveyor:
    """Render the genome's slice to the keyword ``text`` channel (Phase-2 behavior preserved)."""

    def __init__(self, gene: ConveyorGene, *, max_tokens: int = 48) -> None:
        self.gene = gene
        self.max_tokens = max_tokens

    def render(self, world: World, observer_id: EntityId) -> str:
        self_hp, entries = gather(world, observer_id, self.gene)
        return cap_tokens(as_text(self_hp, entries), self.max_tokens)

    async def project(self, world: World, observer_id: EntityId) -> str:
        return self.render(world, observer_id)


def from_gene(gene: ConveyorGene, *, max_tokens: int = 48) -> GenomeConveyor:
    """Build the projector for a conveyor entity's genome."""
    return GenomeConveyor(gene, max_tokens=max_tokens)


def random_gene(rng: random.Random, *, modality: str = "text") -> ConveyorGene:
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
        modality=modality,
    )


def mutate_gene(gene: ConveyorGene, rng: random.Random, *, scale: float = 0.5) -> ConveyorGene:
    """A mutated child: gaussian jitter on emphasis, +/-1 on the bandwidth caps, all clamped.

    The text ``modality`` is the lens type and is preserved across mutation.
    """
    emphasis = tuple(
        _clamp(w + rng.gauss(0.0, scale), *EMPHASIS_RANGE) for w in gene.emphasis
    )
    radius = int(_clamp(gene.radius + rng.choice((-1, 0, 1)), *RADIUS_RANGE))
    max_entities = int(_clamp(gene.max_entities + rng.choice((-1, 0, 1)), *MAX_ENTITIES_RANGE))
    return ConveyorGene(
        emphasis=(emphasis[0], emphasis[1], emphasis[2]),
        radius=radius,
        max_entities=max_entities,
        modality=gene.modality,
    )


def _step_choice(value: int, choices: tuple[int, ...], rng: random.Random) -> int:
    """Move to an adjacent option in ``choices`` (or stay) — discrete mutation."""
    idx = choices.index(value) if value in choices else 0
    idx = max(0, min(len(choices) - 1, idx + rng.choice((-1, 0, 1))))
    return choices[idx]


def random_lens_gene(rng: random.Random, modality: str, *, crop: int | None = None) -> LensGene:
    """Seed a vision lens: random blur/mask/bit-depth/crop — its bandwidth/fidelity."""
    if modality in {"indexed", "purpose"}:
        return LensGene(
            modality=modality,
            blur=0.0,
            mask=0.0,
            bit_depth=256,
            crop=crop if crop is not None else rng.choice(CROP_CHOICES),
        )
    return LensGene(
        modality=modality,
        blur=rng.uniform(*BLUR_RANGE),
        mask=rng.uniform(*MASK_RANGE),
        bit_depth=rng.choice(BIT_DEPTH_CHOICES),
        crop=crop if crop is not None else rng.choice(CROP_CHOICES),
    )


def mutate_lens_gene(gene: LensGene, rng: random.Random, *, scale: float = 0.4) -> LensGene:
    """Jitter the vision lens's fidelity; the modality (lens type) is preserved."""
    if gene.modality in {"indexed", "purpose"}:
        return gene
    return LensGene(
        modality=gene.modality,
        blur=_clamp(gene.blur + rng.gauss(0.0, scale), *BLUR_RANGE),
        mask=_clamp(gene.mask + rng.gauss(0.0, scale * 0.3), *MASK_RANGE),
        bit_depth=_step_choice(gene.bit_depth, BIT_DEPTH_CHOICES, rng),
        crop=_step_choice(gene.crop, CROP_CHOICES, rng),
    )


def random_memory_gene(rng: random.Random) -> MemoryGene:
    """Seed the memory lens: random decay/blur/noise — how faithfully it remembers."""
    return MemoryGene(
        decay=rng.uniform(*DECAY_RANGE),
        blur=rng.uniform(*MEM_BLUR_RANGE),
        noise=rng.uniform(*NOISE_RANGE),
        crop=rng.choice(CROP_CHOICES),
    )


def mutate_memory_gene(gene: MemoryGene, rng: random.Random, *, scale: float = 0.1) -> MemoryGene:
    """Jitter the memory lens's forgetting/fallibility."""
    return MemoryGene(
        decay=_clamp(gene.decay + rng.gauss(0.0, scale * 0.25), *DECAY_RANGE),
        blur=_clamp(gene.blur + rng.gauss(0.0, scale * 3), *MEM_BLUR_RANGE),
        noise=_clamp(gene.noise + rng.gauss(0.0, scale * 0.5), *NOISE_RANGE),
        crop=_step_choice(gene.crop, CROP_CHOICES, rng),
    )
