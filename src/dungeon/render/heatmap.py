"""The ``heatmap`` layer — the success-weighted traversal map (stigmergy / the memory lens).

A shared, coevolving map written by the whole population's history: each cohort adds
return-weighted mass to the cells it visited, and every new agent reads it. It lives as a
:class:`TraversalMap` component on a singleton entity in the population world (so it round-trips
through ``save_relic``). ``decay`` is the forgetting rate applied between generations; ``degrade``
applies the memory lens's further fallibility (blur/noise) at read time — deterministically, so a
replay reproduces it exactly. This is also where superstition / path-dependence is *observed*: a
low decay can lock in whatever early agents happened to do.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from dungeon.components import Position, TraversalMap
from dungeon.render.layers import egocentric_crop
from dungeon.render.shaders import GaussianBlur
from relics import EntityId, World


def blank(width: int, height: int) -> TraversalMap:
    """An empty traversal map sized to the dungeon."""
    return TraversalMap(width=width, height=height, cells=(0.0,) * (width * height))


def find_traversal(world: World) -> tuple[EntityId, TraversalMap] | None:
    """The singleton ``(entity_id, TraversalMap)`` in this world, or ``None``."""
    for entity in world.query().with_all([TraversalMap]).execute_entities():
        return entity.id, entity.get_component(TraversalMap)
    return None


def accumulate(
    tmap: TraversalMap, visited: Iterable[tuple[int, int]], value: float
) -> TraversalMap:
    """Add ``value`` (the cohort's return) to every visited cell — success-weighted deposition."""
    cells = list(tmap.cells)
    for x, y in visited:
        if 0 <= x < tmap.width and 0 <= y < tmap.height:
            cells[y * tmap.width + x] += value
    return TraversalMap(width=tmap.width, height=tmap.height, cells=tuple(cells))


def decay(tmap: TraversalMap, rate: float) -> TraversalMap:
    """Multiplicative forgetting: ``cells *= (1 - rate)``. ``rate`` is the memory gene."""
    keep = 1.0 - rate
    return TraversalMap(
        width=tmap.width, height=tmap.height, cells=tuple(c * keep for c in tmap.cells)
    )


def field(tmap: TraversalMap) -> np.ndarray:
    """Raw ``[H, W]`` float32 view of the map (row-major)."""
    return np.asarray(tmap.cells, dtype=np.float32).reshape(tmap.height, tmap.width)


def normalized_field(tmap: TraversalMap) -> np.ndarray:
    """``[H, W]`` map scaled by peak magnitude into ``[-1, 1]`` (0 if empty)."""
    raw = field(tmap)
    peak = float(np.abs(raw).max())
    return raw / peak if peak > 0.0 else raw


def degrade(crop: np.ndarray, blur: float, noise: float) -> np.ndarray:
    """Apply the memory lens's read-time fallibility (deterministic, so replay is exact)."""
    out = crop
    if blur > 0.0:
        out = GaussianBlur(blur).apply(out)
    if noise > 0.0:
        idx = np.arange(out.size, dtype=np.int64).reshape(out.shape)
        pattern = ((idx * 2654435761) % 1000) / 1000.0 * 2.0 - 1.0  # deterministic in [-1, 1]
        out = out + noise * pattern.astype(np.float32)
    return out


def heatmap_crop(
    tmap: TraversalMap,
    world: World,
    hero_id: EntityId,
    k: int,
    *,
    blur: float = 0.0,
    noise: float = 0.0,
) -> np.ndarray:
    """Egocentric ``[k, k, 1]`` crop of the (normalized, degraded) memory map at the hero."""
    hero = world.get_entity(hero_id).get_component(Position)
    crop = egocentric_crop(normalized_field(tmap), hero.x, hero.y, k)[:, :, np.newaxis]
    return degrade(crop, blur, noise)
