"""The ``colormap`` layer: a deterministic, egocentric storyboard segmentation.

A top-down ``K×K`` crop centered on the hero, each cell one-hot over the :mod:`palette` classes
(terrain from the map, entities stamped by :class:`Position`). This is the storyboard the spec's
draw stage would condition on — rendered straight from ground truth, so it is the cheapest,
most-constrained image rung. Arrays are channel-last ``[H, W, C]`` and indexed ``[y, x]`` to match
the map/grid convention; out-of-bounds is zero-padded (an all-zero class vector).
"""

from __future__ import annotations

import numpy as np

from dungeon.components import Position
from dungeon.render.palette import INDEX, P, entity_kind, index_of
from dungeon.worldmap import WALL, DungeonMap
from relics import EntityId, World


def egocentric_crop(arr: np.ndarray, cx: int, cy: int, k: int) -> np.ndarray:
    """A ``k×k`` window of ``arr`` (indexed ``[y, x]``) centered on ``(cx, cy)``, zero-padded.

    Works for ``[H, W]`` or ``[H, W, C]`` arrays; the centre cell lands at ``(k//2, k//2)``.
    """
    half = k // 2
    y0, x0 = cy - half, cx - half
    height, width = arr.shape[:2]
    out = np.zeros((k, k, *arr.shape[2:]), dtype=arr.dtype)

    sy0, sy1 = max(0, y0), min(height, y0 + k)
    sx0, sx1 = max(0, x0), min(width, x0 + k)
    if sy1 > sy0 and sx1 > sx0:
        dy, dx = sy0 - y0, sx0 - x0
        out[dy : dy + (sy1 - sy0), dx : dx + (sx1 - sx0)] = arr[sy0:sy1, sx0:sx1]
    return out


def color_index_grid(world: World, dungeon: DungeonMap) -> np.ndarray:
    """Full-map ``[H, W]`` integer palette grid: terrain, with entities stamped on top."""
    grid = np.zeros((dungeon.height, dungeon.width), dtype=np.int64)  # floor == 0
    for y, row in enumerate(dungeon.tiles):
        for x, char in enumerate(row):
            if char == WALL:
                grid[y, x] = INDEX["wall"]
    for entity in world.query().with_all([Position]).execute_entities():
        pos = entity.get_component(Position)
        if 0 <= pos.y < dungeon.height and 0 <= pos.x < dungeon.width:
            grid[pos.y, pos.x] = index_of(entity_kind(world, entity.id))
    return grid


def color_index_map(world: World, dungeon: DungeonMap, hero_id: EntityId, k: int) -> np.ndarray:
    """Egocentric ``[k, k, P]`` one-hot colormap centered on the hero."""
    grid = color_index_grid(world, dungeon)
    one_hot = np.eye(P, dtype=np.float32)[grid]  # [H, W, P]
    hero = world.get_entity(hero_id).get_component(Position)
    return egocentric_crop(one_hot, hero.x, hero.y, k)
