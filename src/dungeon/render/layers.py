"""Ground-truth image layers: deterministic, egocentric storyboard-style segmentation.

A top-down ``K×K`` crop centered on the hero can be rendered as a one-hot palette ``colormap``,
an integer-valued ``indexed`` map, or a binary ``purpose`` mask. These are storyboard inputs the
spec's draw stage would condition on — rendered straight from ground truth, so they are the
cheapest, most-constrained image rungs. Arrays are channel-last ``[H, W, C]`` and indexed
``[y, x]`` to match the map/grid convention; out-of-bounds is zero-padded.
"""

from __future__ import annotations

import numpy as np

from dungeon.components import Door, Monster, Position, Treasure
from dungeon.render.palette import INDEX, P, entity_kind, index_of
from dungeon.worldmap import WALL, DungeonMap
from relics import EntityId, World

PURPOSE_CHANNELS: tuple[str, ...] = ("blocking", "interactive", "danger", "loot")
PURPOSE_INDEX: dict[str, int] = {name: i for i, name in enumerate(PURPOSE_CHANNELS)}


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


def indexed_map(world: World, dungeon: DungeonMap, hero_id: EntityId, k: int) -> np.ndarray:
    """Egocentric ``[k, k, 1]`` integer map: floor=0, wall=1, entities use palette ids."""
    grid = color_index_grid(world, dungeon).astype(np.int64, copy=False)
    hero = world.get_entity(hero_id).get_component(Position)
    return egocentric_crop(grid, hero.x, hero.y, k)[..., np.newaxis]


def purpose_grid(world: World, dungeon: DungeonMap) -> np.ndarray:
    """Full-map ``[H, W, 4]`` binary purpose grid.

    Channels are ``blocking``, ``interactive``, ``danger``, ``loot``. Walls and closed doors block;
    monsters, treasure, and doors are interactive; monsters are dangerous; treasure is loot.
    """
    grid = np.zeros((dungeon.height, dungeon.width, len(PURPOSE_CHANNELS)), dtype=np.float32)
    for y, row in enumerate(dungeon.tiles):
        for x, char in enumerate(row):
            if char == WALL:
                grid[y, x, PURPOSE_INDEX["blocking"]] = 1.0

    for entity in world.query().with_all([Position]).execute_entities():
        pos = entity.get_component(Position)
        if not (0 <= pos.y < dungeon.height and 0 <= pos.x < dungeon.width):
            continue
        if entity.has_component(Monster):
            grid[pos.y, pos.x, PURPOSE_INDEX["interactive"]] = 1.0
            grid[pos.y, pos.x, PURPOSE_INDEX["danger"]] = 1.0
        if entity.has_component(Treasure):
            grid[pos.y, pos.x, PURPOSE_INDEX["interactive"]] = 1.0
            grid[pos.y, pos.x, PURPOSE_INDEX["loot"]] = 1.0
        if entity.has_component(Door):
            grid[pos.y, pos.x, PURPOSE_INDEX["interactive"]] = 1.0
            if not entity.get_component(Door).open:
                grid[pos.y, pos.x, PURPOSE_INDEX["blocking"]] = 1.0
    return grid


def purpose_map(world: World, dungeon: DungeonMap, hero_id: EntityId, k: int) -> np.ndarray:
    """Egocentric ``[k, k, 4]`` purpose map centered on the hero."""
    hero = world.get_entity(hero_id).get_component(Position)
    return egocentric_crop(purpose_grid(world, dungeon), hero.x, hero.y, k)
