"""The ``depth`` layer: a geometric distance-to-wall field, the cheapest "fake-3D" signal.

Walls are static, so the distance from every floor cell to the nearest wall is computed **once
per map** by a multi-source BFS and cached; each observation is then just an egocentric crop of
that field (no per-tick raycasting, no facing). The field is normalized to ``[0, 1]`` (0 = wall,
1 = the most open cell) so the CV head sees a stable scale.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from dungeon.components import Position
from dungeon.render.layers import egocentric_crop
from dungeon.worldmap import WALL, DungeonMap
from relics import EntityId, World

_CACHE: dict[tuple[int, int, tuple[str, ...]], np.ndarray] = {}


def wall_distance_field(dungeon: DungeonMap) -> np.ndarray:
    """``[H, W]`` float32 distance from each cell to the nearest wall, normalized to ``[0, 1]``.

    Cached on the map's immutable tiles, so repeat calls within a run are free.
    """
    key = (dungeon.width, dungeon.height, tuple(dungeon.tiles))
    cached = _CACHE.get(key)
    if cached is not None:
        return cached

    height, width = dungeon.height, dungeon.width
    dist = np.full((height, width), -1, dtype=np.int64)
    queue: deque[tuple[int, int]] = deque()
    for y, row in enumerate(dungeon.tiles):
        for x, char in enumerate(row):
            if char == WALL:
                dist[y, x] = 0
                queue.append((x, y))

    while queue:
        x, y = queue.popleft()
        d = dist[y, x]
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if 0 <= nx < width and 0 <= ny < height and dist[ny, nx] < 0:
                dist[ny, nx] = d + 1
                queue.append((nx, ny))

    field = dist.astype(np.float32)
    field[field < 0] = 0.0  # cells with no wall reachable (degenerate maps)
    peak = float(field.max())
    if peak > 0.0:
        field /= peak
    _CACHE[key] = field
    return field


def depth_crop(world: World, dungeon: DungeonMap, hero_id: EntityId, k: int) -> np.ndarray:
    """Egocentric ``[k, k, 1]`` crop of the wall-distance field centered on the hero."""
    field = wall_distance_field(dungeon)
    hero = world.get_entity(hero_id).get_component(Position)
    crop = egocentric_crop(field, hero.x, hero.y, k)  # [k, k]
    return crop[:, :, np.newaxis]
