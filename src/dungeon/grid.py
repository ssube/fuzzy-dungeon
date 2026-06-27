"""Static tile grid plus C-accelerated cardinal pathfinding via ``tcod.path``.

The grid owns a numpy cost array (floor = 1, wall = 0) derived once from the map.
Dynamic occupancy (other agents) is layered onto a per-call copy of that array, so
pathfinding stays in tcod's C core while still routing around whoever is standing
where this tick.
"""

import numpy as np
import tcod.path

Cell = tuple[int, int]


class Grid:
    def __init__(self, width: int, height: int, walls: set[Cell]) -> None:
        self.width = width
        self.height = height
        self.walls = walls
        # Cost array is indexed [y, x] to match tcod's (height, width) convention.
        self._base_cost = np.ones((height, width), dtype=np.int8)
        for x, y in walls:
            self._base_cost[y, x] = 0

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def is_wall(self, x: int, y: int) -> bool:
        return (x, y) in self.walls

    def walkable(self, x: int, y: int) -> bool:
        """A cell agents may stand on: in bounds and not a wall."""
        return self.in_bounds(x, y) and (x, y) not in self.walls

    def next_step(self, start: Cell, goal: Cell, blocked: set[Cell]) -> Cell | None:
        """First cell to move to along a shortest path from ``start`` to ``goal``.

        ``blocked`` cells (other agents) are impassable, except ``goal`` itself so an
        agent can path *up to* an enemy/treasure to act on it. Cardinal moves only.
        Returns ``None`` when no path exists or ``start == goal``.
        """

        if start == goal:
            return None

        cost = self._base_cost.copy()
        for bx, by in blocked:
            if (bx, by) != goal:
                cost[by, bx] = 0
        gx, gy = goal
        cost[gy, gx] = 1  # keep the goal itself reachable even if occupied

        graph = tcod.path.SimpleGraph(cost=cost, cardinal=1, diagonal=0)
        pathfinder = tcod.path.Pathfinder(graph)
        pathfinder.add_root((gy, gx))
        try:
            path = pathfinder.path_from((start[1], start[0]))
        except RuntimeError:
            # libtcod can choke on degenerate cost fields; treat as no route this tick.
            return None

        if len(path) < 2:  # only the start point => unreachable
            return None
        step_y, step_x = path[1]
        return (int(step_x), int(step_y))
