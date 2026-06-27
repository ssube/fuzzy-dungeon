from dungeon.grid import Grid


def make_grid() -> Grid:
    # 5x3 room with a wall pillar at (2,1):
    #   . . . . .
    #   . . # . .
    #   . . . . .
    walls = {(2, 1)}
    return Grid(5, 3, walls)


def test_walkable_and_bounds() -> None:
    g = make_grid()
    assert g.walkable(0, 0)
    assert not g.walkable(2, 1)  # wall
    assert not g.walkable(-1, 0)  # out of bounds
    assert not g.walkable(5, 0)  # out of bounds


def test_next_step_routes_around_wall() -> None:
    g = make_grid()
    step = g.next_step((1, 1), (3, 1), blocked=set())
    # Direct path is blocked by the pillar at (2,1); must detour vertically.
    assert step in {(1, 0), (1, 2)}


def test_next_step_none_when_at_goal() -> None:
    g = make_grid()
    assert g.next_step((0, 0), (0, 0), blocked=set()) is None


def test_goal_cell_reachable_even_if_blocked() -> None:
    g = make_grid()
    # An enemy stands on the goal; we should still path up to it.
    step = g.next_step((0, 0), (4, 0), blocked={(4, 0)})
    assert step == (1, 0)


def test_no_path_returns_none() -> None:
    # Fully wall off the goal's only neighbors.
    g = Grid(3, 1, walls=set())
    assert g.next_step((0, 0), (2, 0), blocked={(1, 0)}) is None
