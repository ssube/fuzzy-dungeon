"""Terminal conditions for the scripted sim loop (``sim._cleared``)."""

from dungeon.components import Dead
from dungeon.sim import _cleared

from .conftest import make_world, spawn_agent, spawn_treasure


def test_runs_while_both_sides_and_treasure_remain():
    world = make_world()
    spawn_agent(world, "heroes", 1, 1)
    spawn_agent(world, "monsters", 5, 5)
    spawn_treasure(world, 3, 3)
    assert _cleared(world, looting=True) is False


def test_ends_when_all_treasure_looted():
    """Looters win once every chest is gone, even with monsters still alive."""
    world = make_world()
    spawn_agent(world, "heroes", 1, 1)
    spawn_agent(world, "monsters", 5, 5)
    chest = spawn_treasure(world, 3, 3)
    assert _cleared(world, looting=True) is False
    world.remove(chest)  # looted
    assert _cleared(world, looting=True) is True


def test_treasureless_map_does_not_end_at_tick_zero():
    """No treasure to begin with → looting disabled, run continues."""
    world = make_world()
    spawn_agent(world, "heroes", 1, 1)
    spawn_agent(world, "monsters", 5, 5)
    assert _cleared(world, looting=False) is False


def test_ends_when_a_side_is_wiped_out():
    world = make_world()
    hero = spawn_agent(world, "heroes", 1, 1)
    spawn_agent(world, "monsters", 5, 5)
    spawn_treasure(world, 3, 3)
    hero.add_component(Dead())
    assert _cleared(world, looting=True) is True
