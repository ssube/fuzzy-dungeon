"""The maintained position index backs the conveyor gather and stays current on removal."""

from dungeon.components import Monster, Position
from dungeon.rl.env import build_arena, simple_arena
from dungeon.spatial import nearby, position_index


def _manhattan_scan(world, observer_id, radius):
    opos = world.get_entity(observer_id).get_component(Position)
    out = set()
    for e in world.query().with_all([Position]).execute_entities():
        if e.id == observer_id:
            continue
        p = e.get_component(Position)
        if abs(p.x - opos.x) + abs(p.y - opos.y) <= radius:
            out.add(e.id)
    return out


def test_index_is_attached_to_the_arena_world() -> None:
    arena = build_arena(simple_arena())
    assert position_index(arena.world) is not None


def test_nearby_matches_a_linear_manhattan_scan() -> None:
    arena = build_arena(simple_arena())
    for radius in (1, 3, 8, 20):
        indexed = {eid for _, eid in nearby(arena.world, arena.hero_id, radius)}
        assert indexed == _manhattan_scan(arena.world, arena.hero_id, radius)


def test_removed_entity_drops_out_of_the_index() -> None:
    arena = build_arena(simple_arena())
    world = arena.world
    monster = next(world.query().with_all([Monster]).execute_entities())
    assert monster.id in {eid for _, eid in nearby(world, arena.hero_id, 20)}

    world.remove(monster)
    assert monster.id not in {eid for _, eid in nearby(world, arena.hero_id, 20)}
