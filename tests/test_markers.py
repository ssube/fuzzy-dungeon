"""Role markers (Hero/Monster), the Door component, and the index-backed queries.

`with_all`/`with_none` resolve to set operations over Relics' per-component-type
indexes, so a marker query is a fast, always-current index — and "living monsters" is
literally the intersection of the Monster index and the complement of the Dead index.
"""

from dungeon.bridge.schema import build_state_frame
from dungeon.components import Dead, Door, Hero, Locked, Monster
from dungeon.prefabs import DOOR_PREFAB
from relics import World
from tests.conftest import make_world, spawn_agent, spawn_treasure


def _living_monsters(world: World) -> set:
    return set(world.query().with_all([Monster]).with_none([Dead]).execute_ids())


def test_prefabs_carry_role_markers() -> None:
    world = make_world()
    hero = spawn_agent(world, "heroes", 0, 0)
    monster = spawn_agent(world, "monsters", 1, 0)
    assert hero.has_component(Hero) and not hero.has_component(Monster)
    assert monster.has_component(Monster) and not monster.has_component(Hero)


def test_marker_queries_partition_the_world() -> None:
    world = make_world()
    hero = spawn_agent(world, "heroes", 0, 0)
    monster = spawn_agent(world, "monsters", 1, 0)
    spawn_treasure(world, 2, 0)
    assert set(world.query().with_all([Hero]).execute_ids()) == {hero.id}
    assert set(world.query().with_all([Monster]).execute_ids()) == {monster.id}


def test_living_monsters_is_index_intersection() -> None:
    world = make_world()
    spawn_agent(world, "monsters", 1, 0)
    doomed = spawn_agent(world, "monsters", 2, 0)
    assert len(_living_monsters(world)) == 2
    doomed.add_component(Dead())  # the Dead component index updates immediately
    assert doomed.id not in _living_monsters(world)
    assert len(_living_monsters(world)) == 1


def test_door_is_its_own_component_not_locked() -> None:
    world = make_world()
    door = world.spawn(DOOR_PREFAB, {})
    assert door.has_component(Door) and not door.has_component(Locked)
    door.add_component(Locked())  # lock state is still orthogonal to door-ness.
    assert door.has_component(Door) and door.has_component(Locked)


def test_locked_chest_reads_as_treasure_not_door() -> None:
    # The viewer must classify a *locked chest* as treasure, never as a door.
    world = make_world()
    chest = spawn_treasure(world, 0, 0)
    chest.add_component(Locked())
    frame = build_state_frame(world, tick=0, new_deaths=[])
    kind = next(e["kind"] for e in frame["entities"] if e["id"] == str(chest.id))
    assert kind == "treasure"
