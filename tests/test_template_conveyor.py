from dungeon.conveyor import Conveyor, TemplateProseConveyor
from tests.conftest import make_world, spawn_agent, spawn_treasure


def test_satisfies_conveyor_protocol() -> None:
    assert isinstance(TemplateProseConveyor(), Conveyor)


def test_directional_prose_binds_kind_to_bearing() -> None:
    world = make_world()
    hero = spawn_agent(world, "heroes", 5, 5, hp=20)
    spawn_agent(world, "monsters", 8, 5)  # 3 east
    spawn_treasure(world, 5, 1)  # 4 north
    text = TemplateProseConveyor(radius=10).render(world, hero.id)
    lines = text.splitlines()
    assert lines[0] == "goal clear the dungeon"
    assert "self health high" in text
    # Kind word leads directly into its bearing word (what the bigram encoder binds).
    assert "monster east" in text
    assert "treasure north" in text


def test_adjacent_enemy_marked_adjacent() -> None:
    world = make_world()
    hero = spawn_agent(world, "heroes", 5, 5)
    spawn_agent(world, "monsters", 6, 5)  # adjacent
    text = TemplateProseConveyor().render(world, hero.id)
    assert "monster adjacent east" in text


def test_radius_and_entity_caps_bound_bandwidth() -> None:
    world = make_world()
    hero = spawn_agent(world, "heroes", 0, 0)
    spawn_agent(world, "monsters", 1, 0)
    spawn_agent(world, "monsters", 2, 0)
    spawn_agent(world, "monsters", 30, 30)  # beyond radius
    text = TemplateProseConveyor(radius=8, max_entities=1).render(world, hero.id)
    assert text.count("monster") == 1  # entity cap
    assert "30" not in text  # radius cap drops the far one


def test_token_cap_truncates() -> None:
    world = make_world()
    hero = spawn_agent(world, "heroes", 5, 5)
    for i in range(1, 6):
        spawn_agent(world, "monsters", 5 + i, 5)
    text = TemplateProseConveyor(max_tokens=5, radius=20).render(world, hero.id)
    assert len(text.split()) == 5
