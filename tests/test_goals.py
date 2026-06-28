"""Goals are concrete, query-answerable conditions, and they are real ECS entities."""

from dungeon.components import Goal
from dungeon.edges import Wants
from dungeon.evolve import goals as goal_rules
from dungeon.evolve.goals import default_goals


def test_default_goals_are_concrete_conditions() -> None:
    goals = default_goals(n_monsters=2, n_treasure=1, horizon=60)
    by_name = {g.name: g for g in goals}
    assert by_name["slayer"].kind == goal_rules.KILL and by_name["slayer"].target == 2
    assert by_name["looter"].kind == goal_rules.LOOT and by_name["looter"].target == 1
    assert by_name["survivor"].kind == goal_rules.SURVIVE and by_name["survivor"].target == 60


def test_goal_counts_can_disable_or_duplicate_goal_types() -> None:
    goals = default_goals(
        n_monsters=2,
        n_treasure=1,
        horizon=60,
        counts={goal_rules.KILL: 2, goal_rules.LOOT: 1, goal_rules.SURVIVE: 0},
    )

    assert [goal.name for goal in goals] == ["slayer-1", "slayer-2", "looter"]
    assert [goal.kind for goal in goals] == [goal_rules.KILL, goal_rules.KILL, goal_rules.LOOT]


def test_satisfaction_is_evaluated_against_the_ledgers() -> None:
    slayer = Goal(name="slayer", kind=goal_rules.KILL, target=2)
    assert not goal_rules.satisfied(slayer, kills=1, collected=0, steps=5, alive=True)
    assert goal_rules.satisfied(slayer, kills=2, collected=0, steps=5, alive=True)

    survivor = Goal(name="survivor", kind=goal_rules.SURVIVE, target=10)
    assert not goal_rules.satisfied(survivor, kills=0, collected=0, steps=10, alive=False)
    assert goal_rules.satisfied(survivor, kills=0, collected=0, steps=10, alive=True)


def test_approach_targets_are_goal_specific() -> None:
    looter = Goal(name="looter", kind=goal_rules.LOOT, target=1)
    assert goal_rules.approaches_treasure(looter)
    assert not goal_rules.approaches_monsters(looter)


def test_goals_are_entities_wanted_via_an_edge() -> None:
    import random

    from dungeon.evolve.population import Population

    goals = default_goals(2, 1, 30)
    pop = Population.seed(pop_size=3, goals=goals, rng=random.Random(0), width=12, height=8)
    trust = {str(cid): w for cid, w in zip(pop.conveyor_ids, [0.5, 0.3, 0.2], strict=True)}
    pop.record_cohort(goals[0], achieved_return=1.0, trust=trust)

    delegate = pop.world.get_entity(pop.delegate_ids["slayer"])
    wants = delegate.get_relationships(Wants)
    assert len(wants) == 1
    # the Wants edge points at the slayer goal *entity*
    assert wants[0][1] == pop.goal_ids["slayer"]
