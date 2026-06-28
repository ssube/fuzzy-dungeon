import pytest

from dungeon.components import AgentTag, Goal, Hero, Position
from dungeon.evolve import goals as goal_rules
from dungeon.rl.env import ACTION_NAMES, N_ACTIONS, DungeonEnv, build_arena, simple_arena
from dungeon.worldmap import DungeonMap


def multi_hero_arena() -> DungeonMap:
    dungeon = simple_arena()
    spawns = {
        key: [dict(item) for item in value] for key, value in dungeon.spawns.items()
    }
    spawns["heroes"] = [
        {"x": 1, "y": 2, "hp": 20, "attack": 5},
        {"x": 1, "y": 3, "hp": 20, "attack": 5},
        {"x": 1, "y": 4, "hp": 20, "attack": 5},
    ]
    return DungeonMap(
        width=dungeon.width,
        height=dungeon.height,
        seed=dungeon.seed,
        tiles=dungeon.tiles,
        spawns=spawns,
    )


async def test_trust_arena_can_ignore_training_horizon_for_showcase() -> None:
    from dungeon.evolve.env import TrustArena

    arena = TrustArena(
        simple_arena(),
        [],
        Goal(name="survivor", kind=goal_rules.SURVIVE, target=1),
        max_steps=1,
        terminate_on_goal=False,
        terminate_on_max_steps=False,
    )
    await arena.reset()

    _, _, done, info = await arena.step(ACTION_NAMES.index("wait"))

    assert info["satisfied"]
    assert not info["game_done"]
    assert not done


async def test_survivor_gets_terminal_health_reward() -> None:
    from dungeon.evolve.env import TrustArena

    arena = TrustArena(
        simple_arena(),
        [],
        Goal(name="survivor", kind=goal_rules.SURVIVE, target=1),
        max_steps=1,
        step_penalty=0.0,
        survive_tick=0.0,
        hp_coef=0.0,
        clear_bonus=0.0,
        survivor_flee_reward=0.0,
        survivor_terminal_health_reward=3.0,
    )
    await arena.reset()

    _, reward, done, info = await arena.step(ACTION_NAMES.index("wait"))

    assert done
    assert info["satisfied"]
    assert reward == pytest.approx(3.0)


async def test_survivor_distance_shaping_penalizes_approaching_monsters() -> None:
    from dungeon.evolve.env import TrustArena

    def arena() -> TrustArena:
        return TrustArena(
            simple_arena(),
            [],
            Goal(name="survivor", kind=goal_rules.SURVIVE, target=10),
            max_steps=5,
            step_penalty=0.0,
            survive_tick=0.0,
            hp_coef=0.0,
            clear_bonus=0.0,
            survivor_flee_reward=1.0,
            survivor_terminal_health_reward=0.0,
        )

    wait_arena = arena()
    await wait_arena.reset()
    _, wait_reward, _, _ = await wait_arena.step(ACTION_NAMES.index("wait"))

    approach_arena = arena()
    await approach_arena.reset()
    _, approach_reward, _, _ = await approach_arena.step(ACTION_NAMES.index("east"))

    assert approach_reward < wait_reward


async def test_parking_penalty_starts_after_stationary_streak() -> None:
    from dungeon.evolve.env import TrustArena

    arena = TrustArena(
        simple_arena(),
        [],
        Goal(name="survivor", kind=goal_rules.SURVIVE, target=10),
        max_steps=6,
        step_penalty=0.0,
        survive_tick=0.0,
        hp_coef=0.0,
        clear_bonus=0.0,
        survivor_flee_reward=0.0,
        survivor_terminal_health_reward=0.0,
        parking_penalty=0.7,
        parking_turns=3,
    )
    await arena.reset()

    rewards = []
    for _ in range(3):
        _, reward, done, _ = await arena.step(ACTION_NAMES.index("wait"))
        rewards.append(reward)
        assert not done

    assert rewards == pytest.approx([0.0, 0.0, -0.7])


async def test_parking_penalty_applies_to_slayer_goals() -> None:
    from dungeon.evolve.env import TrustArena

    arena = TrustArena(
        simple_arena(),
        [],
        Goal(name="slayer", kind=goal_rules.KILL, target=10),
        max_steps=6,
        step_penalty=0.0,
        approach_reward=0.0,
        hp_coef=0.0,
        clear_bonus=0.0,
        parking_penalty=0.7,
        parking_turns=3,
    )
    await arena.reset()

    rewards = []
    for _ in range(3):
        _, reward, done, _ = await arena.step(ACTION_NAMES.index("wait"))
        rewards.append(reward)
        assert not done

    assert rewards == pytest.approx([0.0, 0.0, -0.7])


async def test_parking_streak_resets_after_movement() -> None:
    from dungeon.evolve.env import TrustArena

    arena = TrustArena(
        simple_arena(),
        [],
        Goal(name="survivor", kind=goal_rules.SURVIVE, target=10),
        max_steps=8,
        step_penalty=0.0,
        survive_tick=0.0,
        hp_coef=0.0,
        clear_bonus=0.0,
        survivor_flee_reward=0.0,
        survivor_terminal_health_reward=0.0,
        parking_penalty=0.7,
        parking_turns=3,
    )
    await arena.reset()

    for _ in range(2):
        _, reward, done, _ = await arena.step(ACTION_NAMES.index("wait"))
        assert reward == pytest.approx(0.0)
        assert not done

    _, move_reward, done, _ = await arena.step(ACTION_NAMES.index("east"))
    assert move_reward == pytest.approx(0.0)
    assert not done

    for _ in range(2):
        _, reward, done, _ = await arena.step(ACTION_NAMES.index("wait"))
        assert reward == pytest.approx(0.0)
        assert not done


def test_reset_returns_prose_and_places_hero() -> None:
    env = DungeonEnv(simple_arena())
    obs = env.reset()
    assert "goal clear the dungeon" in obs
    assert env._hero_alive()
    assert env._nearest_objective_dist() is not None


def test_training_env_removes_extra_hero_entities_by_default() -> None:
    env = DungeonEnv(multi_hero_arena())
    env.reset()

    assert len(list(env.world.query().with_all([Hero]).execute_entities())) == 1
    assert len(list(env.world.query().with_all([Hero, AgentTag]).execute_entities())) == 1


def test_arena_can_keep_scripted_and_rl_hero_counts() -> None:
    arena = build_arena(multi_hero_arena(), n_rl_heroes=2, n_scripted_heroes=1)

    heroes = list(arena.world.query().with_all([Hero]).execute_entities())
    assert len(heroes) == 3
    assert len(arena.rl_hero_ids) == 2
    assert len(arena.scripted_hero_ids) == 1
    assert arena.override.hero_ids == set(arena.rl_hero_ids)


def test_multi_rl_heroes_accept_independent_actions() -> None:
    env = DungeonEnv(
        multi_hero_arena(),
        n_rl_heroes=2,
        n_scripted_heroes=0,
        step_penalty=0.0,
        approach_reward=0.0,
        hp_coef=0.0,
        clear_bonus=0.0,
    )
    obs = env.reset_all()
    first, second = env.rl_hero_ids
    before = {
        hero_id: env.world.get_entity(hero_id).get_component(Position)
        for hero_id in env.rl_hero_ids
    }

    next_obs, _, _, _ = env.step_many(
        {first: ACTION_NAMES.index("east"), second: ACTION_NAMES.index("wait")}
    )

    first_pos = env.world.get_entity(first).get_component(Position)
    second_pos = env.world.get_entity(second).get_component(Position)
    assert set(obs) == {first, second}
    assert set(next_obs) == {first, second}
    assert (first_pos.x, first_pos.y) == (before[first].x + 1, before[first].y)
    assert (second_pos.x, second_pos.y) == (before[second].x, before[second].y)


def test_step_east_moves_toward_objectives() -> None:
    env = DungeonEnv(simple_arena())
    env.reset()
    before = env._nearest_objective_dist()
    east = ACTION_NAMES.index("east")
    obs, reward, done, info = env.step(east)
    after = env._nearest_objective_dist()
    assert after is not None and before is not None and after < before
    assert reward > 0  # approach shaping rewarded closing the gap
    assert not done


def test_episode_terminates_at_max_steps() -> None:
    env = DungeonEnv(simple_arena(), max_steps=3)
    env.reset()
    wait = ACTION_NAMES.index("wait")
    done = False
    steps = 0
    while not done:
        _, _, done, _ = env.step(wait)
        steps += 1
    assert steps == 3


def test_action_space_size() -> None:
    assert N_ACTIONS == len(ACTION_NAMES) == 8
    assert ACTION_NAMES[-1] == "open"
