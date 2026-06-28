import pytest

from dungeon.components import Goal
from dungeon.evolve import goals as goal_rules
from dungeon.rl.env import ACTION_NAMES, N_ACTIONS, DungeonEnv, simple_arena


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


async def test_survivor_parking_penalty_starts_after_stationary_streak() -> None:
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
        survivor_parking_penalty=0.7,
        survivor_parking_turns=3,
    )
    await arena.reset()

    rewards = []
    for _ in range(3):
        _, reward, done, _ = await arena.step(ACTION_NAMES.index("wait"))
        rewards.append(reward)
        assert not done

    assert rewards == pytest.approx([0.0, 0.0, -0.7])


async def test_survivor_parking_streak_resets_after_movement() -> None:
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
        survivor_parking_penalty=0.7,
        survivor_parking_turns=3,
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
