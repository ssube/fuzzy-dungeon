from dungeon.rl.env import ACTION_NAMES, N_ACTIONS, DungeonEnv, simple_arena


async def test_trust_arena_can_ignore_training_horizon_for_showcase() -> None:
    from dungeon.components import Goal
    from dungeon.evolve import goals as goal_rules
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
    assert N_ACTIONS == len(ACTION_NAMES) == 7
