"""The Phase 1 deliverable as a test: heroes improve at clearing through prose.

Seeded and run on the tiny arena so it is deterministic and fast. We assert the
late-training return beats early training — i.e. the policy actually learned to use
the prose lens to reach and clear objectives.
"""

from dungeon.rl.env import DungeonEnv, simple_arena
from dungeon.rl.reinforce import train


def test_hero_improves_through_the_prose_lens() -> None:
    env = DungeonEnv(simple_arena(), max_steps=40)
    result = train(
        env,
        dim=96,
        updates=40,
        episodes_per_update=6,
        lr=0.02,
        seed=0,
    )
    assert len(result.returns) == 40
    early = sum(result.returns[:8]) / 8
    late = sum(result.returns[-8:]) / 8
    assert late > early + 0.2, f"no improvement: {early:.3f} -> {late:.3f}"
    assert result.improved
