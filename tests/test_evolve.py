"""The outer loop runs end to end: it evolves a stable pool and snapshots each generation.

Bounded hard for speed (this is the slow test). It asserts the *machinery* — generations
complete, a relic lands per generation, the pool stays the right size with in-bounds genes,
and each generation produces fitness/return/trust/transfer instrumentation — not any
particular emergent outcome.
"""

import pytest

from dungeon.components import LensGene, MemoryGene, TraversalMap
from dungeon.conveyor.genome import BIT_DEPTH_CHOICES, CROP_CHOICES, DECAY_RANGE
from dungeon.evolve import goals as goal_rules
from dungeon.evolve.outer import evolve
from dungeon.evolve.population import load_generation
from relics import list_relics


def test_evolution_runs_and_snapshots_each_generation(tmp_path) -> None:
    generations, pop_size = 2, 4
    result = evolve(
        generations=generations,
        pop_size=pop_size,
        max_steps=20,
        dim=48,
        updates=3,
        episodes_per_update=2,
        seed=0,
        relics_dir=str(tmp_path),
        log=False,
    )

    # one GenerationStats and one relic per generation
    assert len(result.stats) == generations
    relic_names = {r.name for r in list_relics(str(tmp_path))}
    assert {f"gen_{g}" for g in range(generations)} <= relic_names

    # pool size stable, genes in bounds
    genes = result.population.text_genes()
    assert len(genes) == pop_size
    assert all(2 <= g.radius <= 12 and 1 <= g.max_entities <= 8 for g in genes)

    # each generation produced full instrumentation (default layers = text-only → pop_size channels)
    for stat in result.stats:
        assert len(stat.fitness) == pop_size
        assert set(stat.returns) == {"slayer", "looter", "survivor"}
        assert all(len(w) == pop_size for w in stat.channel_trust.values())
        assert isinstance(stat.transfer, float)
        assert set(stat.seeds) == {"slayer", "looter", "survivor"}


def test_evolution_can_disable_survivor_cohorts(tmp_path) -> None:
    result = evolve(
        generations=1,
        pop_size=2,
        max_steps=10,
        dim=32,
        updates=1,
        episodes_per_update=1,
        goal_counts={goal_rules.KILL: 1, goal_rules.LOOT: 1, goal_rules.SURVIVE: 0},
        seed=0,
        relics_dir=str(tmp_path),
        log=False,
    )

    stat = result.stats[-1]
    assert set(stat.returns) == {"slayer", "looter"}
    assert set(stat.channel_trust) == {"slayer", "looter"}
    assert [goal.name for goal in result.goals] == ["slayer", "looter"]


def test_evolution_requires_at_least_one_goal(tmp_path) -> None:
    with pytest.raises(ValueError, match="at least one goal"):
        evolve(
            generations=1,
            pop_size=2,
            max_steps=10,
            dim=32,
            updates=1,
            episodes_per_update=1,
            goal_counts={goal_rules.KILL: 0, goal_rules.LOOT: 0, goal_rules.SURVIVE: 0},
            seed=0,
            relics_dir=str(tmp_path),
            log=False,
        )


def test_multimodal_stack_evolves_vision_and_memory_lenses(tmp_path) -> None:
    pop_size = 2
    result = evolve(
        generations=2,
        pop_size=pop_size,
        layers=("text", "colormap", "heatmap"),
        n_vision_per_modality=2,
        llm_backend="fake",
        max_steps=15,
        dim=32,
        updates=2,
        episodes_per_update=2,
        seed=0,
        relics_dir=str(tmp_path),
        log=False,
    )

    # Channels = text pool + 2 vision (colormap) + 1 memory; every lens is trusted & scored.
    expected_channels = pop_size + 2 + 1
    assert len(result.stats[-1].fitness) == expected_channels
    assert all(len(w) == expected_channels for w in result.stats[-1].channel_trust.values())

    # The stigmergic memory map is part of the snapshot.
    world = load_generation("gen_0", str(tmp_path))
    assert len(list(world.query().with_all([TraversalMap]).execute_ids())) == 1

    # Lens genes stay within their legal ranges after mutation.
    lens_genes = [
        e.get_component(LensGene) for e in world.query().with_all([LensGene]).execute_entities()
    ]
    assert lens_genes
    assert all(g.bit_depth in BIT_DEPTH_CHOICES and g.crop in CROP_CHOICES for g in lens_genes)
    assert all(0.0 <= g.blur <= 2.0 and 0.0 <= g.mask <= 0.5 for g in lens_genes)
    mem = next(world.query().with_all([MemoryGene]).execute_entities()).get_component(MemoryGene)
    assert DECAY_RANGE[0] <= mem.decay <= DECAY_RANGE[1]

    # The ablation sweep ran (return per layer stack).
    assert result.ablation
    assert "all" in result.ablation


def test_evolution_observer_streams_each_generation(tmp_path) -> None:
    seen = []

    result = evolve(
        generations=2,
        pop_size=2,
        layers=("text", "heatmap"),
        max_steps=10,
        dim=32,
        updates=1,
        episodes_per_update=1,
        seed=2,
        relics_dir=str(tmp_path),
        log=False,
        on_generation=lambda stat, tmap: seen.append((stat.generation, stat, tmap)),
    )

    assert [generation for generation, _, _ in seen] == [0, 1]
    assert [stat for _, stat, _ in seen] == result.stats
    assert all(tmap is not None for _, _, tmap in seen)
