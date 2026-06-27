"""The outer loop runs end to end: it evolves a stable pool and snapshots each generation.

Bounded hard for speed (this is the slow test). It asserts the *machinery* — generations
complete, a relic lands per generation, the pool stays the right size with in-bounds genes,
and each generation produces fitness/return/trust/transfer instrumentation — not any
particular emergent outcome.
"""

from dungeon.evolve.outer import evolve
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
    genes = result.population.genes()
    assert len(genes) == pop_size
    assert all(2 <= g.radius <= 12 and 1 <= g.max_entities <= 8 for g in genes)

    # each generation produced full instrumentation
    for stat in result.stats:
        assert len(stat.fitness) == pop_size
        assert set(stat.returns) == {"slayer", "looter", "survivor"}
        assert all(len(w) == pop_size for w in stat.trust.values())
        assert isinstance(stat.transfer, float)
