"""The population is the canonical ECS graph: F_j is read from it, and it survives a snapshot."""

import random

from dungeon.components import CohortReturn, ConveyorGene, LensGene
from dungeon.edges import Trusts
from dungeon.evolve.goals import default_goals
from dungeon.evolve.population import Population, load_generation


def _seeded(pop_size: int = 3) -> Population:
    goals = default_goals(2, 1, 30)
    return Population.seed(
        pop_size=pop_size, goals=goals, rng=random.Random(0), width=12, height=8
    )


def _trust(pop: Population, weights: list[float]) -> dict[str, float]:
    """Channel-keyed trust (the new record_cohort form) over the pool, in order."""
    return {str(cid): w for cid, w in zip(pop.conveyor_ids, weights, strict=True)}


def test_conveyors_goals_and_delegates_are_entities() -> None:
    pop = _seeded(pop_size=4)
    assert len(list(pop.world.query().with_all([ConveyorGene]).execute_ids())) == 4
    assert len(pop.goal_ids) == 3
    assert len(pop.delegate_ids) == 3


def test_trusts_edges_carry_the_written_weights() -> None:
    pop = _seeded(pop_size=3)
    pop.record_cohort(pop.goals[0], achieved_return=2.0, trust=_trust(pop, [0.2, 0.5, 0.3]))
    delegate = pop.world.get_entity(pop.delegate_ids[pop.goals[0].name])
    by_target = {str(t): e.weight for e, t in delegate.get_relationships(Trusts)}
    weights = [by_target[str(cid)] for cid in pop.conveyor_ids]
    assert weights == [0.2, 0.5, 0.3]


def test_fitness_from_graph_equals_direct_sum() -> None:
    pop = _seeded(pop_size=3)
    # Two cohorts with known returns + trust vectors over the same pool.
    pop.record_cohort(pop.goals[0], achieved_return=2.0, trust=_trust(pop, [0.6, 0.3, 0.1]))
    pop.record_cohort(pop.goals[1], achieved_return=1.0, trust=_trust(pop, [0.1, 0.1, 0.8]))
    # F_j = Σ_i w_ij·R_i, computed by hand:
    expected = [0.6 * 2.0 + 0.1 * 1.0, 0.3 * 2.0 + 0.1 * 1.0, 0.1 * 2.0 + 0.8 * 1.0]
    assert [round(f, 6) for f in pop.fitness()] == [round(f, 6) for f in expected]


def test_select_and_mutate_keeps_pool_size_and_genes_in_bounds() -> None:
    pop = _seeded(pop_size=4)
    fitness = [3.0, 1.0, 2.0, 0.0]  # conv0 and conv2 survive
    pop.select_and_mutate(fitness, random.Random(1))
    genes = pop.text_genes()
    assert len(genes) == 4
    assert all(2 <= g.radius <= 12 and 1 <= g.max_entities <= 8 for g in genes)


def test_snapshot_round_trips_genes_and_edges(tmp_path) -> None:
    pop = _seeded(pop_size=3)
    pop.record_cohort(pop.goals[0], achieved_return=3.14, trust=_trust(pop, [0.1, 0.6, 0.3]))
    before = pop.text_genes()
    pop.snapshot("gen_0", str(tmp_path))

    world = load_generation("gen_0", str(tmp_path))
    entities = world.query().with_all([ConveyorGene]).execute_entities()
    loaded = [e.get_component(ConveyorGene) for e in entities]
    assert {tuple(round(x, 4) for x in g.emphasis) for g in loaded} == {
        tuple(round(x, 4) for x in g.emphasis) for g in before
    }
    delegate = next(world.query().with_all([CohortReturn]).execute_entities())
    assert delegate.get_component(CohortReturn).value == 3.14
    assert len(delegate.get_relationships(Trusts)) == 3


def test_indexed_layer_uses_configured_crop_size() -> None:
    goals = default_goals(2, 1, 30)
    pop = Population.seed(
        pop_size=1,
        goals=goals,
        rng=random.Random(0),
        width=12,
        height=8,
        layers=("indexed",),
        indexed_size=11,
    )

    genes = [
        pop.world.get_entity(entity_id).get_component(LensGene)
        for entity_id in pop.vision_ids
    ]
    assert len(genes) == 1
    assert genes[0].modality == "indexed"
    assert genes[0].crop == 11


def test_purpose_layer_uses_configured_crop_size() -> None:
    goals = default_goals(2, 1, 30)
    pop = Population.seed(
        pop_size=1,
        goals=goals,
        rng=random.Random(0),
        width=12,
        height=8,
        layers=("purpose",),
        purpose_size=9,
    )

    genes = [
        pop.world.get_entity(entity_id).get_component(LensGene)
        for entity_id in pop.vision_ids
    ]
    assert len(genes) == 1
    assert genes[0].modality == "purpose"
    assert genes[0].crop == 9
