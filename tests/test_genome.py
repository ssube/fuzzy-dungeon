"""The conveyor genome: emphasis decides what spends the budget; mutation stays in bounds."""

import random

from dungeon.components import ConveyorGene
from dungeon.conveyor.genome import (
    DECAY_RANGE,
    EMPHASIS_RANGE,
    MAX_ENTITIES_RANGE,
    RADIUS_RANGE,
    from_gene,
    mutate_gene,
    mutate_memory_gene,
    random_gene,
    random_memory_gene,
)
from tests.conftest import make_world, spawn_agent, spawn_treasure


def _gene(monster: float, treasure: float, hero: float, *, max_entities: int) -> ConveyorGene:
    return ConveyorGene(emphasis=(monster, treasure, hero), radius=8, max_entities=max_entities)


def test_emphasis_picks_which_entity_fills_a_one_slot_budget() -> None:
    # Hero with a monster and a chest equidistant: with room for only one, emphasis decides.
    world = make_world()
    hero = spawn_agent(world, "heroes", 1, 1)
    spawn_agent(world, "monsters", 3, 1)  # dist 2
    spawn_treasure(world, 1, 3)  # dist 2

    monster_lens = from_gene(_gene(4.0, 0.0, 0.0, max_entities=1))
    treasure_lens = from_gene(_gene(0.0, 4.0, 0.0, max_entities=1))

    assert "monster" in monster_lens.render(world, hero.id)
    assert "treasure" not in monster_lens.render(world, hero.id)
    assert "treasure" in treasure_lens.render(world, hero.id)
    assert "monster" not in treasure_lens.render(world, hero.id)


def test_zero_emphasis_kinds_are_omitted() -> None:
    world = make_world()
    hero = spawn_agent(world, "heroes", 1, 1)
    spawn_agent(world, "monsters", 3, 1)
    # Treasure-only emphasis with no treasure present -> nothing nearby is reported.
    lens = from_gene(_gene(0.0, 4.0, 0.0, max_entities=5))
    body = lens.render(world, hero.id)
    assert "monster" not in body


def test_random_gene_is_deterministic_per_seed() -> None:
    a = random_gene(random.Random(7))
    b = random_gene(random.Random(7))
    assert a == b


def test_mutation_stays_in_bounds() -> None:
    rng = random.Random(0)
    gene = random_gene(rng)
    for _ in range(200):
        gene = mutate_gene(gene, rng)
        assert all(EMPHASIS_RANGE[0] <= w <= EMPHASIS_RANGE[1] for w in gene.emphasis)
        assert RADIUS_RANGE[0] <= gene.radius <= RADIUS_RANGE[1]
        assert MAX_ENTITIES_RANGE[0] <= gene.max_entities <= MAX_ENTITIES_RANGE[1]


def test_memory_gene_uses_slow_decay_range() -> None:
    rng = random.Random(0)
    gene = random_memory_gene(rng)
    for _ in range(200):
        gene = mutate_memory_gene(gene, rng)
        assert DECAY_RANGE[0] <= gene.decay <= DECAY_RANGE[1] <= 0.1
