"""The conveyor population as a persistent ECS world — the canonical, snapshotted state.

Everything that is *wanted* or *trusted* is a real entity here:

- **conveyor** entities carry a :class:`ConveyorGene` (presence = "this is a conveyor");
- **goal** entities carry a :class:`Goal` condition;
- **delegate** entities are the per-cohort hero record that holds the learned graph edges:
  a :class:`Wants` edge to its goal and one :class:`Trusts(weight=w_ij)` edge per conveyor,
  plus a :class:`CohortReturn` (``R_i``).

Conveyor fitness ``F_j = Σ_i w_ij·R_i`` is then read straight off the graph (the ``Trusts``
edge weights × the delegates' returns), and a generation is just ``save_relic`` of this
world. The conveyor entities are stable across generations — only their genes mutate — so the
delegates' ``Trusts`` targets stay valid generation to generation.
"""

from __future__ import annotations

import random

from dungeon.components import CohortReturn, ConveyorGene, Goal, Hero
from dungeon.conveyor.genome import GenomeConveyor, from_gene, mutate_gene, random_gene
from dungeon.edges import Trusts, Wants
from relics import Component, Edge, EntityId, World, load_relic, save_relic

CONVEYOR_PREFAB = "conveyor"
GOAL_PREFAB = "goal"
DELEGATE_PREFAB = "delegate"

# Registries so a generation relic reloads with its custom components/edges intact — the
# conveyor genetics (and the trust/wants graph) are part of the snapshot, not in-memory only.
COMPONENT_REGISTRY: dict[str, type[Component]] = {
    c.__name__: c for c in (ConveyorGene, CohortReturn, Goal, Hero)
}
EDGE_REGISTRY: dict[str, type[Edge]] = {e.__name__: e for e in (Trusts, Wants)}


def load_generation(name: str, relics_dir: str) -> World:
    """Load a snapshotted generation back into a fresh world, genes and edges included."""
    world = World()
    load_relic(
        world,
        name,
        relics_dir,
        component_registry=COMPONENT_REGISTRY,
        edge_registry=EDGE_REGISTRY,
    )
    return world

_PLACEHOLDER_GENE = ConveyorGene(emphasis=(1.0, 1.0, 1.0), radius=8, max_entities=6)


def _register_prefabs(world: World) -> None:
    world.register_prefab(CONVEYOR_PREFAB, {ConveyorGene: _PLACEHOLDER_GENE})
    world.register_prefab(GOAL_PREFAB, {Goal: Goal(name="", kind="", target=0)})
    world.register_prefab(DELEGATE_PREFAB, {Hero: Hero()})


class Population:
    """A generation's conveyor pool, goals, and hero-delegates, all as ECS entities."""

    def __init__(
        self,
        world: World,
        conveyor_ids: list[EntityId],
        goals: list[Goal],
        goal_ids: dict[str, EntityId],
        delegate_ids: dict[str, EntityId],
        *,
        max_tokens: int = 48,
    ) -> None:
        self.world = world
        self.conveyor_ids = conveyor_ids
        self.goals = goals
        self.goal_ids = goal_ids
        self.delegate_ids = delegate_ids
        self.max_tokens = max_tokens

    # --- construction ------------------------------------------------------

    @classmethod
    def seed(
        cls, *, pop_size: int, goals: list[Goal], rng: random.Random, max_tokens: int = 48
    ) -> Population:
        world = World()
        _register_prefabs(world)
        conveyor_ids = [
            world.spawn(CONVEYOR_PREFAB, {ConveyorGene: random_gene(rng)}).id
            for _ in range(pop_size)
        ]
        goal_ids = {g.name: world.spawn(GOAL_PREFAB, {Goal: g}).id for g in goals}
        delegate_ids = {g.name: world.spawn(DELEGATE_PREFAB, {Hero: Hero()}).id for g in goals}
        return cls(world, conveyor_ids, goals, goal_ids, delegate_ids, max_tokens=max_tokens)

    # --- conveyor genes ----------------------------------------------------

    def genes(self) -> list[ConveyorGene]:
        return [self.world.get_entity(cid).get_component(ConveyorGene) for cid in self.conveyor_ids]

    def conveyors(self) -> list[GenomeConveyor]:
        return [from_gene(g, max_tokens=self.max_tokens) for g in self.genes()]

    # --- recording a trained cohort onto its delegate ----------------------

    def record_cohort(self, goal: Goal, achieved_return: float, trust: list[float]) -> None:
        """Write the cohort's learned graph: Wants→goal, Trusts(weight)→each conveyor, R_i."""

        delegate = self.world.get_entity(self.delegate_ids[goal.name])

        # Clear last generation's edges before rewriting (delegates persist across gens).
        for _, target in list(delegate.get_relationships(Wants)):
            delegate.remove_relationship(Wants, target)
        for _, target in list(delegate.get_relationships(Trusts)):
            delegate.remove_relationship(Trusts, target)

        delegate.add_relationship(Wants(), self.goal_ids[goal.name])
        for cid, weight in zip(self.conveyor_ids, trust, strict=True):
            delegate.add_relationship(Trusts(weight=weight), cid)

        ret = CohortReturn(value=achieved_return)
        if delegate.has_component(CohortReturn):
            delegate.remove_component(CohortReturn)
        delegate.add_component(ret)

    # --- fitness, read straight off the graph ------------------------------

    def fitness(self) -> list[float]:
        """``F_j = Σ_i w_ij·R_i`` from the ``Trusts`` edges and delegate returns."""

        index_of = {str(cid): j for j, cid in enumerate(self.conveyor_ids)}
        scores = [0.0] * len(self.conveyor_ids)
        for did in self.delegate_ids.values():
            delegate = self.world.get_entity(did)
            if not delegate.has_component(CohortReturn):
                continue
            r_i = delegate.get_component(CohortReturn).value
            for edge, target in delegate.get_relationships(Trusts):
                j = index_of.get(str(target))
                if j is not None:
                    scores[j] += edge.weight * r_i
        return scores

    # --- selection + mutation ---------------------------------------------

    def select_and_mutate(self, fitness: list[float], rng: random.Random) -> None:
        """Truncation selection: the bottom half's genes are replaced by mutated survivors."""

        order = sorted(range(len(self.conveyor_ids)), key=lambda j: fitness[j], reverse=True)
        cut = max(1, len(order) // 2)
        survivors, culled = order[:cut], order[cut:]
        for c in culled:
            parent = rng.choice(survivors)
            parent_entity = self.world.get_entity(self.conveyor_ids[parent])
            child = mutate_gene(parent_entity.get_component(ConveyorGene), rng)
            entity = self.world.get_entity(self.conveyor_ids[c])
            entity.remove_component(ConveyorGene)
            entity.add_component(child)

    # --- snapshot ----------------------------------------------------------

    def snapshot(self, name: str, relics_dir: str) -> None:
        save_relic(self.world, name, relics_dir, overwrite=True)
