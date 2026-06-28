"""The conveyor population as a persistent ECS world — the canonical, snapshotted state.

Everything *wanted* or *trusted* is a real entity here, and there is **one class of conveyor**:
each is a fallible lens carrying its bandwidth/fidelity gene.

- **text conveyors** carry a :class:`ConveyorGene` (its ``modality`` = ``text``/``json``/``prose``);
- **vision conveyors** carry a :class:`LensGene` (``colormap``/``indexed``/``purpose``/``depth``);
- the **memory conveyor** carries a :class:`MemoryGene` *and* the shared :class:`TraversalMap`;
- **goal** entities carry a :class:`Goal` condition;
- **delegate** entities hold each cohort's learned graph: a :class:`Wants` edge to its goal, one
  :class:`Trusts(weight=w_ij)` edge per conveyor (over *every* lens), and a :class:`CohortReturn`.

Conveyor fitness ``F_j = Σ_i w_ij·R_i`` is read straight off the graph, and a generation is just
``save_relic`` of this world. Conveyor entities are stable across generations — only their genes
mutate — so the delegates' ``Trusts`` targets stay valid.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any

from dungeon.components import (
    CohortReturn,
    ConveyorGene,
    Goal,
    Hero,
    LensGene,
    MemoryGene,
    TraversalMap,
)
from dungeon.conveyor.genome import (
    mutate_gene,
    mutate_lens_gene,
    mutate_memory_gene,
    random_gene,
    random_lens_gene,
    random_memory_gene,
)
from dungeon.conveyor.lens import Lens, MemoryLens, TextLens, VisionLens
from dungeon.conveyor.llm.base import LLMAdapter
from dungeon.edges import Trusts, Wants
from dungeon.render import heatmap
from dungeon.util import replace_component
from relics import Component, Edge, EntityId, World, load_relic, save_relic

CONVEYOR_PREFAB = "conveyor"
VISION_PREFAB = "vision"
MEMORY_PREFAB = "memory"
GOAL_PREFAB = "goal"
DELEGATE_PREFAB = "delegate"

TEXT_MODALITIES = ("text", "json", "prose")
VISION_MODALITIES = ("colormap", "indexed", "purpose", "depth")
MEMORY_CHANNEL = "heatmap"
DEFAULT_LAYERS: tuple[str, ...] = ("text",)

# Registries so a generation relic reloads with its custom components/edges intact — the
# conveyor genetics (and the trust/wants graph + memory map) are part of the snapshot.
COMPONENT_REGISTRY: dict[str, type[Component]] = {
    c.__name__: c
    for c in (ConveyorGene, CohortReturn, Goal, Hero, LensGene, MemoryGene, TraversalMap)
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
_PLACEHOLDER_LENS = LensGene(modality="colormap", blur=0.0, mask=0.0, bit_depth=256, crop=7)
_PLACEHOLDER_MEMORY = MemoryGene(decay=0.1, blur=0.0, noise=0.0, crop=7)


def _vision_crop(modality: str, *, indexed_size: int, purpose_size: int) -> int | None:
    if modality == "indexed":
        return indexed_size
    if modality == "purpose":
        return purpose_size
    return None


def _register_prefabs(world: World) -> None:
    world.register_prefab(CONVEYOR_PREFAB, {ConveyorGene: _PLACEHOLDER_GENE})
    world.register_prefab(VISION_PREFAB, {LensGene: _PLACEHOLDER_LENS})
    world.register_prefab(
        MEMORY_PREFAB, {MemoryGene: _PLACEHOLDER_MEMORY, TraversalMap: heatmap.blank(1, 1)}
    )
    world.register_prefab(GOAL_PREFAB, {Goal: Goal(name="", kind="", target=0)})
    world.register_prefab(DELEGATE_PREFAB, {Hero: Hero()})


class Population:
    """A generation's lens pool (text/vision/memory), goals, and hero-delegates, all as entities."""

    def __init__(
        self,
        world: World,
        text_ids: list[EntityId],
        vision_ids: list[EntityId],
        memory_ids: list[EntityId],
        goals: list[Goal],
        goal_ids: dict[str, EntityId],
        delegate_ids: dict[str, EntityId],
        *,
        max_tokens: int = 48,
        model: str = "",
    ) -> None:
        self.world = world
        self.text_ids = text_ids
        self.vision_ids = vision_ids
        self.memory_ids = memory_ids
        self.goals = goals
        self.goal_ids = goal_ids
        self.delegate_ids = delegate_ids
        self.max_tokens = max_tokens
        self.model = model

    @property
    def conveyor_ids(self) -> list[EntityId]:
        """All lens entities, in canonical order (text, then vision, then memory)."""
        return [*self.text_ids, *self.vision_ids, *self.memory_ids]

    # --- construction ------------------------------------------------------

    @classmethod
    def seed(
        cls,
        *,
        pop_size: int,
        goals: list[Goal],
        rng: random.Random,
        width: int,
        height: int,
        layers: tuple[str, ...] = DEFAULT_LAYERS,
        n_vision_per_modality: int = 1,
        indexed_size: int = 7,
        purpose_size: int = 7,
        max_tokens: int = 48,
        model: str = "",
    ) -> Population:
        world = World()
        _register_prefabs(world)

        text_mods = [m for m in layers if m in TEXT_MODALITIES]
        text_ids = [
            world.spawn(
                CONVEYOR_PREFAB,
                {ConveyorGene: random_gene(rng, modality=text_mods[i % len(text_mods)])},
            ).id
            for i in range(pop_size if text_mods else 0)
        ]

        vision_ids = [
            world.spawn(
                VISION_PREFAB,
                {
                    LensGene: random_lens_gene(
                        rng,
                        modality=mod,
                        crop=_vision_crop(
                            mod, indexed_size=indexed_size, purpose_size=purpose_size
                        ),
                    )
                },
            ).id
            for mod in layers
            if mod in VISION_MODALITIES
            for _ in range(n_vision_per_modality)
        ]

        memory_ids: list[EntityId] = []
        if MEMORY_CHANNEL in layers:
            memory_ids.append(
                world.spawn(
                    MEMORY_PREFAB,
                    {
                        MemoryGene: random_memory_gene(rng),
                        TraversalMap: heatmap.blank(width, height),
                    },
                ).id
            )

        goal_ids = {g.name: world.spawn(GOAL_PREFAB, {Goal: g}).id for g in goals}
        delegate_ids = {g.name: world.spawn(DELEGATE_PREFAB, {Hero: Hero()}).id for g in goals}
        return cls(
            world,
            text_ids,
            vision_ids,
            memory_ids,
            goals,
            goal_ids,
            delegate_ids,
            max_tokens=max_tokens,
            model=model,
        )

    def text_genes(self) -> list[ConveyorGene]:
        """The text pool's genes (the prose-family allocation genomes)."""
        return [self.world.get_entity(cid).get_component(ConveyorGene) for cid in self.text_ids]

    # --- lenses (the conveyors as channel producers) -----------------------

    def lenses(self, adapter: LLMAdapter | None = None) -> list[Lens]:
        """Build the lens stack from the conveyor entities (text, then vision, then memory)."""
        out: list[Lens] = []
        for cid in self.text_ids:
            gene = self.world.get_entity(cid).get_component(ConveyorGene)
            out.append(
                TextLens(
                    str(cid),
                    gene,
                    modality=gene.modality,
                    max_tokens=self.max_tokens,
                    adapter=adapter,
                    model=self.model,
                )
            )
        for cid in self.vision_ids:
            out.append(VisionLens(str(cid), self.world.get_entity(cid).get_component(LensGene)))
        for cid in self.memory_ids:
            entity = self.world.get_entity(cid)
            out.append(
                MemoryLens(
                    str(cid), entity.get_component(MemoryGene), entity.get_component(TraversalMap)
                )
            )
        return out

    # --- the shared traversal map (stigmergy / memory) ---------------------

    def traversal(self) -> TraversalMap | None:
        if not self.memory_ids:
            return None
        return self.world.get_entity(self.memory_ids[0]).get_component(TraversalMap)

    def deposit(self, visited: set[tuple[int, int]], value: float) -> None:
        """Add return-weighted mass for a cohort's path into the shared map."""
        if not self.memory_ids:
            return
        entity = self.world.get_entity(self.memory_ids[0])
        updated = heatmap.accumulate(entity.get_component(TraversalMap), visited, value)
        replace_component(entity, updated)

    def forget(self) -> None:
        """Apply the memory lens's decay to the shared map (between generations)."""
        if not self.memory_ids:
            return
        entity = self.world.get_entity(self.memory_ids[0])
        rate = entity.get_component(MemoryGene).decay
        replace_component(entity, heatmap.decay(entity.get_component(TraversalMap), rate))

    # --- recording a trained cohort onto its delegate ----------------------

    def record_cohort(self, goal: Goal, achieved_return: float, trust: dict[str, float]) -> None:
        """Write the cohort's learned graph: Wants→goal, Trusts(weight)→each lens, R_i."""
        by_str = {str(cid): cid for cid in self.conveyor_ids}
        delegate = self.world.get_entity(self.delegate_ids[goal.name])

        for _, target in list(delegate.get_relationships(Wants)):
            delegate.remove_relationship(Wants, target)
        for _, target in list(delegate.get_relationships(Trusts)):
            delegate.remove_relationship(Trusts, target)

        delegate.add_relationship(Wants(), self.goal_ids[goal.name])
        for name, weight in trust.items():
            target = by_str.get(name)
            if target is not None:
                delegate.add_relationship(Trusts(weight=weight), target)

        if delegate.has_component(CohortReturn):
            delegate.remove_component(CohortReturn)
        delegate.add_component(CohortReturn(value=achieved_return))

    # --- fitness, read straight off the graph ------------------------------

    def fitness(self) -> list[float]:
        """``F_j = Σ_i w_ij·R_i`` over **all** lenses, from the ``Trusts`` edges and returns."""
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

    # --- selection + mutation (per gene-type pool) -------------------------

    def select_and_mutate(self, fitness: list[float], rng: random.Random) -> None:
        """Truncation within each pool; the bottom half is replaced by mutated survivors."""
        score = {str(cid): fitness[j] for j, cid in enumerate(self.conveyor_ids)}
        self._evolve_pool(self.text_ids, score, ConveyorGene, lambda g: mutate_gene(g, rng), rng)
        self._evolve_pool(
            self.vision_ids, score, LensGene, lambda g: mutate_lens_gene(g, rng), rng
        )
        self._evolve_pool(
            self.memory_ids, score, MemoryGene, lambda g: mutate_memory_gene(g, rng), rng
        )

    def _evolve_pool(
        self,
        ids: list[EntityId],
        score: dict[str, float],
        gene_type: type[Component],
        mutate: Callable[[Any], Component],
        rng: random.Random,
    ) -> None:
        if len(ids) < 2:
            return  # a lone lens has no peer to select against; it persists unchanged
        order = sorted(range(len(ids)), key=lambda j: score[str(ids[j])], reverse=True)
        cut = max(1, len(order) // 2)
        survivors, culled = order[:cut], order[cut:]
        for c in culled:
            parent = self.world.get_entity(ids[rng.choice(survivors)]).get_component(gene_type)
            entity = self.world.get_entity(ids[c])
            entity.remove_component(gene_type)
            entity.add_component(mutate(parent))

    # --- snapshot ----------------------------------------------------------

    def snapshot(self, name: str, relics_dir: str) -> None:
        save_relic(self.world, name, relics_dir, overwrite=True)
