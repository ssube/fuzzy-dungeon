"""Lenses: pluggable per-channel conveyors over one shared world.

Every observation channel is produced by a lens, and every lens is a conveyor *entity* the agent
trust-weights and selection scores — none privileged. A lens is *fallible*: a genome allocation
drops detail, a vision shader blurs/masks/quantizes, a memory map decays. Three families:

- :class:`TextLens` — a :class:`ConveyorGene` slice rendered to the ``text`` (keyword), ``json``
  (raw), or ``prose`` (LLM natural language) modality. Prose is the one async/LLM path.
- :class:`VisionLens` — a :class:`LensGene` rendering the ``colormap``, ``indexed``, ``purpose``,
  or ``depth`` image, then shaded by the gene's chain where that is meaningful.
- :class:`MemoryLens` — a :class:`MemoryGene` reading the shared traversal map, degraded by it.

``produce`` returns ``str`` for text channels and a channel-last ``[H, W, C]`` array for image
channels; ``indexed`` is integer-valued while other image channels are float-valued. ``kind`` says
which, ``name`` is the channel key (also the trust/feature key).
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from dungeon.components import ConveyorGene, LensGene, MemoryGene, TraversalMap
from dungeon.conveyor.base import SYSTEM_PROMPT
from dungeon.conveyor.genome import as_json, as_text, cap_tokens, gather
from dungeon.conveyor.llm.base import LLMAdapter
from dungeon.render import depth, heatmap, layers
from dungeon.render.palette import P
from dungeon.render.shaders import chain_from_gene
from dungeon.worldmap import DungeonMap
from relics import EntityId, World


@runtime_checkable
class Lens(Protocol):
    name: str
    kind: str  # "text" | "image"
    modality: str  # text|json|prose|colormap|indexed|purpose|depth|heatmap
    out_channels: int  # image channel count (0 for text lenses)

    async def produce(
        self, world: World, dungeon: DungeonMap, hero_id: EntityId
    ) -> str | np.ndarray: ...


class TextLens:
    """A genome slice rendered to one text modality (``text`` / ``json`` / ``prose``)."""

    kind = "text"

    def __init__(
        self,
        name: str,
        gene: ConveyorGene,
        *,
        modality: str = "text",
        max_tokens: int = 48,
        adapter: LLMAdapter | None = None,
        model: str = "",
    ) -> None:
        self.name = name
        self.gene = gene
        self.modality = modality
        self.out_channels = 0  # text lens: encoded by the hashed text head, not a CV head
        self.max_tokens = max_tokens
        self.adapter = adapter
        self.model = model

    async def produce(self, world: World, dungeon: DungeonMap, hero_id: EntityId) -> str:
        self_hp, entries = gather(world, hero_id, self.gene)
        if self.modality == "json":
            return as_json(self_hp, entries)
        text = cap_tokens(as_text(self_hp, entries), self.max_tokens)
        if self.modality != "prose":
            return text
        if self.adapter is None:
            raise ValueError("prose lens needs an LLM adapter")
        return await self.adapter.complete(
            system=SYSTEM_PROMPT,
            prompt=f"World state:\n{text}",
            model=self.model,
            max_tokens=self.max_tokens,
        )


class VisionLens:
    """A rendered image channel (``colormap``/``indexed``/``purpose``/``depth``)."""

    kind = "image"

    def __init__(self, name: str, gene: LensGene) -> None:
        self.name = name
        self.gene = gene
        self.modality = gene.modality
        if gene.modality in {"depth", "indexed"}:
            self.out_channels = 1
        elif gene.modality == "purpose":
            self.out_channels = len(layers.PURPOSE_CHANNELS)
        else:
            self.out_channels = P
        self._chain = chain_from_gene(gene)

    async def produce(self, world: World, dungeon: DungeonMap, hero_id: EntityId) -> np.ndarray:
        if self.gene.modality == "depth":
            base = depth.depth_crop(world, dungeon, hero_id, self.gene.crop)
        elif self.gene.modality == "indexed":
            return layers.indexed_map(world, dungeon, hero_id, self.gene.crop)
        elif self.gene.modality == "purpose":
            return layers.purpose_map(world, dungeon, hero_id, self.gene.crop)
        else:
            base = layers.color_index_map(world, dungeon, hero_id, self.gene.crop)
        return self._chain.apply(base)


class MemoryLens:
    """The shared traversal heatmap, degraded by its :class:`MemoryGene` (the memory lens)."""

    kind = "image"

    def __init__(self, name: str, gene: MemoryGene, tmap: TraversalMap) -> None:
        self.name = name
        self.gene = gene
        self.tmap = tmap
        self.modality = "heatmap"
        self.out_channels = 1

    async def produce(self, world: World, dungeon: DungeonMap, hero_id: EntityId) -> np.ndarray:
        return heatmap.heatmap_crop(
            self.tmap, world, hero_id, self.gene.crop, blur=self.gene.blur, noise=self.gene.noise
        )
