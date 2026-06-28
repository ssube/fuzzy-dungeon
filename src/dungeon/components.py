"""Typed component traits for the dungeon world.

Components are pure data. Following the Relics pattern they are frozen pydantic
dataclasses inheriting from ``relics.Component``; mutate them by replacing the
whole component (see :func:`dungeon.util.replace_component`).
"""

from pydantic.dataclasses import dataclass

from relics import Component


@dataclass(frozen=True)
class Position(Component):
    """Discrete tile coordinate. The dungeon is a grid; agents step cell-to-cell."""

    x: int
    y: int


@dataclass(frozen=True)
class Health(Component):
    current: int
    maximum: int


@dataclass(frozen=True)
class Team(Component):
    """Faction the entity fights for: ``"heroes"`` or ``"monsters"``.

    Faction *data* — who fights whom (combat opposition) and the label sent to the
    viewer. For deciding "is this a hero?", prefer the :class:`Hero`/:class:`Monster`
    role markers, which Relics can index for fast partition queries.
    """

    team_id: str


@dataclass(frozen=True)
class Hero(Component):
    """Marker: this entity is a hero. A role tag (not a string compared on ``Team``)
    so Relics can index ``with_all([Hero])`` — the ECS-idiomatic "all heroes" query."""


@dataclass(frozen=True)
class Monster(Component):
    """Marker: this entity is a monster — the indexable counterpart to :class:`Hero`."""


@dataclass(frozen=True)
class AgentTag(Component):
    """Marks an entity as agent-driven and names the controller policy.

    For Phase 0 the only policy is ``"scripted"``; later phases swap in RL policies.
    """

    policy_id: str


@dataclass(frozen=True)
class Attack(Component):
    """Melee damage dealt to an adjacent enemy each combat tick."""

    power: int


@dataclass(frozen=True)
class Shape(Component):
    """How the entity is drawn by the viewer: ``"cube"``, ``"tube"``, or ``"sphere"``."""

    shape: str


@dataclass(frozen=True)
class Treasure(Component):
    value: int


@dataclass(frozen=True)
class Door(Component):
    """Marker: this entity is a door. Orthogonal to :class:`Locked` — a door can be
    unlocked and a chest can be locked — so door-ness is its own component.

    Closed doors block their tile until some later system opens them.
    """

    open: bool = True


@dataclass(frozen=True)
class Locked(Component):
    """Marker: this entity is locked. Its own trait, not a door field — a treasure
    chest or a door can each independently carry it."""


@dataclass(frozen=True)
class Dead(Component):
    """Marker added when an entity's health reaches zero. Triggers death handling."""


@dataclass(frozen=True)
class Goal(Component):
    """A goal is its own entity (spec: alignment is the shape of the want-graph).

    Heroes point a :class:`dungeon.edges.Wants` edge at a shared goal entity; two heroes
    wanting the same goal are aligned because it is literally the same node. A goal carries a
    *checkable satisfaction condition*, not an abstract reward knob — ``kind`` selects the
    predicate (``"kill"`` / ``"loot"`` / ``"survive"``) and ``target`` is the threshold,
    evaluated by a query over the world/outcome ledgers (e.g. kills recorded for this hero).
    ``name`` is the human label (``"slayer"`` / ``"looter"`` / ``"survivor"``)."""

    name: str
    kind: str
    target: int


@dataclass(frozen=True)
class ConveyorGene(Component):
    """The genome of a conveyor entity — its projection/bandwidth allocation.

    Presence of this component marks an entity as a conveyor (kind-by-component). The genome
    is *what to emphasize within a fixed token cap*, not an honesty knob: ``emphasis`` is the
    per-kind priority ``(monster, treasure, hero)`` used to choose which nearby entities spend
    the budget; ``radius``/``max_entities`` are the bandwidth (relevance/count) allocation.
    A conveyor that serves heterogeneous goals well is one whose allocation is balanced.

    ``modality`` is the text lens this genome feeds (``"text"`` keyword / ``"json"`` raw /
    ``"prose"`` natural-language via LLM) — the lens *type* is structural and fixed; only the
    allocation (emphasis/bandwidth) mutates."""

    emphasis: tuple[float, float, float]
    radius: int
    max_entities: int
    modality: str = "text"


@dataclass(frozen=True)
class CohortReturn(Component):
    """The achieved return ``R_i`` of a hero-delegate cohort, parked on the delegate so the
    conveyor fitness ``F_j = Σ_i w_ij·R_i`` is fully recoverable from a generation snapshot."""

    value: float


@dataclass(frozen=True)
class LensGene(Component):
    """The genome of a *vision* conveyor — the bandwidth/fidelity of an image lens.

    Presence marks a vision conveyor (kind-by-component, like :class:`ConveyorGene` for prose).
    ``modality`` names the base render it shades (``"colormap"``, ``"indexed"``, ``"purpose"``,
    or ``"depth"``);
    the rest is the lens's fidelity knob — a deterministic post-process applied before the CV head:
    ``blur`` (gaussian sigma; 0 = sharp), ``mask`` (fraction of the frame border occluded; 0 =
    none), ``bit_depth`` (quantization levels; lower = coarser), ``crop`` (egocentric window K).
    Vision is *fallible*: a high-blur, low-bit, masked lens conveys less, so the agent must learn
    how much to trust it. The gene evolves under the same selection as the prose genome."""

    modality: str
    blur: float
    mask: float
    bit_depth: int
    crop: int


@dataclass(frozen=True)
class MemoryGene(Component):
    """The genome of the *memory* conveyor — the fidelity of the shared traversal heatmap.

    Presence marks the memory conveyor. The stigmergic :class:`TraversalMap` is written by the
    whole population's history; this gene governs how faithfully it is remembered: ``decay`` is
    the per-generation forgetting rate (0 = perfect memory, 1 = total amnesia), ``blur``/``noise``
    further degrade it, and ``crop`` is the egocentric window K. Memory is *fallible*: aggressive
    forgetting loses real structure while weak forgetting can lock in superstition/path-dependence
    — which trade-off helps is selected, not assumed."""

    decay: float
    blur: float
    noise: float
    crop: int


@dataclass(frozen=True)
class TraversalMap(Component):
    """The success-weighted traversal heatmap — a shared, coevolving map (spec's stigmergy).

    Per-cell visit mass written by past cohorts weighted by how well they did, parked on a
    singleton entity in the population world so it round-trips through ``save_relic``. ``cells`` is
    a flat row-major ``width*height`` vector (frozen, hence a tuple)."""

    width: int
    height: int
    cells: tuple[float, ...]


@dataclass(frozen=True)
class Intent(Component):
    """Transient per-tick action *chosen by an agent's controller*.

    Written by a controller (scripted AI or RL policy), consumed by the gameplay systems.
    ``dx``/``dy`` is the desired step (one of -1/0/1 each); ``attack`` requests a melee strike;
    ``loot`` requests collecting a chest; ``open`` requests opening an adjacent unlocked door.
    The agent decides — looting/opening only happens when the agent chooses that action, never on
    its behalf.
    """

    dx: int = 0
    dy: int = 0
    attack: bool = False
    loot: bool = False
    open: bool = False
