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
    """Faction the entity fights for: ``"heroes"`` or ``"monsters"``."""

    team_id: str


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
class Locked(Component):
    """Marker: this entity (e.g. a door) is locked. Its own component, not a flag."""


@dataclass(frozen=True)
class Dead(Component):
    """Marker added when an entity's health reaches zero. Triggers death handling."""


@dataclass(frozen=True)
class Intent(Component):
    """Transient per-tick action chosen by an agent's controller.

    Written by the AI system, consumed by movement/combat. ``dx``/``dy`` is the
    desired step (one of -1/0/1 each); ``attack`` requests a melee strike.
    """

    dx: int = 0
    dy: int = 0
    attack: bool = False
