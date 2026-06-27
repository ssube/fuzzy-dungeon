"""First-class relationships (edges) that carry data.

Defined now for forward-compatibility with later phases. ``Wants`` models goal
alignment (the shape of the want-graph); ``Trusts`` carries the learned preference
weight an agent places on a conveyor — aggregated into conveyor fitness in Phase 2.
Neither is exercised by the Phase 0 scripted world yet.
"""

from pydantic.dataclasses import dataclass

from relics import Edge


@dataclass(frozen=True)
class Wants(Edge):
    """Character -Wants-> Goal. Shared goal entities make alignment explicit."""

    intensity: float = 1.0


@dataclass(frozen=True)
class Trusts(Edge):
    """Agent -Trusts-> Conveyor. ``weight`` is the learned, aggregated preference."""

    weight: float = 0.0
