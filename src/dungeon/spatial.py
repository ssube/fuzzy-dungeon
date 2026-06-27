"""A maintained 2D spatial index over the dungeon's integer ``Position``.

Relics' spatial addon keeps a QuadTree current through an auto-registered observer that
fires on ``Position`` add/remove — which is exactly how our movement mutates position
(``replace_component`` = remove + add) and how the death observer drops a corpse
(``world.remove`` removes its components). So the index never goes stale, unlike the
unmaintained ``world.create_index`` (see the relics-gotchas memory).

We attach one index per arena world and stash it **on the world object** so its lifetime
matches the world's (a module-level registry would leak: the index strong-references the
world, so a weak-keyed registry could never collect it). The conveyor's kind-agnostic
"what's near me" gather goes through :func:`nearby`; kind-filtered nearest-objective queries
stay on the per-component-type index (``with_all([Monster])`` …), which the QuadTree can't
filter by.
"""

from __future__ import annotations

from relics.addons.spatial import (
    MaterializedSpatialIndex2D,
    QuadTreeBounds,
    create_spatial_index_2d,
)

from dungeon.components import Position
from relics import EntityId, World

_INDEX_ATTR = "_dungeon_position_index"


def attach_position_index(world: World, width: int, height: int) -> MaterializedSpatialIndex2D:
    """Build a maintained position QuadTree covering ``[0,width]×[0,height]`` and attach it."""

    bounds = QuadTreeBounds(width / 2.0, height / 2.0, width / 2.0 + 1.0, height / 2.0 + 1.0)
    index = create_spatial_index_2d(world, component_type=Position, bounds=bounds)
    setattr(world, _INDEX_ATTR, index)
    return index


def position_index(world: World) -> MaterializedSpatialIndex2D | None:
    """The attached position index, or ``None`` if this world has none."""
    return getattr(world, _INDEX_ATTR, None)


def nearby(world: World, observer_id: EntityId, radius: int) -> list[tuple[int, EntityId]]:
    """``(manhattan_dist, id)`` for every positioned entity within ``radius`` of the observer.

    Index-backed when a position index is attached, else a linear scan — the result *set* is
    identical. The QuadTree query is a Euclidean circle, which is a superset of the Manhattan
    ball of the same radius (Euclidean ≤ Manhattan), so we re-filter by Manhattan distance to
    reproduce the exact gather the conveyors expect.
    """

    opos = world.get_entity(observer_id).get_component(Position)
    index = position_index(world)
    if index is not None:
        candidates: list[EntityId] = list(index.query_circle_ids(opos.x, opos.y, float(radius)))
    else:
        candidates = [e.id for e in world.query().with_all([Position]).execute_entities()]

    out: list[tuple[int, EntityId]] = []
    for eid in candidates:
        if eid == observer_id:
            continue
        pos = world.get_entity(eid).get_component(Position)
        dist = abs(pos.x - opos.x) + abs(pos.y - opos.y)
        if dist <= radius:
            out.append((dist, eid))
    return out
