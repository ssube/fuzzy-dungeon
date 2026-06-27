"""Wire format for the viewer.

Two frame kinds, both plain JSON dicts:

- ``init``: sent once per connection — the static map (tile rows).
- ``state``: sent every tick — entity snapshots plus deaths since the last frame.

The format is deliberately minimal and viewer-agnostic so both the 2D and 3D
Three.js scenes can read it directly, and so a future headless renderer can reuse it.
"""

from typing import Any

from dungeon.components import (
    Door,
    Health,
    Hero,
    Monster,
    Position,
    Shape,
    Team,
    TraversalMap,
    Treasure,
)
from dungeon.outcomes import DeathEvent
from dungeon.worldmap import DungeonMap
from relics import Entity, World


def build_init_frame(dungeon: DungeonMap) -> dict[str, Any]:
    return {
        "type": "init",
        "width": dungeon.width,
        "height": dungeon.height,
        "tiles": dungeon.tiles,
    }


def _kind(entity: Entity) -> str:
    if entity.has_component(Treasure):
        return "treasure"
    if entity.has_component(Door):
        return "door"
    if entity.has_component(Hero):
        return "hero"
    if entity.has_component(Monster):
        return "monster"
    return "other"


def _entity_frame(entity: Entity) -> dict[str, Any]:
    pos = entity.get_component(Position)
    frame: dict[str, Any] = {
        "id": str(entity.id),
        "kind": _kind(entity),
        "x": pos.x,
        "y": pos.y,
    }
    if entity.has_component(Shape):
        frame["shape"] = entity.get_component(Shape).shape
    if entity.has_component(Team):
        frame["team"] = entity.get_component(Team).team_id
    if entity.has_component(Health):
        health = entity.get_component(Health)
        frame["hp"] = health.current
        frame["hp_max"] = health.maximum
    return frame


def build_state_frame(world: World, tick: int, new_deaths: list[DeathEvent]) -> dict[str, Any]:
    entities = [_entity_frame(e) for e in world.query().with_all([Position]).execute_entities()]
    return {
        "type": "state",
        "tick": tick,
        "entities": entities,
        "deaths": [vars(d) for d in new_deaths],
    }


def build_trust_frame(goal: str, channels: list[tuple[str, float]]) -> dict[str, Any]:
    """The learned per-channel trust of the hero now playing — for the viewer HUD.

    ``channels`` is ``(label, weight)`` in canonical lens order; the weights are a softmax so
    they sum to 1. Purely informational: the viewer renders it as a labelled bar list.
    """
    return {
        "type": "trust",
        "goal": goal,
        "channels": [{"label": label, "weight": weight} for label, weight in channels],
    }


def build_evolution_frame(
    *,
    generation: int,
    generations: int,
    phase: str,
    conveyor_names: list[str],
    fitness: list[float],
    returns: dict[str, float],
    transfer: float,
) -> dict[str, Any]:
    """Generation-level evolution telemetry for the viewer HUD.

    Fitness stays in canonical conveyor order, but each row also carries its rank so the viewer can
    render both stable identity and selection pressure without reimplementing sorting policy.
    """
    order = sorted(range(len(fitness)), key=lambda j: fitness[j], reverse=True)
    ranks = {j: rank + 1 for rank, j in enumerate(order)}
    best = order[0] if order else None
    rows = [
        {
            "id": conveyor_names[j] if j < len(conveyor_names) else str(j),
            "score": score,
            "rank": ranks[j],
        }
        for j, score in enumerate(fitness)
    ]
    return {
        "type": "evolution",
        "generation": generation,
        "generations": generations,
        "phase": phase,
        "fitness": rows,
        "returns": returns,
        "best": rows[best] if best is not None else None,
        "transfer": transfer,
    }


def build_heatmap_frame(tmap: TraversalMap) -> dict[str, Any]:
    """A low-res traversal-heatmap overlay: per-cell intensity normalized to ``[0, 1]``.

    The stigmergic map can carry negative (suppressed) mass; for visualization we clamp to the
    positive band and normalize by the peak, so the viewer just renders an intensity grid. The
    payload is deliberately coarse (one value per tile) — the overlay does not need fidelity.
    """
    peak = max((c for c in tmap.cells), default=0.0)
    scale = peak if peak > 0.0 else 1.0
    cells = [max(0.0, c) / scale for c in tmap.cells]
    return {"type": "heatmap", "width": tmap.width, "height": tmap.height, "cells": cells}
