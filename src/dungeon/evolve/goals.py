"""Heterogeneous hero goals as concrete, query-answerable satisfaction conditions.

A goal is *not* an abstract reward knob — it is a predicate the world/outcome ledgers can be
queried against (the spec's "goal reached" term of ``R_i``). Three kinds, each checkable:

- ``kill``    — satisfied when the hero's recorded kill count ≥ ``target``.
- ``loot``    — satisfied when chests collected (initial − remaining) ≥ ``target``.
- ``survive`` — satisfied when the hero is still alive at ≥ ``target`` ticks.

These map onto the ledgers combat/movement already credit per-hero (``outcome.kills`` /
``outcome.treasure``) plus live world queries (``monster_cells`` / ``treasure_cells`` /
alive-check). Heterogeneity comes from the different conditions: a slayer seeks combat, a
survivor avoids it — pressure the shared conveyor pool has to serve at once.
"""

from collections.abc import Mapping

from dungeon.components import Goal

KILL = "kill"
LOOT = "loot"
SURVIVE = "survive"

DEFAULT_GOAL_COUNTS: dict[str, int] = {KILL: 1, LOOT: 1, SURVIVE: 1}
GOAL_BASE_NAMES: dict[str, str] = {KILL: "slayer", LOOT: "looter", SURVIVE: "survivor"}


def _goal_names(kind: str, count: int) -> list[str]:
    base = GOAL_BASE_NAMES[kind]
    if count <= 0:
        return []
    if count == 1:
        return [base]
    return [f"{base}-{i + 1}" for i in range(count)]


def default_goals(
    n_monsters: int,
    n_treasure: int,
    horizon: int,
    counts: Mapping[str, int] | None = None,
) -> list[Goal]:
    """The Phase-2 goal set, sized to a given arena so every target is reachable."""
    goal_counts = {**DEFAULT_GOAL_COUNTS, **(counts or {})}
    goals: list[Goal] = []
    for name in _goal_names(KILL, goal_counts[KILL]):
        goals.append(Goal(name=name, kind=KILL, target=max(1, n_monsters)))
    for name in _goal_names(LOOT, goal_counts[LOOT]):
        goals.append(Goal(name=name, kind=LOOT, target=max(1, n_treasure)))
    for name in _goal_names(SURVIVE, goal_counts[SURVIVE]):
        goals.append(Goal(name=name, kind=SURVIVE, target=horizon))
    return goals


def progress(goal: Goal, *, kills: int, collected: int, steps: int, alive: bool) -> int:
    """How far toward satisfaction the hero is (the count the condition compares to target)."""
    if goal.kind == KILL:
        return kills
    if goal.kind == LOOT:
        return collected
    if goal.kind == SURVIVE:
        return steps if alive else 0
    return 0


def satisfied(goal: Goal, *, kills: int, collected: int, steps: int, alive: bool) -> bool:
    """Has the goal's condition been met? (Evaluated against ledgers + alive-check.)"""
    if goal.kind == SURVIVE:
        return alive and steps >= goal.target
    return progress(goal, kills=kills, collected=collected, steps=steps, alive=alive) >= goal.target


def approaches_monsters(goal: Goal) -> bool:
    return goal.kind == KILL


def approaches_treasure(goal: Goal) -> bool:
    return goal.kind == LOOT
