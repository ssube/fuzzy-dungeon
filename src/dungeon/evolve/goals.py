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

from dungeon.components import Goal

KILL = "kill"
LOOT = "loot"
SURVIVE = "survive"


def default_goals(n_monsters: int, n_treasure: int, horizon: int) -> list[Goal]:
    """The Phase-2 goal set, sized to a given arena so every target is reachable."""
    return [
        Goal(name="slayer", kind=KILL, target=max(1, n_monsters)),
        Goal(name="looter", kind=LOOT, target=max(1, n_treasure)),
        Goal(name="survivor", kind=SURVIVE, target=horizon),
    ]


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
