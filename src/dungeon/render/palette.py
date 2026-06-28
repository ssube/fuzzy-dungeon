"""The shared color/index palette: entity kind + terrain → a small integer class.

One source of truth for "what color is a goblin," keyed the same way the viewer is
(``KIND_COLOR`` in ``viewer/src/scene.ts``) and resolved in the same priority order as the
bridge's ``_kind`` (``treasure > door > hero > monster > other``), plus the two terrain classes
``floor``/``wall``. The integer index is what the ``colormap`` layer one-hot encodes; the RGB is
only for optional PNG materialization.
"""

from __future__ import annotations

from dungeon.components import Door, Hero, Monster, Treasure
from relics import EntityId, World

# Fixed class order; the index is stable (persistence/replay depend on it). ``P`` is the size.
PALETTE: tuple[str, ...] = ("floor", "wall", "hero", "monster", "treasure", "door", "other")
P = len(PALETTE)
INDEX: dict[str, int] = {name: i for i, name in enumerate(PALETTE)}

# RGB per class — terrain picked to read on screen; entities mirror the viewer's KIND_COLOR.
RGB: dict[str, tuple[int, int, int]] = {
    "floor": (0x20, 0x20, 0x28),
    "wall": (0x55, 0x55, 0x60),
    "hero": (0x4F, 0x9D, 0xFF),
    "monster": (0xFF, 0x5A, 0x5A),
    "treasure": (0xFF, 0xD2, 0x4A),
    "door": (0x23, 0xD6, 0xC8),
    "other": (0x88, 0x88, 0x88),
}


def entity_kind(world: World, entity_id: EntityId) -> str:
    """Palette class for an entity, in the same priority order as ``bridge.schema._kind``."""
    entity = world.get_entity(entity_id)
    if entity.has_component(Treasure):
        return "treasure"
    if entity.has_component(Door):
        return "door"
    if entity.has_component(Hero):
        return "hero"
    if entity.has_component(Monster):
        return "monster"
    return "other"


def index_of(kind: str) -> int:
    """Palette index for a kind/terrain name (``"other"`` for anything unknown)."""
    return INDEX.get(kind, INDEX["other"])
