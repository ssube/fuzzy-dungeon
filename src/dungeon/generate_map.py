"""Procedural dungeon generator → JSON map.

Seeded rooms-and-corridors generator. The ``dungeon generate`` subcommand authors a map with
:func:`generate`, writes it, then runs it through the scripted demo. The output is human-readable
(tiles as row strings) and deterministic for a seed.
"""

import random
from typing import TypedDict

WALL = "#"
FLOOR = "."

DEFAULT_SEED = 1337
DEFAULT_WIDTH = 40
DEFAULT_HEIGHT = 24
DEFAULT_HEROES = 3
DEFAULT_MONSTERS = 5
DEFAULT_TREASURE = 2
DEFAULT_DOORS = 0
DEFAULT_DOORS_OPEN = True

Cell = tuple[int, int]
Room = tuple[int, int, int, int]  # x, y, w, h


class DoorSpawn(TypedDict):
    x: int
    y: int
    open: bool
    locked: bool


def _rooms_overlap(a: Room, b: Room, margin: int = 1) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return (
        ax - margin < bx + bw
        and ax + aw + margin > bx
        and ay - margin < by + bh
        and ay + ah + margin > by
    )


def _carve_room(tiles: list[list[str]], room: Room) -> None:
    x, y, w, h = room
    for ry in range(y, y + h):
        for rx in range(x, x + w):
            tiles[ry][rx] = FLOOR


def _carve_corridor(
    tiles: list[list[str]], a: Cell, b: Cell, rng: random.Random
) -> list[Cell]:
    (x1, y1), (x2, y2) = a, b
    path: list[Cell] = []

    def carve(x: int, y: int) -> None:
        tiles[y][x] = FLOOR
        path.append((x, y))

    # L-shaped corridor; randomize whether we go horizontal- or vertical-first.
    if rng.random() < 0.5:
        for x in range(min(x1, x2), max(x1, x2) + 1):
            carve(x, y1)
        for y in range(min(y1, y2), max(y1, y2) + 1):
            carve(x2, y)
    else:
        for y in range(min(y1, y2), max(y1, y2) + 1):
            carve(x1, y)
        for x in range(min(x1, x2), max(x1, x2) + 1):
            carve(x, y2)
    return path


def _center(room: Room) -> Cell:
    x, y, w, h = room
    return (x + w // 2, y + h // 2)


def _room_cells(room: Room) -> list[Cell]:
    x, y, w, h = room
    return [(cx, cy) for cy in range(y, y + h) for cx in range(x, x + w)]


def _contains(room: Room, cell: Cell) -> bool:
    x, y, w, h = room
    cx, cy = cell
    return x <= cx < x + w and y <= cy < y + h


def _adjacent(cell: Cell) -> list[Cell]:
    x, y = cell
    return [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)]


def _is_room_cell(rooms: list[Room], cell: Cell) -> bool:
    return any(_contains(room, cell) for room in rooms)


def _adjacent_to_room(room: Room, cell: Cell) -> bool:
    return any(_contains(room, neighbor) for neighbor in _adjacent(cell))


def _hallway_candidates(room: Room, rooms: list[Room], corridor_cells: set[Cell]) -> list[Cell]:
    return sorted(
        cell
        for cell in corridor_cells
        if not _is_room_cell(rooms, cell) and _adjacent_to_room(room, cell)
    )


def _carve_entry_hallway(
    tiles: list[list[str]], room: Room, rng: random.Random, corridor_cells: set[Cell]
) -> Cell | None:
    height = len(tiles)
    width = len(tiles[0]) if tiles else 0
    x, y, w, h = room
    candidates: list[tuple[Cell, Cell]] = []

    for cy in range(y, y + h):
        candidates.extend([((x - 1, cy), (-1, 0)), ((x + w, cy), (1, 0))])
    for cx in range(x, x + w):
        candidates.extend([((cx, y - 1), (0, -1)), ((cx, y + h), (0, 1))])

    rng.shuffle(candidates)
    for (sx, sy), (dx, dy) in candidates:
        if not (0 <= sx < width and 0 <= sy < height):
            continue
        length = rng.randint(1, 3)
        path: list[Cell] = []
        for i in range(length):
            cell = (sx + dx * i, sy + dy * i)
            cx, cy = cell
            if not (0 <= cx < width and 0 <= cy < height):
                break
            path.append(cell)
        if not path:
            continue
        for px, py in path:
            tiles[py][px] = FLOOR
            corridor_cells.add((px, py))
        return path[0]

    fallback = [(sx, sy) for (sx, sy), _ in candidates if 0 <= sx < width and 0 <= sy < height]
    if not fallback:
        return None

    cell = rng.choice(fallback)
    tiles[cell[1]][cell[0]] = FLOOR
    corridor_cells.add(cell)
    return cell


def _place_doors(
    tiles: list[list[str]],
    rooms: list[Room],
    corridor_cells: set[Cell],
    rng: random.Random,
    n_extra_doors: int,
    doors_open: bool,
) -> list[DoorSpawn]:
    """Place doors on hallway cells at room thresholds.

    The first door is the dungeon entrance connected to ``rooms[0]`` through its own short hallway
    spur. ``n_extra_doors`` excludes that guaranteed entrance door and is capped by available
    hallway cells.
    """
    if not rooms:
        return []

    used: set[Cell] = set()
    ordered: list[Cell] = []

    def add(cell: Cell | None) -> None:
        if cell is not None and cell not in used:
            used.add(cell)
            ordered.append(cell)

    main_hallway = set(corridor_cells)
    # The entrance is its own hallway spur, not one of the room-connecting corridors. The door sits
    # on the hallway cell where that spur meets the entry room; the spur may be just that one tile.
    add(_carve_entry_hallway(tiles, rooms[0], rng, corridor_cells))

    open_hallway = sorted(cell for cell in main_hallway if not _is_room_cell(rooms, cell))
    extra_count = 0
    while extra_count < max(0, n_extra_doors):
        threshold = [
            cell
            for room in rooms[1:]
            for cell in _hallway_candidates(room, rooms, main_hallway)
            if cell not in used
        ]
        interior = [cell for cell in open_hallway if cell not in used and cell not in threshold]
        candidates = threshold or interior
        if not candidates:
            break
        add(rng.choice(candidates))
        extra_count += 1

    return [{"x": x, "y": y, "open": doors_open, "locked": False} for x, y in ordered]


def generate(
    seed: int,
    width: int,
    height: int,
    *,
    n_heroes: int = DEFAULT_HEROES,
    n_monsters: int = DEFAULT_MONSTERS,
    n_treasure: int = DEFAULT_TREASURE,
    n_doors: int = DEFAULT_DOORS,
    doors_open: bool = DEFAULT_DOORS_OPEN,
) -> dict:
    rng = random.Random(seed)
    tiles = [[WALL for _ in range(width)] for _ in range(height)]

    rooms: list[Room] = []
    for _ in range(64):  # attempts; accept non-overlapping rooms until we give up
        w = rng.randint(5, 9)
        h = rng.randint(4, 7)
        x = rng.randint(1, width - w - 1)
        y = rng.randint(1, height - h - 1)
        room = (x, y, w, h)
        if any(_rooms_overlap(room, other) for other in rooms):
            continue
        rooms.append(room)
        if len(rooms) >= 8:
            break

    if not rooms:
        room = (1, 1, max(1, width - 2), max(1, height - 2))
        rooms.append(room)

    for room in rooms:
        _carve_room(tiles, room)
    corridor_cells: set[Cell] = set()
    for prev, cur in zip(rooms, rooms[1:], strict=False):
        corridor_cells.update(_carve_corridor(tiles, _center(prev), _center(cur), rng))

    spawns = _place_spawns(
        tiles,
        rooms,
        corridor_cells,
        rng,
        n_heroes,
        n_monsters,
        n_treasure,
        n_doors,
        doors_open,
    )
    return {
        "width": width,
        "height": height,
        "seed": seed,
        "tiles": ["".join(row) for row in tiles],
        "spawns": spawns,
    }


def _place_spawns(
    tiles: list[list[str]],
    rooms: list[Room],
    corridor_cells: set[Cell],
    rng: random.Random,
    n_heroes: int,
    n_monsters: int,
    n_treasure: int,
    n_doors: int,
    doors_open: bool,
) -> dict:
    """Heroes in the first room; monsters guard the rest; treasure sits deepest.

    Counts are exact (capped by the free cells available): ``n_heroes`` spawn in the entry room,
    ``n_monsters`` are distributed round-robin across the guard rooms, and ``n_treasure`` go in the
    deepest rooms.
    """

    doors = _place_doors(tiles, rooms, corridor_cells, rng, n_doors, doors_open)
    used: set[Cell] = {(int(door["x"]), int(door["y"])) for door in doors}

    def take(room: Room) -> Cell | None:
        choices = [c for c in _room_cells(room) if c not in used]
        if not choices:
            return None
        cell = rng.choice(choices)
        used.add(cell)
        return cell

    def fill(target: int, candidate_rooms: list[Room]) -> list[Cell]:
        """Take up to ``target`` free cells, cycling round-robin through the candidate rooms."""
        out: list[tuple[int, int]] = []
        if not candidate_rooms:
            return out
        i = 0
        while len(out) < target and i < target * 4:
            cell = take(candidate_rooms[i % len(candidate_rooms)])
            i += 1
            if cell is not None:
                out.append(cell)
        return out

    guard_rooms = rooms[1:] or rooms
    deep_rooms = rooms[-2:] if len(rooms) >= 2 else rooms

    heroes = [
        {"x": x, "y": y, "hp": 20, "attack": 5} for x, y in fill(n_heroes, [rooms[0]])
    ]
    monsters = [
        {"x": x, "y": y, "hp": rng.randint(8, 14), "attack": rng.randint(2, 4)}
        for x, y in fill(n_monsters, guard_rooms)
    ]
    treasure = [
        {"x": x, "y": y, "value": rng.choice([50, 100, 150])}
        for x, y in fill(n_treasure, deep_rooms)
    ]

    return {"heroes": heroes, "monsters": monsters, "treasure": treasure, "doors": doors}
