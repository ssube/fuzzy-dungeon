"""Procedural dungeon generator → committed JSON map.

Seeded rooms-and-corridors generator. Run once per run/stage to author the fixed
map the simulation then consumes unchanged::

    uv run python -m dungeon.generate_map --seed 1337 --out maps/dungeon.json

The output is human-readable (tiles as row strings) and deterministic for a seed.
"""

import argparse
import json
import random
from pathlib import Path

WALL = "#"
FLOOR = "."

DEFAULT_SEED = 1337
DEFAULT_WIDTH = 40
DEFAULT_HEIGHT = 24
DEFAULT_HEROES = 3
DEFAULT_MONSTERS = 5
DEFAULT_TREASURE = 2

Room = tuple[int, int, int, int]  # x, y, w, h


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
    tiles: list[list[str]], a: tuple[int, int], b: tuple[int, int], rng: random.Random
) -> None:
    (x1, y1), (x2, y2) = a, b
    # L-shaped corridor; randomize whether we go horizontal- or vertical-first.
    if rng.random() < 0.5:
        for x in range(min(x1, x2), max(x1, x2) + 1):
            tiles[y1][x] = FLOOR
        for y in range(min(y1, y2), max(y1, y2) + 1):
            tiles[y][x2] = FLOOR
    else:
        for y in range(min(y1, y2), max(y1, y2) + 1):
            tiles[y][x1] = FLOOR
        for x in range(min(x1, x2), max(x1, x2) + 1):
            tiles[y2][x] = FLOOR


def _center(room: Room) -> tuple[int, int]:
    x, y, w, h = room
    return (x + w // 2, y + h // 2)


def generate(
    seed: int,
    width: int,
    height: int,
    *,
    n_heroes: int = DEFAULT_HEROES,
    n_monsters: int = DEFAULT_MONSTERS,
    n_treasure: int = DEFAULT_TREASURE,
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

    for room in rooms:
        _carve_room(tiles, room)
    for prev, cur in zip(rooms, rooms[1:], strict=False):
        _carve_corridor(tiles, _center(prev), _center(cur), rng)

    spawns = _place_spawns(rooms, rng, n_heroes, n_monsters, n_treasure)
    return {
        "width": width,
        "height": height,
        "seed": seed,
        "tiles": ["".join(row) for row in tiles],
        "spawns": spawns,
    }


def _place_spawns(
    rooms: list[Room], rng: random.Random, n_heroes: int, n_monsters: int, n_treasure: int
) -> dict:
    """Heroes in the first room; monsters guard the rest; treasure sits deepest.

    Counts are exact (capped by the free cells available): ``n_heroes`` spawn in the entry room,
    ``n_monsters`` are distributed round-robin across the guard rooms, and ``n_treasure`` go in the
    deepest rooms.
    """

    def cells(room: Room) -> list[tuple[int, int]]:
        x, y, w, h = room
        return [(cx, cy) for cy in range(y, y + h) for cx in range(x, x + w)]

    used: set[tuple[int, int]] = set()

    def take(room: Room) -> tuple[int, int] | None:
        choices = [c for c in cells(room) if c not in used]
        if not choices:
            return None
        cell = rng.choice(choices)
        used.add(cell)
        return cell

    def fill(target: int, candidate_rooms: list[Room]) -> list[tuple[int, int]]:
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

    # One locked door near the first room's exit, to exercise the Locked component.
    doors = []
    if len(rooms) > 1:
        cell = take(rooms[1])
        if cell is not None:
            doors.append({"x": cell[0], "y": cell[1], "locked": True})

    return {"heroes": heroes, "monsters": monsters, "treasure": treasure, "doors": doors}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a fixed dungeon map as JSON.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    parser.add_argument("--heroes", type=int, default=DEFAULT_HEROES)
    parser.add_argument("--monsters", type=int, default=DEFAULT_MONSTERS)
    parser.add_argument("--treasure", type=int, default=DEFAULT_TREASURE)
    parser.add_argument("--out", type=Path, default=Path("maps/dungeon.json"))
    args = parser.parse_args()

    dungeon = generate(
        args.seed,
        args.width,
        args.height,
        n_heroes=args.heroes,
        n_monsters=args.monsters,
        n_treasure=args.treasure,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dungeon, indent=2))
    n = dungeon["spawns"]
    print(
        f"Wrote {args.out} ({args.width}x{args.height}, seed {args.seed}): "
        f"{len(n['heroes'])} heroes, {len(n['monsters'])} monsters, {len(n['treasure'])} treasure"
    )


if __name__ == "__main__":
    main()
