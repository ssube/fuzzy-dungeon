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


def generate(seed: int, width: int, height: int) -> dict:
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

    spawns = _place_spawns(rooms, rng)
    return {
        "width": width,
        "height": height,
        "seed": seed,
        "tiles": ["".join(row) for row in tiles],
        "spawns": spawns,
    }


def _place_spawns(rooms: list[Room], rng: random.Random) -> dict:
    """Heroes in the first room; monsters guard the rest; treasure sits deepest."""

    def cells(room: Room) -> list[tuple[int, int]]:
        x, y, w, h = room
        return [(cx, cy) for cy in range(y, y + h) for cx in range(x, x + w)]

    used: set[tuple[int, int]] = set()

    def take(room: Room) -> tuple[int, int]:
        choices = [c for c in cells(room) if c not in used]
        cell = rng.choice(choices)
        used.add(cell)
        return cell

    heroes = []
    for _ in range(3):
        x, y = take(rooms[0])
        heroes.append({"x": x, "y": y, "hp": 20, "attack": 5})

    monsters = []
    for room in rooms[1:]:
        for _ in range(rng.randint(1, 2)):
            x, y = take(room)
            monsters.append({"x": x, "y": y, "hp": rng.randint(8, 14), "attack": rng.randint(2, 4)})

    treasure = []
    for room in rooms[-2:]:
        x, y = take(room)
        treasure.append({"x": x, "y": y, "value": rng.choice([50, 100, 150])})

    # One locked door near the first room's exit, to exercise the Locked component.
    doors = []
    if len(rooms) > 1:
        x, y = take(rooms[1])
        doors.append({"x": x, "y": y, "locked": True})

    return {"heroes": heroes, "monsters": monsters, "treasure": treasure, "doors": doors}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a fixed dungeon map as JSON.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    parser.add_argument("--out", type=Path, default=Path("maps/dungeon.json"))
    args = parser.parse_args()

    dungeon = generate(args.seed, args.width, args.height)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dungeon, indent=2))
    n = dungeon["spawns"]
    print(
        f"Wrote {args.out} ({args.width}x{args.height}, seed {args.seed}): "
        f"{len(n['heroes'])} heroes, {len(n['monsters'])} monsters, {len(n['treasure'])} treasure"
    )


if __name__ == "__main__":
    main()
