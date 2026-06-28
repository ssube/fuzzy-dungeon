"""The renderer's cheap ground-truth layers: palette, distance field, egocentric crop, heatmap."""

import numpy as np

from dungeon.components import Hero
from dungeon.render import depth, heatmap, layers, palette
from dungeon.worldmap import DungeonMap, populate_world
from relics import World

# A 5x5 room: solid wall border, 3x3 open interior.
ROOM = DungeonMap(
    width=5,
    height=5,
    seed=0,
    tiles=["#####", "#...#", "#...#", "#...#", "#####"],
    spawns={"heroes": [{"x": 2, "y": 2, "hp": 10}], "monsters": [{"x": 1, "y": 1, "hp": 5}]},
)


def test_palette_matches_viewer_colors() -> None:
    # Entity colors mirror the viewer's KIND_COLOR (scene.ts).
    assert palette.RGB["hero"] == (0x4F, 0x9D, 0xFF)
    assert palette.RGB["monster"] == (0xFF, 0x5A, 0x5A)
    assert palette.RGB["treasure"] == (0xFF, 0xD2, 0x4A)
    assert palette.RGB["door"] == (0x23, 0xD6, 0xC8)
    assert palette.INDEX["floor"] == 0 and palette.INDEX["wall"] == 1


def test_entity_kind_reads_markers() -> None:
    world = World()
    populate_world(world, ROOM)
    hero = next(world.query().with_all([Hero]).execute_entities())
    assert palette.entity_kind(world, hero.id) == "hero"


def test_wall_distance_field_is_correct_and_normalized() -> None:
    field = depth.wall_distance_field(ROOM)
    # The room centre is 2 cells from any wall (the peak); edges are 1 (so 0.5 normalized).
    assert field[2, 2] == 1.0
    assert field[1, 1] == 0.5
    assert field[0, 0] == 0.0  # a wall


def test_egocentric_crop_pads_at_edges() -> None:
    arr = np.arange(25, dtype=np.float32).reshape(5, 5)
    crop = layers.egocentric_crop(arr, cx=0, cy=0, k=3)  # centre = (0,0), top-left OOB
    assert crop.shape == (3, 3)
    assert crop[1, 1] == arr[0, 0]  # centre cell
    assert crop[0, 0] == 0.0 and crop[0, 1] == 0.0  # zero-padded OOB row


def test_colormap_is_one_hot_centered_on_hero() -> None:
    world = World()
    populate_world(world, ROOM)
    hero = next(world.query().with_all([Hero]).execute_entities())
    cm = layers.color_index_map(world, ROOM, hero.id, k=5)
    assert cm.shape == (5, 5, palette.P)
    # Every in-bounds cell is exactly one class; the centre is the hero.
    assert cm[2, 2].sum() == 1.0
    assert int(cm[2, 2].argmax()) == palette.INDEX["hero"]


def test_heatmap_accumulate_then_decay() -> None:
    tmap = heatmap.blank(3, 3)
    tmap = heatmap.accumulate(tmap, [(1, 1), (2, 1)], value=2.0)
    assert heatmap.field(tmap)[1, 1] == 2.0
    assert heatmap.field(tmap)[1, 2] == 2.0  # (x=2, y=1) -> [y, x]
    decayed = heatmap.decay(tmap, rate=0.25)
    assert decayed.cells[1 * 3 + 1] == 1.5
