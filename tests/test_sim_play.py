"""The unified playback contract: every command streams via ``sim.play`` and persists.

These cover the shared loop and persistence directly (scripted driver, headless), plus that the
single ``dungeon`` CLI dispatches each subcommand. The learned drivers reuse the same loop, so the
scripted path exercises the persistence behavior they all share.
"""

import json
from pathlib import Path

from dungeon.cli import _parse_args
from dungeon.clock import Clock
from dungeon.generate_map import generate
from dungeon.outcomes import OutcomeLog
from dungeon.sim import ScriptedDriver, heatmap_streamer, persist_run, play
from dungeon.worldmap import load_map_file
from relics import World

from .conftest import make_world, spawn_agent


def _map_file(tmp_path: Path) -> Path:
    path = tmp_path / "map.json"
    path.write_text(json.dumps(generate(1337, 30, 18)))
    return path


async def test_scripted_play_persists_relic_and_outcomes(tmp_path: Path) -> None:
    dungeon = load_map_file(_map_file(tmp_path))
    relics, outcomes = tmp_path / "relics", tmp_path / "outcomes.json"
    await play(
        ScriptedDriver(dungeon, max_ticks=80),
        dungeon,
        relic_name="gen_0",
        relics_dir=relics,
        outcomes_path=outcomes,
        viewer=False,
        hz=0,
    )
    payload = json.loads(outcomes.read_text())
    assert set(payload) >= {"heroes", "deaths", "summary"}
    assert relics.is_dir() and any(relics.iterdir())  # gen_0 snapshot written


async def test_persist_run_skips_relic_when_name_none(tmp_path: Path) -> None:
    """The evolved demos pass relic_name=None — the genome relic is saved by training, so
    playback records only the deeds, never a relic dir."""
    outcomes, relics = tmp_path / "out.json", tmp_path / "relics"
    await persist_run(
        World(), OutcomeLog(), relic_name=None, relics_dir=relics, outcomes_path=outcomes
    )
    assert outcomes.exists()
    assert not relics.exists()


class _CaptureBridge:
    """Records the frames a driver streams, standing in for the websocket bridge."""

    def __init__(self) -> None:
        self.frames: list[dict] = []

    async def send_frame(self, frame: dict) -> None:
        self.frames.append(frame)


class _StubDriver:
    """A minimal driver — just a world and a clock — to drive the heatmap hook directly."""

    def __init__(self, world: World) -> None:
        self.world = world
        self.clock = Clock()


async def test_heatmap_streams_from_world_for_any_driver() -> None:
    """The hook reads hero positions from the live world, so it works for every mode's driver,
    not just the evolved one — this is what makes the heatmap visible in all four modes."""
    world = make_world()
    spawn_agent(world, "heroes", 2, 1)
    driver = _StubDriver(world)
    bridge = _CaptureBridge()
    on_tick = heatmap_streamer(5, 4, every=1)

    driver.clock.tick = 1
    await on_tick(driver, bridge)  # type: ignore[arg-type]

    assert bridge.frames, "no heatmap frame streamed"
    frame = bridge.frames[-1]
    assert frame["type"] == "heatmap"
    assert frame["cells"][1 * 5 + 2] > 0.0  # the hero's cell (x=2, y=1) lit up


def test_cli_has_one_entrypoint_with_every_subcommand() -> None:
    for command in ("run", "generate", "train", "evolve"):
        args = _parse_args([command])
        assert args.command == command
        assert callable(args.func)
        # Every command shares the stream + persist flags.
        assert hasattr(args, "relics_dir") and hasattr(args, "outcomes")
        assert hasattr(args, "no_viewer")
