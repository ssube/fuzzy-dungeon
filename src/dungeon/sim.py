"""The one playback contract every command shares: stream each tick, then persist.

The commands differ only in how the world is *driven* one tick at a time — scripted ECS
systems, a trained Phase-1 policy, or an evolved Phase-3 trust policy. That difference is a
:class:`Driver`; everything downstream (the websocket broadcast, the relic snapshot, the outcome
log, holding the viewer open) is identical and lives here in :func:`play`. There is exactly one
playback loop in the project, and this is it.

This module is deliberately torch-free so the scripted demo and the map generator import it
without the RL extra; the learned-policy drivers live next to their models and are passed in.
"""

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Protocol

from dungeon.bridge import SceneBridge
from dungeon.bridge.schema import build_heatmap_frame
from dungeon.clock import Clock
from dungeon.components import Dead, Health, Hero, Monster, Position, Treasure
from dungeon.observers import make_death_observer
from dungeon.outcomes import OutcomeLog
from dungeon.render import heatmap as hm
from dungeon.systems import (
    CombatSystem,
    DoorOpenSystem,
    LootSystem,
    MovementSystem,
    ScriptedAISystem,
)
from dungeon.worldmap import DungeonMap, build_grid, populate_world
from relics import World, save_relic

TICK_DELTA = 0.1
DEFAULT_STALEMATE_TICKS = 120


class Driver(Protocol):
    """Advances one world one tick at a time, exposing it for streaming and persistence.

    ``begin_episode`` (re)builds the world for a fresh episode; ``step`` advances it one tick and
    returns ``True`` when the episode is over. ``world``/``outcome`` always point at the current
    episode; ``clock`` is shared with the bridge so death timestamps line up.
    """

    clock: Clock
    world: World
    outcome: OutcomeLog

    async def begin_episode(self) -> None: ...
    async def step(self) -> bool: ...


def _cleared(world: World, *, looting: bool) -> bool:
    """The scripted run ends when a side is wiped out *or* the looters' job is done.

    Three terminal conditions, each a component-index set operation: heroes wiped out, monsters
    wiped out, or — when the map *started* with treasure — every chest looted (looted chests are
    removed, so "no ``Treasure`` remains" is the looters' win).
    """
    a_hero = next(world.query().with_all([Hero]).with_none([Dead]).execute_ids(), None)
    a_monster = next(world.query().with_all([Monster]).with_none([Dead]).execute_ids(), None)
    if a_hero is None or a_monster is None:
        return True
    if looting:
        return next(world.query().with_all([Treasure]).execute_ids(), None) is None
    return False


class ScriptedDriver:
    """Drives the scripted Phase-0 world: the four ECS systems tick until a side/treasure clears.

    This is the non-RL demo — its relic is just a world snapshot, with no gene components.
    """

    def __init__(self, dungeon: DungeonMap, *, max_ticks: int = 500) -> None:
        self.dungeon = dungeon
        self.grid = build_grid(dungeon)
        self.max_ticks = max_ticks
        self.clock = Clock()
        self.world: World
        self.outcome: OutcomeLog

    async def begin_episode(self) -> None:
        world = World()
        populate_world(world, self.dungeon)
        outcome = OutcomeLog()
        world.register_system(ScriptedAISystem(self.grid))
        world.register_system(DoorOpenSystem())
        world.register_system(MovementSystem(self.grid))
        world.register_system(CombatSystem(outcome))
        world.register_system(LootSystem(outcome))
        world.observe(make_death_observer(outcome, self.clock))
        self.world, self.outcome = world, outcome
        self._looting = next(world.query().with_all([Treasure]).execute_ids(), None) is not None
        self._ticks = 0

    async def step(self) -> bool:
        self.world.tick(TICK_DELTA)
        self._ticks += 1
        return self._ticks >= self.max_ticks or _cleared(self.world, looting=self._looting)


async def persist_run(
    world: World,
    outcome: OutcomeLog,
    *,
    relic_name: str | None,
    relics_dir: str | Path,
    outcomes_path: str | Path,
) -> None:
    """Write the outcome log and (when ``relic_name`` is set) snapshot the world, off the loop.

    ``relic_name=None`` skips the relic — used by the evolved demos, whose gene-bearing genome is
    already snapshotted by the training phase, so playback only needs to record the deeds.
    """

    def _persist() -> None:
        Path(outcomes_path).parent.mkdir(parents=True, exist_ok=True)
        outcome.write_json(outcomes_path, world)
        if relic_name is not None:
            Path(relics_dir).mkdir(parents=True, exist_ok=True)
            save_relic(world, relic_name, str(relics_dir), overwrite=True)

    await asyncio.to_thread(_persist)  # keep blocking file IO off the event loop


def heatmap_streamer(width: int, height: int, *, every: int = 3):
    """A per-tick hook that streams a growing traversal heatmap of where the heroes walk.

    Driver-agnostic — it reads hero positions straight from the live world (which every driver
    exposes), so the overlay is visible in *all* modes, not just the evolved one. State (the
    accumulating map) is closed over, so each playback gets its own fresh overlay.
    """
    tmap = hm.blank(width, height)

    async def on_tick(driver: Driver, bridge: SceneBridge | None) -> None:
        nonlocal tmap
        heroes = (
            driver.world.query().with_all([Hero, Position]).with_none([Dead]).execute_entities()
        )
        cells = [(e.get_component(Position).x, e.get_component(Position).y) for e in heroes]
        if cells:
            tmap = hm.accumulate(tmap, cells, 1.0)
        if bridge is not None and driver.clock.tick % every == 0:
            await bridge.send_frame(build_heatmap_frame(tmap))

    return on_tick


async def hold_viewer(bridge: SceneBridge | None) -> None:
    """Keep the viewer connection open after a run until the user interrupts."""
    if bridge is None:
        return
    print("Viewer still live — press Ctrl+C to exit.")
    try:
        await asyncio.Event().wait()
    finally:
        await bridge.stop()


def _summarize(outcome: OutcomeLog, world: World, episode: int, tick: int) -> None:
    rows = outcome.finalize(world)
    survived = sum(1 for o in rows if o.survived)
    kills = sum(o.kills for o in rows)
    treasure = sum(o.treasure for o in rows)
    print(
        f"episode {episode}: {tick} ticks, {survived}/{len(rows)} heroes survived, "
        f"{kills} killed, {treasure} treasure, {len(outcome.deaths)} deaths."
    )


def _progress_signature(world: World, outcome: OutcomeLog) -> tuple:
    """World/outcome facts that should change when an episode is still making progress."""
    entities = []
    for entity in world.query().with_all([Position]).with_none([Dead]).execute_entities():
        pos = entity.get_component(Position)
        hp = entity.get_component(Health).current if entity.has_component(Health) else None
        entities.append((str(entity.id), pos.x, pos.y, hp))
    return (
        tuple(sorted(entities)),
        len(list(world.query().with_all([Treasure]).execute_ids())),
        tuple(sorted(outcome.kills.items())),
        tuple(sorted(outcome.treasure.items())),
        len(outcome.deaths),
    )


async def play[DriverT: Driver](
    driver: DriverT,
    dungeon: DungeonMap,
    *,
    relic_name: str | None,
    relics_dir: str | Path = "relics",
    outcomes_path: str | Path = "outcomes.json",
    viewer: bool = True,
    wait_for_client: bool = True,
    host: str = "localhost",
    port: int = 8765,
    hz: float = 10.0,
    episodes: int = 1,
    loop: bool = False,
    sticky: dict | None = None,
    bridge: SceneBridge | None = None,
    stalemate_ticks: int = DEFAULT_STALEMATE_TICKS,
    on_tick: Callable[[DriverT, "SceneBridge | None"], Awaitable[None]] | None = None,
) -> None:
    """Stream ``driver``'s episodes to the viewer, snapshotting a relic + outcomes after each.

    ``loop=True`` plays forever (the continuous watch demo); otherwise it plays ``episodes`` and
    holds the viewer open. ``sticky`` is a frame replayed to every client (the trust HUD);
    ``on_tick(driver, bridge)`` is an optional per-tick hook (the live heatmap overlay).
    """
    await driver.begin_episode()

    if viewer:
        if bridge is None:
            bridge = SceneBridge(
                dungeon, driver.world, driver.outcome, driver.clock, host=host, port=port
            )
            await bridge.start()
            print(f"Viewer bridge live at ws://{host}:{port}")
            if wait_for_client:
                print("Waiting for a viewer to connect... (open the Vite app)")
                await bridge.wait_for_client()
        else:
            bridge.retarget(driver.world, driver.outcome)
        if sticky is not None:
            await bridge.push_sticky(sticky)

    delay = 1.0 / hz if hz > 0 else 0.0
    episode = 0
    while True:
        episode += 1
        if episode > 1:
            await driver.begin_episode()
        if bridge is not None:
            bridge.retarget(driver.world, driver.outcome)
        driver.clock.tick = 0
        if bridge is not None:
            await bridge.broadcast()

        done = False
        stagnant_ticks = 0
        last_signature = _progress_signature(driver.world, driver.outcome)
        while not done:
            done = await driver.step()
            driver.clock.tick += 1
            signature = _progress_signature(driver.world, driver.outcome)
            if signature == last_signature:
                stagnant_ticks += 1
            else:
                stagnant_ticks = 0
                last_signature = signature
            if not done and stalemate_ticks > 0 and stagnant_ticks >= stalemate_ticks:
                print(f"episode {episode}: stalemate after {stagnant_ticks} unchanged ticks.")
                done = True
            if bridge is not None:
                await bridge.broadcast()
            if on_tick is not None:
                await on_tick(driver, bridge)
            if delay:
                await asyncio.sleep(delay)

        await persist_run(
            driver.world,
            driver.outcome,
            relic_name=relic_name,
            relics_dir=relics_dir,
            outcomes_path=outcomes_path,
        )
        _summarize(driver.outcome, driver.world, episode, driver.clock.tick)

        if not loop and episode >= episodes:
            break
        await asyncio.sleep(0.6)  # hold the final frame before the next episode

    await hold_viewer(bridge)
