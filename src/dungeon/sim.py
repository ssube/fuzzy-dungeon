"""The async simulation loop: build the world, tick it, stream it, snapshot it.

The loop is async so the websocket bridge and tick pacing share one event loop; the
ECS ``world.tick`` itself is a synchronous CPU step called from within it.
"""

import asyncio
from pathlib import Path

from dungeon.bridge import SceneBridge
from dungeon.clock import Clock
from dungeon.components import Dead, Hero, Monster, Treasure
from dungeon.observers import make_death_observer
from dungeon.outcomes import OutcomeLog
from dungeon.systems import CombatSystem, LootSystem, MovementSystem, ScriptedAISystem
from dungeon.worldmap import build_grid, load_map_file, populate_world
from relics import World, save_relic

TICK_DELTA = 0.1


def _cleared(world: World, *, looting: bool) -> bool:
    """The run ends when a side is wiped out *or* the looters' job is done.

    Three terminal conditions, each a component-index set operation:
    - heroes wiped out (no ``Hero`` & not-``Dead``),
    - monsters wiped out (no ``Monster`` & not-``Dead``), or
    - all treasure looted — looted chests are ``world.remove``d, so "no ``Treasure``
      entities remain" is the looters' win condition. Only checked when the map
      *started* with treasure (``looting``), so a treasureless map doesn't end at tick 0.
    """
    a_hero = next(world.query().with_all([Hero]).with_none([Dead]).execute_ids(), None)
    a_monster = next(world.query().with_all([Monster]).with_none([Dead]).execute_ids(), None)
    if a_hero is None or a_monster is None:
        return True
    if looting:
        return next(world.query().with_all([Treasure]).execute_ids(), None) is None
    return False


def _print_summary(outcome: OutcomeLog, world: World, tick: int) -> None:
    outcomes = outcome.finalize(world)
    survived = sum(1 for o in outcomes if o.survived)
    kills = sum(o.kills for o in outcomes)
    treasure = sum(o.treasure for o in outcomes)
    print(
        f"\nRun complete after {tick + 1} ticks: "
        f"{survived}/{len(outcomes)} heroes survived, "
        f"{kills} monsters killed, {treasure} treasure collected, "
        f"{len(outcome.deaths)} total deaths."
    )


async def run_simulation(
    *,
    map_path: str | Path,
    max_ticks: int = 500,
    tick_hz: float = 10.0,
    viewer: bool = True,
    wait_for_client: bool = True,
    host: str = "localhost",
    port: int = 8765,
    relics_dir: str | Path = "relics",
    outcomes_path: str | Path = "outcomes.json",
) -> OutcomeLog:
    dungeon = load_map_file(map_path)
    world = World()
    populate_world(world, dungeon)
    grid = build_grid(dungeon)

    outcome = OutcomeLog()
    clock = Clock()
    world.register_system(ScriptedAISystem(grid))
    world.register_system(MovementSystem(grid))
    world.register_system(CombatSystem(outcome))
    world.register_system(LootSystem(outcome))
    world.observe(make_death_observer(outcome, clock))

    bridge: SceneBridge | None = None
    if viewer:
        bridge = SceneBridge(dungeon, world, outcome, clock, host=host, port=port)
        await bridge.start()
        print(f"Viewer bridge live at ws://{host}:{port}")
        if wait_for_client:
            print("Waiting for a viewer to connect... (open the Vite app)")
            await bridge.wait_for_client()

    looting = next(world.query().with_all([Treasure]).execute_ids(), None) is not None
    delay = 1.0 / tick_hz if tick_hz > 0 else 0.0
    tick = 0
    for tick in range(max_ticks):
        clock.tick = tick
        world.tick(TICK_DELTA)
        if bridge is not None:
            await bridge.broadcast()
        if _cleared(world, looting=looting):
            break
        if delay:
            await asyncio.sleep(delay)

    def _persist() -> None:
        Path(relics_dir).mkdir(parents=True, exist_ok=True)
        save_relic(world, "gen_0", str(relics_dir), overwrite=True)
        outcome.write_json(outcomes_path, world)

    await asyncio.to_thread(_persist)  # keep blocking file IO off the event loop
    _print_summary(outcome, world, tick)
    print(f"Saved relic 'gen_0' to {relics_dir}/ and outcomes to {outcomes_path}")

    if bridge is not None:
        print("Viewer still live — press Ctrl+C to exit.")
        try:
            await asyncio.Event().wait()
        finally:
            await bridge.stop()

    return outcome
