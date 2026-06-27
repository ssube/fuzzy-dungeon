"""Async websocket server that broadcasts world state to connected viewers."""

import asyncio
import json

import websockets
from websockets.asyncio.server import Server, ServerConnection

from dungeon.bridge.schema import build_init_frame, build_state_frame
from dungeon.clock import Clock
from dungeon.outcomes import OutcomeLog
from dungeon.worldmap import DungeonMap
from relics import World


class SceneBridge:
    """Serves one ``init`` frame per client and a ``state`` frame per :meth:`broadcast`."""

    def __init__(
        self,
        dungeon: DungeonMap,
        world: World,
        outcome: OutcomeLog,
        clock: Clock,
        *,
        host: str = "localhost",
        port: int = 8765,
    ) -> None:
        self.world = world
        self.outcome = outcome
        self.clock = clock
        self.host = host
        self.port = port
        self._init_frame = build_init_frame(dungeon)
        self._clients: set[ServerConnection] = set()
        self._server: Server | None = None
        self._sent_deaths = 0
        self._first_client = asyncio.Event()
        self._sticky: list[str] = []  # frames (trust/heatmap) re-sent to every new client

    @property
    def client_count(self) -> int:
        return len(self._clients)

    async def wait_for_client(self) -> None:
        """Block until at least one viewer has connected."""
        await self._first_client.wait()

    async def start(self) -> None:
        self._server = await websockets.serve(self._handle, self.host, self.port)

    def retarget(self, world: World, outcome: OutcomeLog) -> None:
        """Point the bridge at a freshly-built arena world (used when looping episodes)."""
        self.world = world
        self.outcome = outcome
        self._sent_deaths = 0

    async def send_frame(self, frame: dict) -> None:
        """Send a one-off frame (e.g. a live heatmap update) to current clients, not stored."""
        if not self._clients:
            return
        payload = json.dumps(frame)
        await asyncio.gather(
            *(client.send(payload) for client in list(self._clients)),
            return_exceptions=True,
        )

    async def push_sticky(self, frame: dict) -> None:
        """Record a frame that should also be replayed to every new client (trust/heatmap),
        and send it to anyone already connected."""
        payload = json.dumps(frame)
        self._sticky.append(payload)
        if self._clients:
            await asyncio.gather(
                *(client.send(payload) for client in list(self._clients)),
                return_exceptions=True,
            )

    async def _handle(self, websocket: ServerConnection) -> None:
        self._clients.add(websocket)
        self._first_client.set()
        try:
            await websocket.send(json.dumps(self._init_frame))
            await websocket.send(json.dumps(build_state_frame(self.world, self.clock.tick, [])))
            for payload in self._sticky:  # replay trust/heatmap so a late viewer sees them
                await websocket.send(payload)
            async for _ in websocket:  # we don't expect inbound messages; just keep the socket open
                pass
        except websockets.ConnectionClosed:
            pass
        finally:
            self._clients.discard(websocket)

    async def broadcast(self) -> None:
        new_deaths = self.outcome.deaths[self._sent_deaths :]
        self._sent_deaths = len(self.outcome.deaths)
        if not self._clients:
            return
        frame = json.dumps(build_state_frame(self.world, self.clock.tick, new_deaths))
        await asyncio.gather(
            *(client.send(frame) for client in list(self._clients)),
            return_exceptions=True,
        )

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
