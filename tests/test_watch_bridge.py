"""The watch-mode bridge additions: trust frame, retargeting, and sticky replay."""

import json

import pytest

from dungeon.bridge.schema import build_trust_frame
from dungeon.bridge.server import SceneBridge
from dungeon.clock import Clock
from dungeon.outcomes import OutcomeLog
from dungeon.worldmap import DungeonMap

from .conftest import make_world, spawn_agent


def _tiny_map() -> DungeonMap:
    return DungeonMap(width=3, height=3, seed=0, tiles=["###", "#.#", "###"], spawns={})


class _FakeWS:
    """Stands in for a websocket connection: records sends, yields no inbound messages."""

    def __init__(self) -> None:
        self.sent: list[str] = []

    async def send(self, payload: str) -> None:
        self.sent.append(payload)

    def __aiter__(self):
        return self

    async def __anext__(self):
        raise StopAsyncIteration


def test_build_trust_frame_shape_and_weights():
    frame = build_trust_frame("looter", [("text", 0.6), ("depth", 0.4)])
    assert frame["type"] == "trust"
    assert frame["goal"] == "looter"
    assert [c["label"] for c in frame["channels"]] == ["text", "depth"]
    assert abs(sum(c["weight"] for c in frame["channels"]) - 1.0) < 1e-9


def test_retarget_swaps_world_and_resets_deaths():
    world_a = make_world()
    bridge = SceneBridge(_tiny_map(), world_a, OutcomeLog(), Clock())
    bridge._sent_deaths = 7  # pretend we streamed deaths from the prior episode

    world_b = make_world()
    outcome_b = OutcomeLog()
    bridge.retarget(world_b, outcome_b)

    assert bridge.world is world_b
    assert bridge.outcome is outcome_b
    assert bridge._sent_deaths == 0


async def test_sticky_frames_replayed_to_new_client():
    world = make_world()
    spawn_agent(world, "heroes", 1, 1)
    bridge = SceneBridge(_tiny_map(), world, OutcomeLog(), Clock())

    trust = build_trust_frame("slayer", [("text", 1.0)])
    await bridge.push_sticky(trust)

    ws = _FakeWS()
    await bridge._handle(ws)  # type: ignore[arg-type]

    types = [json.loads(p)["type"] for p in ws.sent]
    assert types[0] == "init"
    assert types[1] == "state"
    assert "trust" in types  # the sticky frame was replayed to the late-joining client
    assert json.loads(ws.sent[types.index("trust")])["goal"] == "slayer"


async def test_push_sticky_broadcasts_to_connected_clients():
    bridge = SceneBridge(_tiny_map(), make_world(), OutcomeLog(), Clock())
    ws = _FakeWS()
    bridge._clients.add(ws)  # type: ignore[arg-type]  # already connected before trust is known

    await bridge.push_sticky(build_trust_frame("survivor", [("text", 1.0)]))

    assert any(json.loads(p)["type"] == "trust" for p in ws.sent)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
