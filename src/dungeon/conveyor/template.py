"""A deterministic, LLM-free prose conveyor for the RL inner loop.

The LLM-backed :class:`~dungeon.conveyor.base.ProseConveyor` is the high-fidelity
lens, but a network round-trip per agent per tick is far too slow (and too
non-deterministic) to train RL against. This conveyor renders the same kind of
bandwidth-capped prose from ground truth with no network call, so the inner loop
runs at full speed and reproducibly. It satisfies the same :class:`Conveyor`
protocol, so the LLM lens can be swapped back in for evaluation episodes.

The prose is phrased so each entity's *kind* word sits directly beside its
*direction* words ("monster east south near"). That adjacency is what the agent's
bigram text encoder binds onto, so "which thing is which way" survives the
bag-of-tokens compression. Compass: +x = east, -x = west, +y = south, -y = north.
"""

from dungeon.components import Health, Position, Team, Treasure
from relics import EntityId, World

# The single Phase 1 goal, stated in prose for spec faithfulness (no trust, one goal).
GOAL_LINE = "goal clear the dungeon"


def _bucket_distance(dist: int) -> str:
    if dist <= 2:
        return "near"
    if dist <= 5:
        return "mid"
    return "far"


def _bucket_health(hp: Health) -> str:
    frac = hp.current / hp.maximum if hp.maximum else 0.0
    if frac > 0.6:
        return "high"
    if frac > 0.3:
        return "mid"
    return "low"


def _kind(world: World, entity_id: EntityId) -> str:
    # Kind is decided by which components the entity actually has, not its prefab label.
    entity = world.get_entity(entity_id)
    if entity.has_component(Treasure):
        return "treasure"
    if entity.has_component(Team):
        return {"heroes": "hero", "monsters": "monster"}.get(
            entity.get_component(Team).team_id, "thing"
        )
    return "thing"


def _bearing(dx: int, dy: int) -> list[str]:
    words: list[str] = []
    if dx > 0:
        words.append("east")
    elif dx < 0:
        words.append("west")
    if dy > 0:
        words.append("south")
    elif dy < 0:
        words.append("north")
    return words


class TemplateProseConveyor:
    """Render a capped, directional prose view of what an observer can perceive.

    ``radius``/``max_entities`` cap *which* world state is described (bandwidth as
    relevance); ``max_tokens`` caps the *length* of the prose (bandwidth as length).
    """

    def __init__(
        self,
        *,
        max_tokens: int = 48,
        radius: int = 8,
        max_entities: int = 6,
    ) -> None:
        self.max_tokens = max_tokens
        self.radius = radius
        self.max_entities = max_entities

    def render(self, world: World, observer_id: EntityId) -> str:
        """Build the prose synchronously (the form the RL loop consumes)."""

        observer = world.get_entity(observer_id)
        opos = observer.get_component(Position)
        lines = [GOAL_LINE]

        if observer.has_component(Health):
            lines.append(f"self health {_bucket_health(observer.get_component(Health))}")

        nearby: list[tuple[int, EntityId]] = []
        for entity in world.query().with_all([Position]).execute_entities():
            if entity.id == observer_id:
                continue
            pos = entity.get_component(Position)
            dist = abs(pos.x - opos.x) + abs(pos.y - opos.y)
            if dist <= self.radius:
                nearby.append((dist, entity.id))

        nearby.sort(key=lambda pair: (pair[0], str(pair[1])))
        for dist, eid in nearby[: self.max_entities]:
            pos = world.get_entity(eid).get_component(Position)
            parts = [_kind(world, eid)]
            if dist <= 1:
                parts.append("adjacent")
            parts.extend(_bearing(pos.x - opos.x, pos.y - opos.y))
            parts.append(_bucket_distance(dist))
            lines.append(" ".join(parts))

        return self._cap("\n".join(lines))

    def _cap(self, text: str) -> str:
        """Truncate to ``max_tokens`` whitespace tokens — the literal length cap."""
        tokens = text.split()
        if len(tokens) <= self.max_tokens:
            return text
        return " ".join(tokens[: self.max_tokens])

    async def project(self, world: World, observer_id: EntityId) -> str:
        """Async shim so this satisfies the :class:`Conveyor` protocol."""
        return self.render(world, observer_id)
