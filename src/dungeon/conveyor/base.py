"""The conveyor interface and the prose implementation's scaffolding."""

from typing import Protocol, runtime_checkable

from dungeon.components import Health, Hero, Monster, Position, Treasure
from dungeon.conveyor.llm import LLMAdapter
from relics import EntityId, World

SYSTEM_PROMPT = (
    "You are a dungeon scout. Given a structured slice of world state, describe the "
    "agent's immediate situation concisely and factually, so it can decide what to do."
)

# An agent's observation is, in general, a *dict of named channels* — several strings
# (prose, JSON) and images (color-index map, depth, traversal heatmap, diffused render)
# the agent trust-weights independently (the spec's input-layer stack). Phase 1 uses the
# single "prose" channel; the dict form is the Phase 3 generalization. Conveyors return a
# bare ``str`` for the prose channel today; a multi-modal conveyor returns a Representation.
type Representation = dict[str, str | bytes]


@runtime_checkable
class Conveyor(Protocol):
    """Re-expresses observer-relevant world state into a modality the agent consumes.

    ``project`` returns the prose channel as a ``str`` (Phase 1, single modality). When
    the layer stack lands, a multi-modal conveyor yields a :data:`Representation` dict
    keyed by channel name; the bare string here is the ``"prose"`` entry of that dict.
    """

    async def project(self, world: World, observer_id: EntityId) -> str: ...


def _describe(world: World, entity_id: EntityId) -> str:
    entity = world.get_entity(entity_id)
    pos = entity.get_component(Position)
    if entity.has_component(Treasure):
        return f"treasure at ({pos.x},{pos.y}) worth {entity.get_component(Treasure).value}"
    if entity.has_component(Hero):
        kind = "hero"
    elif entity.has_component(Monster):
        kind = "monster"
    else:
        kind = "thing"
    if entity.has_component(Health):
        hp = entity.get_component(Health)
        return f"{kind} at ({pos.x},{pos.y}) hp {hp.current}/{hp.maximum}"
    return f"{kind} at ({pos.x},{pos.y})"


class ProseConveyor:
    """Gathers a bandwidth-capped world slice and renders it to prose via an adapter.

    This is the Phase 1 core in isolation: it is fully functional but deliberately not
    yet connected to the simulation loop, the agent's observation, or the trust/fitness
    selection. Wiring it in (and the ``n>1`` competing conveyors with learned trust) is
    the Phase 1/2 work.
    """

    def __init__(
        self,
        adapter: LLMAdapter,
        *,
        model: str,
        max_tokens: int = 192,
        radius: int = 8,
        max_entities: int = 8,
    ) -> None:
        self.adapter = adapter
        self.model = model
        self.max_tokens = max_tokens
        self.radius = radius
        self.max_entities = max_entities

    def gather_slice(self, world: World, observer_id: EntityId) -> str:
        """Build a compact key:value description of what the observer can perceive.

        Pure and LLM-free, so it is unit-testable on its own. Caps the number of nearby
        entities (a literal bandwidth constraint) by Manhattan-nearest priority.
        """

        observer = world.get_entity(observer_id)
        opos = observer.get_component(Position)
        lines = [f"self: {_describe(world, observer_id)}"]

        others: list[tuple[int, EntityId]] = []
        for entity in world.query().with_all([Position]).execute_entities():
            if entity.id == observer_id:
                continue
            pos = entity.get_component(Position)
            dist = abs(pos.x - opos.x) + abs(pos.y - opos.y)
            if dist <= self.radius:
                others.append((dist, entity.id))

        others.sort(key=lambda pair: (pair[0], str(pair[1])))
        for dist, eid in others[: self.max_entities]:
            lines.append(f"- {_describe(world, eid)} (dist {dist})")
        return "\n".join(lines)

    async def project(self, world: World, observer_id: EntityId) -> str:
        prompt = f"World state:\n{self.gather_slice(world, observer_id)}"
        return await self.adapter.complete(
            system=SYSTEM_PROMPT,
            prompt=prompt,
            model=self.model,
            max_tokens=self.max_tokens,
        )


# Observation note (spec Component #2): a prose projection must feed a text/encoder
# head; the color/depth/heatmap layers of Phase 3 feed a CV head instead.
