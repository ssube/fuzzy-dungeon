"""Small ECS helpers shared across systems."""

from relics import Component, Entity


def replace_component(entity: Entity, component: Component) -> None:
    """Swap an entity's component of the given type for ``component``.

    Components are frozen, so "mutation" means replacing the whole instance. Build
    the new value with :func:`dataclasses.replace` and pass it here. Relics has no
    in-place mutate for frozen components, so this removes then re-adds, which also
    fires the add/remove observer hooks the websocket bridge relies on.
    """

    entity.remove_component(type(component))
    entity.add_component(component)
