from dungeon.components import Dead, Door, Health, Intent, Locked, Position, Treasure
from dungeon.grid import Grid
from dungeon.outcomes import OutcomeLog
from dungeon.prefabs import DOOR_PREFAB
from dungeon.systems import (
    CombatSystem,
    DoorOpenSystem,
    LootSystem,
    MovementSystem,
    ScriptedAISystem,
)
from tests.conftest import make_world, run_system, spawn_agent, spawn_treasure


def open_grid(w: int = 5, h: int = 3, walls: set[tuple[int, int]] | None = None) -> Grid:
    return Grid(w, h, walls or set())


# --- movement ---------------------------------------------------------------


def test_move_into_open_floor() -> None:
    world = make_world()
    hero = spawn_agent(world, "heroes", 0, 0, intent=Intent(dx=1, dy=0))
    run_system(MovementSystem(open_grid()), world)
    assert (hero.get_component(Position).x, hero.get_component(Position).y) == (1, 0)


def test_wall_blocks_move() -> None:
    world = make_world()
    hero = spawn_agent(world, "heroes", 0, 0, intent=Intent(dx=1, dy=0))
    run_system(MovementSystem(open_grid(walls={(1, 0)})), world)
    assert (hero.get_component(Position).x, hero.get_component(Position).y) == (0, 0)


def test_occupied_cell_blocks_move() -> None:
    world = make_world()
    mover = spawn_agent(world, "heroes", 0, 0, intent=Intent(dx=1, dy=0))
    spawn_agent(world, "heroes", 1, 0, intent=Intent())  # parked on the target cell
    run_system(MovementSystem(open_grid()), world)
    assert (mover.get_component(Position).x, mover.get_component(Position).y) == (0, 0)


def test_closed_door_blocks_move() -> None:
    world = make_world()
    hero = spawn_agent(world, "heroes", 0, 0, intent=Intent(dx=1, dy=0))
    world.spawn(DOOR_PREFAB, {Position: Position(1, 0), Door: Door(open=False)})
    run_system(MovementSystem(open_grid()), world)
    assert (hero.get_component(Position).x, hero.get_component(Position).y) == (0, 0)


def test_attack_intent_does_not_move() -> None:
    world = make_world()
    hero = spawn_agent(world, "heroes", 0, 0, intent=Intent(attack=True))
    run_system(MovementSystem(open_grid()), world)
    assert (hero.get_component(Position).x, hero.get_component(Position).y) == (0, 0)


def test_loot_intent_does_not_move() -> None:
    world = make_world()
    hero = spawn_agent(world, "heroes", 0, 0, intent=Intent(loot=True))
    run_system(MovementSystem(open_grid()), world)
    assert (hero.get_component(Position).x, hero.get_component(Position).y) == (0, 0)


def test_open_intent_does_not_move() -> None:
    world = make_world()
    hero = spawn_agent(world, "heroes", 0, 0, intent=Intent(open=True))
    run_system(MovementSystem(open_grid()), world)
    assert (hero.get_component(Position).x, hero.get_component(Position).y) == (0, 0)


# --- doors ------------------------------------------------------------------


def test_open_intent_opens_adjacent_closed_door() -> None:
    world = make_world()
    spawn_agent(world, "heroes", 0, 0, intent=Intent(open=True))
    door = world.spawn(DOOR_PREFAB, {Position: Position(1, 0), Door: Door(open=False)})
    run_system(DoorOpenSystem(), world)
    assert door.get_component(Door).open


def test_open_intent_skips_locked_door() -> None:
    world = make_world()
    spawn_agent(world, "heroes", 0, 0, intent=Intent(open=True))
    door = world.spawn(DOOR_PREFAB, {Position: Position(1, 0), Door: Door(open=False)})
    door.add_component(Locked())
    run_system(DoorOpenSystem(), world)
    assert not door.get_component(Door).open


# --- looting ----------------------------------------------------------------


def test_hero_loots_adjacent_chest_when_chosen() -> None:
    world = make_world()
    hero = spawn_agent(world, "heroes", 0, 0, intent=Intent(loot=True))
    spawn_treasure(world, 1, 0, value=75)  # one cell away
    outcome = OutcomeLog()
    run_system(LootSystem(outcome), world)
    assert outcome.treasure[str(hero.id)] == 75
    assert not list(world.query().with_all([Treasure]).execute_entities())


def test_no_loot_without_intent() -> None:
    """Adjacency is not enough — the agent must choose to loot (its autonomy)."""
    world = make_world()
    spawn_agent(world, "heroes", 0, 0, intent=Intent())  # adjacent but did not choose loot
    spawn_treasure(world, 1, 0, value=75)
    outcome = OutcomeLog()
    run_system(LootSystem(outcome), world)
    assert not outcome.treasure
    assert list(world.query().with_all([Treasure]).execute_entities())


def test_loot_skips_locked_chest() -> None:
    world = make_world()
    spawn_agent(world, "heroes", 0, 0, intent=Intent(loot=True))
    chest = spawn_treasure(world, 1, 0, value=75)
    chest.add_component(Locked())
    outcome = OutcomeLog()
    run_system(LootSystem(outcome), world)
    assert not outcome.treasure
    assert list(world.query().with_all([Treasure]).execute_entities())  # still there, locked


def test_loot_out_of_range_is_ignored() -> None:
    world = make_world()
    spawn_agent(world, "heroes", 0, 0, intent=Intent(loot=True))
    spawn_treasure(world, 3, 0, value=75)  # beyond LOOT_RANGE
    outcome = OutcomeLog()
    run_system(LootSystem(outcome), world)
    assert not outcome.treasure


# --- combat -----------------------------------------------------------------


def test_adjacent_enemy_takes_damage() -> None:
    world = make_world()
    spawn_agent(world, "heroes", 0, 0, attack=5, intent=Intent(attack=True))
    monster = spawn_agent(world, "monsters", 1, 0, hp=10)
    run_system(CombatSystem(OutcomeLog()), world)
    assert monster.get_component(Health).current == 5
    assert not monster.has_component(Dead)


def test_no_attack_without_intent() -> None:
    """Adjacency is not enough — the attacker must choose to strike (its autonomy)."""
    world = make_world()
    spawn_agent(world, "heroes", 0, 0, attack=5, intent=Intent())  # adjacent, did not choose attack
    monster = spawn_agent(world, "monsters", 1, 0, hp=10)
    run_system(CombatSystem(OutcomeLog()), world)
    assert monster.get_component(Health).current == 10


def test_lethal_blow_marks_dead_and_credits_kill() -> None:
    world = make_world()
    hero = spawn_agent(world, "heroes", 0, 0, attack=5, intent=Intent(attack=True))
    monster = spawn_agent(world, "monsters", 1, 0, hp=4)
    outcome = OutcomeLog()
    run_system(CombatSystem(outcome), world)
    assert monster.has_component(Dead)
    assert outcome.kills[str(hero.id)] == 1


def test_combat_is_simultaneous() -> None:
    world = make_world()
    hero = spawn_agent(world, "heroes", 0, 0, hp=10, attack=4, intent=Intent(attack=True))
    monster = spawn_agent(world, "monsters", 1, 0, hp=10, attack=3, intent=Intent(attack=True))
    run_system(CombatSystem(OutcomeLog()), world)
    assert hero.get_component(Health).current == 7
    assert monster.get_component(Health).current == 6


# --- ai ---------------------------------------------------------------------


def test_hero_steps_toward_monster() -> None:
    world = make_world()
    hero = spawn_agent(world, "heroes", 0, 0)
    spawn_agent(world, "monsters", 4, 0)
    run_system(ScriptedAISystem(open_grid(w=6)), world)
    intent = hero.get_component(Intent)
    assert (intent.dx, intent.dy) == (1, 0)
    assert not intent.attack


def test_hero_opens_closed_door_on_path_to_monster() -> None:
    world = make_world()
    hero = spawn_agent(world, "heroes", 0, 0)
    world.spawn(DOOR_PREFAB, {Position: Position(1, 0), Door: Door(open=False)})
    spawn_agent(world, "monsters", 3, 0)
    run_system(ScriptedAISystem(open_grid(w=5)), world)
    intent = hero.get_component(Intent)
    assert intent.open and (intent.dx, intent.dy) == (0, 0)


def test_hero_attacks_adjacent_monster() -> None:
    world = make_world()
    hero = spawn_agent(world, "heroes", 0, 0)
    spawn_agent(world, "monsters", 1, 0)
    run_system(ScriptedAISystem(open_grid()), world)
    assert hero.get_component(Intent).attack


def test_hero_chooses_loot_next_to_treasure() -> None:
    world = make_world()
    hero = spawn_agent(world, "heroes", 0, 0)
    spawn_treasure(world, 1, 0)  # no monsters, chest one cell away
    run_system(ScriptedAISystem(open_grid()), world)
    intent = hero.get_component(Intent)
    assert intent.loot and not intent.attack


def test_idle_monster_out_of_aggro() -> None:
    world = make_world()
    monster = spawn_agent(world, "monsters", 0, 0)
    spawn_agent(world, "heroes", 19, 0)  # far beyond aggro radius
    run_system(ScriptedAISystem(Grid(20, 2, set())), world)
    intent = monster.get_component(Intent)
    assert (intent.dx, intent.dy, intent.attack) == (0, 0, False)
