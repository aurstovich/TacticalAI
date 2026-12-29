"""Тесты кодека CP4: плоское пространство действий, маска, границы слоёв."""

from __future__ import annotations

import ast
import dataclasses
import inspect
import pathlib

import numpy as np
import pytest

from environment.action_space import (
    HOLD_INDEX,
    MOVE_BASE,
    PASSABLE_BY_TERRAIN,
    action_count,
    action_mask,
    decode_index,
    encode_index,
    passable_cells,
)
from environment.actions import (
    MAX_CONTACT_SLOTS,
    decode_action,
    discrete_size,
    encode_action,
)
from environment.observations import CONTACT_FIELDS, observe
from simulation.actions import Action, ActionType, Posture, validate_action_against
from simulation.scenarios import build_scenario
from simulation.terrain import TerrainType, properties
from simulation.view import ContactView

ROOT = pathlib.Path(__file__).resolve().parent.parent

N = 50
N2 = N * N
POSTURE_BASE = MOVE_BASE + N2          # 2501
WITHDRAW_BASE = POSTURE_BASE + len(Posture)  # 2504
FIRE_BASE = WITHDRAW_BASE + N2         # 5004
SIZE = FIRE_BASE + MAX_CONTACT_SLOTS   # 5008


# --- вспомогательные функции ----------------------------------------------


def make_view(config, scenario_id="A", seed=1):
    world = build_scenario(scenario_id, seed=seed, config=config)
    return world.view_for("blue-1")


def make_contact(view, squad_id, dx, dy=0.0, *, age=0, strength=10.0):
    return ContactView(
        squad_id=squad_id,
        position=(view.position[0] + dx, view.position[1] + dy),
        last_seen_tick=view.tick - age,
        confidence=1.0,
        strength_estimate=strength,
        age=age,
    )


def with_contacts(view, contacts):
    return dataclasses.replace(view, contacts=tuple(contacts))


def view_with_four_contacts(view):
    # Нарочно не по порядку: visible_contacts() сортирует по дистанции.
    contacts = [
        make_contact(view, "red-3", 5.0, strength=3.0),
        make_contact(view, "red-1", 3.0, strength=1.0),
        make_contact(view, "red-4", 6.0, strength=4.0),
        make_contact(view, "red-2", 4.0, strength=2.0),
    ]
    return with_contacts(view, contacts)


# --- CP4.1: размер, границы, декодирование --------------------------------


def test_action_count_formula():
    assert action_count(50) == 5008
    # Формула S(N) = 2·N² + 1 + |Posture| + K: при N=20 это 2·400 + 8 = 808.
    assert action_count(20) == 808
    assert action_count(10) == 2 * 100 + 8
    assert action_count(50, max_contacts=2) == 5006
    for map_size in (10, 20, 37, 50):
        for max_contacts in (0, 1, 4, 7):
            expected = 2 * map_size * map_size + 1 + len(Posture) + max_contacts
            assert action_count(map_size, max_contacts) == expected


def test_decode_hold(config):
    view = make_view(config)
    action = decode_index(0, view)
    assert action == Action.hold()
    assert action.kind is ActionType.HOLD
    assert action.target_pos is None
    assert action.target_squad is None
    assert action.posture is None


def test_decode_set_posture_all_values(config):
    view = make_view(config)
    for offset, posture in enumerate((Posture.MOVING, Posture.DEFENSIVE, Posture.PRONE)):
        action = decode_index(POSTURE_BASE + offset, view)
        assert action == Action.set_posture(posture)
        assert action.kind is ActionType.SET_POSTURE
        assert action.posture is posture


def test_decode_move_and_withdraw_cells(config):
    view = make_view(config)
    for cell in (0, 1, 49, 50, 1234, 2499):
        x, y = cell % N, cell // N
        move = decode_index(1 + cell, view)
        assert move.kind is ActionType.MOVE_TO
        assert move.target_pos == (float(x), float(y))
        withdraw = decode_index(WITHDRAW_BASE + cell, view)
        assert withdraw.kind is ActionType.WITHDRAW_TO
        assert withdraw.target_pos == (float(x), float(y))
    assert decode_index(1, view).target_pos == (0.0, 0.0)
    assert decode_index(2500, view).target_pos == (49.0, 49.0)
    assert decode_index(2504, view).target_pos == (0.0, 0.0)
    assert decode_index(5003, view).target_pos == (49.0, 49.0)


def test_decode_other_map_size(config):
    small = config.with_overrides(map_size=20)
    world = build_scenario("symmetric", seed=1, config=small)
    view = world.view_for("blue-1")
    assert action_count(20) == 808
    posture_base = 1 + 400
    withdraw_base = posture_base + 3
    fire_base = withdraw_base + 400
    assert decode_index(1, view).target_pos == (0.0, 0.0)
    assert decode_index(400, view).target_pos == (19.0, 19.0)
    assert decode_index(posture_base, view) == Action.set_posture(Posture.MOVING)
    assert decode_index(withdraw_base, view).kind is ActionType.WITHDRAW_TO
    assert decode_index(withdraw_base + 399, view).target_pos == (19.0, 19.0)
    with pytest.raises(ValueError):
        decode_index(fire_base, view)  # контактов нет
    with pytest.raises(ValueError):
        decode_index(808, view)
    with pytest.raises(ValueError):
        decode_index(807, view)  # слот 3 FIRE_AT без контактов


def test_decode_out_of_range(config):
    view = make_view(config)
    for index in (-1, SIZE, SIZE + 1, 10_000):
        with pytest.raises(ValueError):
            decode_index(index, view)
    # Пустые слоты FIRE_AT при отсутствии контактов — ValueError.
    for slot in range(MAX_CONTACT_SLOTS):
        with pytest.raises(ValueError):
            decode_index(FIRE_BASE + slot, view)


def test_roundtrip_positional_indices(config):
    view = make_view(config)
    for index in range(FIRE_BASE):  # 0..5003
        action = decode_index(index, view)
        assert encode_index(action, view) == index


def test_positional_actions_are_unique(config):
    view = make_view(config)
    actions = {decode_index(index, view) for index in range(FIRE_BASE)}
    assert len(actions) == 5004


def test_encode_positional_examples(config):
    view = make_view(config)
    assert encode_index(Action.hold(), view) == 0
    assert encode_index(Action.move_to((12, 30)), view) == 1 + 30 * N + 12
    assert encode_index(Action.withdraw_to((3, 4)), view) == WITHDRAW_BASE + 4 * N + 3
    for offset, posture in enumerate((Posture.MOVING, Posture.DEFENSIVE, Posture.PRONE)):
        assert encode_index(Action.set_posture(posture), view) == POSTURE_BASE + offset


def test_encode_ignores_inline_posture(config):
    view = make_view(config)
    canonical = encode_index(Action.move_to((12, 30)), view)
    assert encode_index(Action.move_to((12, 30), posture=Posture.DEFENSIVE), view) == canonical
    assert decode_index(canonical, view) == Action.move_to((12, 30))
    assert encode_index(Action.hold(posture=Posture.PRONE), view) == HOLD_INDEX
    assert decode_index(HOLD_INDEX, view) == Action.hold()


def test_encode_rejects_out_of_map_and_bad_actions(config):
    view = make_view(config)
    for pos in ((-1, 5), (50, 10), (10, 50)):
        with pytest.raises(ValueError):
            encode_index(Action.move_to(pos), view)
        with pytest.raises(ValueError):
            encode_index(Action.withdraw_to(pos), view)
    with pytest.raises(ValueError):
        encode_index(Action(ActionType.SET_POSTURE), view)
    with pytest.raises(ValueError):
        encode_index(Action(kind=99), view)  # type: ignore[arg-type]


def test_encode_fire_at_uses_visible_contact_slots(config):
    base_view = make_view(config)
    view = view_with_four_contacts(base_view)
    for slot in range(MAX_CONTACT_SLOTS):
        action = Action.fire_at(f"red-{slot + 1}")
        assert encode_index(action, view) == FIRE_BASE + slot
        assert decode_index(FIRE_BASE + slot, view) == action
    with pytest.raises(ValueError):
        encode_index(Action.fire_at("ghost"), view)
    with pytest.raises(ValueError):
        encode_index(Action.fire_at("red-1"), base_view)  # контактов нет


# --- CP4.2: контакты, маска, проходимость ----------------------------------


def test_passable_table_matches_terrain_registry():
    for terrain in TerrainType:
        assert bool(PASSABLE_BY_TERRAIN[int(terrain)]) is properties(terrain).passable


def test_passable_cells_matches_grid(config):
    view = make_view(config, "C", seed=3)
    passable = passable_cells(view)
    assert passable.shape == (N, N)
    assert passable.dtype == bool
    for y in range(N):
        for x in range(N):
            assert bool(passable[y, x]) == properties(int(view.grid[y, x])).passable
    assert passable.sum() == sum(
        1
        for y in range(N)
        for x in range(N)
        if properties(int(view.grid[y, x])).passable
    )


def test_action_mask_no_contacts(config):
    view = make_view(config)
    passable = passable_cells(view)
    mask = action_mask(view)
    assert mask.shape == (SIZE,)
    assert mask.dtype == bool
    assert mask[HOLD_INDEX]
    assert mask[POSTURE_BASE:WITHDRAW_BASE].all()
    assert not mask[FIRE_BASE:].any()
    flat = passable.ravel()
    assert np.array_equal(mask[MOVE_BASE:POSTURE_BASE], flat)
    assert np.array_equal(mask[WITHDRAW_BASE:FIRE_BASE], flat)
    assert mask.sum() == 4 + 2 * int(passable.sum())
    assert mask.any()


def test_action_mask_accepts_precomputed_passable(config):
    view = make_view(config, "C", seed=5)
    passable = passable_cells(view)
    first = action_mask(view)
    second = action_mask(view, passable=passable)
    assert np.array_equal(first, second)
    with pytest.raises(ValueError):
        action_mask(view, passable=passable[:5])


def test_action_mask_does_not_mutate_view_grid(config):
    view = make_view(config, "C", seed=2)
    before = view.grid.copy()
    assert view.grid.flags.writeable is False
    action_mask(view)
    assert view.grid.flags.writeable is False
    assert np.array_equal(view.grid, before)


def test_action_mask_one_contact_in_range(config):
    base_view = make_view(config)
    view = with_contacts(base_view, [make_contact(base_view, "red-1", 5.0)])
    mask = action_mask(view)
    assert mask[FIRE_BASE:].tolist() == [True, False, False, False]
    assert mask.sum() == 4 + 2 * int(passable_cells(view).sum()) + 1
    assert decode_index(FIRE_BASE, view) == Action.fire_at("red-1")
    for slot in range(1, MAX_CONTACT_SLOTS):
        with pytest.raises(ValueError):
            decode_index(FIRE_BASE + slot, view)


def test_action_mask_contact_outside_engage_range(config):
    base_view = make_view(config)
    # Вне engage_range (12), но в пределах видимости (16).
    view = with_contacts(base_view, [make_contact(base_view, "red-1", 13.0)])
    assert len(view.visible_contacts()) == 1
    mask = action_mask(view)
    assert not mask[FIRE_BASE:].any()
    # Контакт на точной границе engage_range — валиден.
    edge_view = with_contacts(base_view, [make_contact(base_view, "red-1", config.engage_range)])
    assert action_mask(edge_view)[FIRE_BASE:].tolist() == [True, False, False, False]


def test_action_mask_stale_contact_excluded(config):
    base_view = make_view(config)
    stale = make_contact(base_view, "red-1", 3.0, age=config.contact_memory + 1)
    view = with_contacts(base_view, [stale])
    mask = action_mask(view)
    assert not mask[FIRE_BASE:].any()
    with pytest.raises(ValueError):
        decode_index(FIRE_BASE, view)


def test_action_mask_four_contacts_and_decoding(config):
    base_view = make_view(config)
    view = view_with_four_contacts(base_view)
    contacts = view.visible_contacts()
    assert [contact.squad_id for contact in contacts] == ["red-1", "red-2", "red-3", "red-4"]
    mask = action_mask(view)
    assert mask[FIRE_BASE:].tolist() == [True, True, True, True]
    assert mask.sum() == 4 + 2 * int(passable_cells(view).sum()) + 4
    for slot, contact in enumerate(contacts):
        assert decode_index(FIRE_BASE + slot, view).target_squad == contact.squad_id
    actions = {decode_index(index, view) for index in range(SIZE)}
    assert len(actions) == SIZE
    for index in range(SIZE):
        assert encode_index(decode_index(index, view), view) == index


def test_action_mask_blocks_impassable_cells(config):
    world = build_scenario("B", seed=1, config=config)
    view = world.view_for("blue-1")
    obstacles = np.argwhere(view.grid == int(TerrainType.OBSTACLE))
    assert len(obstacles) > 0
    passable = passable_cells(view)
    mask = action_mask(view)
    for y, x in obstacles[:5]:
        assert not passable[y, x]
        cell = int(y) * N + int(x)
        assert not mask[MOVE_BASE + cell]
        assert not mask[WITHDRAW_BASE + cell]
    # Каждая проходимая клетка (включая лес, здания, дороги, укрытия) открыта.
    for y, x in np.argwhere(view.grid == int(TerrainType.FOREST))[:5]:
        cell = int(y) * N + int(x)
        assert mask[MOVE_BASE + cell]
        assert mask[WITHDRAW_BASE + cell]


def test_masked_indices_decode_to_valid_actions(config):
    base_view = make_view(config, "C", seed=7)
    view = view_with_four_contacts(base_view)
    mask = action_mask(view)
    for index in np.flatnonzero(mask):
        action = decode_index(int(index), view)
        if action.kind in (ActionType.MOVE_TO, ActionType.WITHDRAW_TO):
            assert view.is_passable(action.target_pos)
        elif action.kind is ActionType.FIRE_AT:
            assert action.target_squad in {c.squad_id for c in view.visible_contacts()[:4]}


@pytest.mark.parametrize("scenario_id", ["A", "B", "C"])
def test_action_mask_never_empty_on_scenarios(scenario_id, config):
    for seed in (1, 2, 3):
        world = build_scenario(scenario_id, seed=seed, config=config)
        for squad in world.squads.values():
            view = world.view_for(squad.id)
            mask = action_mask(view)
            assert mask.shape == (action_count(view.map_size),)
            assert mask.any()
            assert mask[HOLD_INDEX]
            assert mask[POSTURE_BASE:WITHDRAW_BASE].all()


def test_action_mask_not_empty_on_map_with_single_passable_cell(config):
    base_view = make_view(config)
    grid = np.full((N, N), int(TerrainType.OBSTACLE), dtype=np.int8)
    x, y = int(round(base_view.position[0])), int(round(base_view.position[1]))
    grid[y, x] = int(TerrainType.OPEN)
    grid.flags.writeable = False
    view = dataclasses.replace(base_view, grid=grid)
    passable = passable_cells(view)
    assert passable.sum() == 1
    mask = action_mask(view)
    assert mask[HOLD_INDEX]
    assert mask[POSTURE_BASE:WITHDRAW_BASE].all()
    assert mask.sum() == 4 + 2
    assert not mask[FIRE_BASE:].any()


def test_contact_slots_match_observation_block(config):
    base_view = make_view(config)
    view = view_with_four_contacts(base_view)
    observation = observe(view)
    block = observation[-MAX_CONTACT_SLOTS * CONTACT_FIELDS:]
    scale = max(view.map_size - 1, 1)
    for slot, contact in enumerate(view.visible_contacts()[:MAX_CONTACT_SLOTS]):
        base = slot * CONTACT_FIELDS
        assert block[base] == pytest.approx(1.0)
        expected_dx = np.clip((contact.position[0] - view.position[0]) / scale, -1.0, 1.0)
        expected_dy = np.clip((contact.position[1] - view.position[1]) / scale, -1.0, 1.0)
        assert block[base + 1] == pytest.approx(expected_dx)
        assert block[base + 2] == pytest.approx(expected_dy)
        assert block[base + 4] == pytest.approx(contact.strength_estimate / max(view.max_size, 1))
        assert decode_index(FIRE_BASE + slot, view).target_squad == contact.squad_id
    assert action_mask(view)[FIRE_BASE:].all()


# --- CP4.3: совместимость и границы слоёв ----------------------------------


def _imported_modules(path: pathlib.Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


def test_action_space_imports_are_limited():
    allowed = {
        "__future__",
        "collections.abc",
        "numpy",
        "simulation.actions",
        "simulation.terrain",
        "simulation.view",
        "environment.actions",
    }
    modules = _imported_modules(ROOT / "environment" / "action_space.py")
    assert modules <= allowed
    forbidden = {"ai", "gymnasium", "stable_baselines3", "pygame"}
    for module in modules:
        assert module.split(".")[0] not in forbidden


def test_environment_and_simulation_have_no_rl_imports():
    # CP2: gymnasium разрешён только слою environment и только в gym_env.py;
    # stable_baselines3 и pygame не импортируются нигде в этих пакетах.
    forbidden = {"stable_baselines3", "pygame"}
    gym_allowed = {
        ROOT / "environment" / "gym_env.py",
        ROOT / "environment" / "training_env.py",  # CP7: SeedStreamWrapper (gym.Wrapper)
    }
    for package in ("environment", "simulation", "ai"):
        for path in (ROOT / package).glob("*.py"):
            for module in _imported_modules(path):
                root = module.split(".")[0]
                assert root not in forbidden, f"{path.name} импортирует {module}"
                if root == "gymnasium":
                    assert path in gym_allowed, f"{path.name} импортирует {module}"


def test_simulation_does_not_import_environment_or_ai():
    forbidden = {"environment", "ai", "visualization"}
    for path in (ROOT / "simulation").glob("*.py"):
        for module in _imported_modules(path):
            assert module.split(".")[0] not in forbidden, f"{path.name} импортирует {module}"


def test_legacy_codec_unchanged(config):
    view = make_view(config)
    assert discrete_size(50) == 10_004
    assert discrete_size(20) == 1_604
    assert encode_action(Action.hold(), view) == 0
    assert encode_action(Action.move_to((12, 30)), view) == 4_012
    assert encode_action(Action.set_posture(Posture.PRONE), view) == 5_000
    assert encode_action(Action.withdraw_to((1, 2)), view) == 7_601

    restored = decode_action(encode_action(Action.move_to((12, 30)), view), view)
    assert restored == Action.move_to((12, 30))
    legacy_posture = decode_action(5_000, view)
    assert legacy_posture == Action.set_posture(Posture.DEFENSIVE)
    legacy_withdraw = decode_action(7_601, view)
    assert legacy_withdraw == Action.withdraw_to((1, 2))
    assert decode_action(0, view) == Action.hold()


def test_public_signatures_unchanged():
    from ai.director import Director
    from ai.scripted import ScriptedCommander
    from simulation.world import World

    expected = {
        Action: "(kind: 'ActionType', target_pos: 'tuple[float, float] | None' = None, target_squad: 'str | None' = None, posture: 'Posture | None' = None) -> None",
        World.__init__: "(self, game_map: 'GameMap', squads: 'list[Squad]', config: 'SimConfig', seed: 'int | None' = None, objectives: 'list[tuple[float, float]] | None' = None, victory: 'VictoryRule | None' = None, max_ticks: 'int | None' = None) -> 'None'",
        World.step: "(self, actions: 'dict[str, Action] | None' = None, actions_provider=None) -> 'StepResult'",
        World.reset: "(self, seed: 'int | None' = None) -> 'None'",
        Director.__init__: "(self, world: 'World', policies: 'dict[str, CommanderPolicy]', seed: 'int | None' = None, history_limit: 'int | None' = None) -> 'None'",
        Director.tick: "(self) -> 'StepResult'",
        Director.reset: "(self, seed: 'int | None' = None) -> 'None'",
        ScriptedCommander.decide: "(self, view: 'SquadView', order: 'Order | None') -> 'Decision'",
        ScriptedCommander.reset: "(self, seed: 'int | None' = None) -> 'None'",
        validate_action_against: "(action: 'Action', squad_id: 'str', known_contact_ids: 'set[str]', map_size: 'int') -> 'list[str]'",
    }
    for target, signature in expected.items():
        assert str(inspect.signature(target)) == signature, target
    assert [(m.name, m.value) for m in ActionType] == [
        ("HOLD", 0), ("MOVE_TO", 1), ("FIRE_AT", 2), ("SET_POSTURE", 3), ("WITHDRAW_TO", 4),
    ]
    assert [(m.name, m.value) for m in Posture] == [
        ("MOVING", 0), ("DEFENSIVE", 1), ("PRONE", 2),
    ]
