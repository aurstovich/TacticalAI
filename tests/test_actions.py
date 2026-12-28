"""Тесты действий: параметризация, валидация, кодирование, мост решение→действие."""

from __future__ import annotations

import pytest

from ai.base import Decision, DecisionKind
from environment.actions import (
    decode_action,
    decision_to_action,
    discrete_size,
    encode_action,
    validate_action,
)
from simulation.actions import Action, ActionType, Posture, validate_action_against
from simulation.orders import Order, OrderKind
from simulation.scenarios import build_scenario


def test_action_requires_target_for_move():
    with pytest.raises(ValueError):
        Action(ActionType.MOVE_TO)


def test_fire_requires_target_squad():
    with pytest.raises(ValueError):
        Action(ActionType.FIRE_AT)


def test_action_helpers():
    assert Action.hold().kind is ActionType.HOLD
    assert Action.move_to((3, 4)).target_pos == (3.0, 4.0)
    assert Action.fire_at("red-1").target_squad == "red-1"
    assert Action.set_posture(Posture.PRONE).posture is Posture.PRONE
    assert Action.withdraw_to((1, 2)).kind is ActionType.WITHDRAW_TO


def test_fire_at_requires_known_contact():
    """Нельзя стрелять по противнику, зная только его внутренний id."""
    errors = validate_action_against(
        Action.fire_at("red-1"), "blue-1", known_contact_ids=set(), map_size=50
    )
    assert errors
    assert "известных контактов" in errors[0]


def test_fire_at_allowed_for_known_contact():
    errors = validate_action_against(
        Action.fire_at("red-1"), "blue-1", known_contact_ids={"red-1"}, map_size=50
    )
    assert errors == []


def test_fire_at_rejected_for_self():
    errors = validate_action_against(
        Action.fire_at("blue-1"), "blue-1", known_contact_ids={"blue-1"}, map_size=50
    )
    assert errors


def test_move_target_outside_map_rejected():
    errors = validate_action_against(
        Action.move_to((100, 5)), "blue-1", known_contact_ids=set(), map_size=50
    )
    assert errors


def test_validate_action_uses_view_contacts():
    world = build_scenario("A", seed=1)
    view = world.view_for("blue-1")
    # На старте противник далеко и не обнаружен.
    errors = validate_action(Action.fire_at("red-1"), view)
    assert errors


def test_encode_decode_roundtrip_move():
    world = build_scenario("A", seed=1)
    view = world.view_for("blue-1")
    action = Action.move_to((12, 30))
    index = encode_action(action, view)
    restored = decode_action(index, view)
    assert restored.kind is ActionType.MOVE_TO
    assert restored.target_pos == (12.0, 30.0)


def test_encode_decode_roundtrip_hold():
    world = build_scenario("A", seed=1)
    view = world.view_for("blue-1")
    index = encode_action(Action.hold(), view)
    assert decode_action(index, view).kind is ActionType.HOLD


def test_discrete_size_matches_spec():
    from environment.actions import action_space_spec

    spec = action_space_spec()
    assert spec["discrete"]["size_formula"]
    assert discrete_size(50) > 0


def test_decode_rejects_out_of_range():
    world = build_scenario("A", seed=1)
    view = world.view_for("blue-1")
    with pytest.raises(ValueError):
        decode_action(discrete_size(view.map_size) + 5, view)


def test_decision_to_action_for_every_kind():
    world = build_scenario("A", seed=1)
    view = world.view_for("blue-1")
    order = Order(OrderKind.SEIZE, objective=(40.0, 25.0))
    for kind in DecisionKind:
        action = decision_to_action(Decision(kind, "тест", anchor=(10.0, 10.0)), view, order)
        assert isinstance(action, Action)


def test_decision_advance_uses_order_objective():
    world = build_scenario("A", seed=1)
    view = world.view_for("blue-1")
    order = Order(OrderKind.SEIZE, objective=(40.0, 25.0))
    action = decision_to_action(Decision(DecisionKind.ADVANCE), view, order)
    assert action.kind is ActionType.MOVE_TO
    assert action.target_pos == (40.0, 25.0)


def test_decision_withdraw_goes_to_spawn():
    world = build_scenario("A", seed=1)
    view = world.view_for("blue-1")
    action = decision_to_action(Decision(DecisionKind.WITHDRAW), view, None)
    assert action.kind is ActionType.WITHDRAW_TO
    assert action.target_pos == view.spawn
