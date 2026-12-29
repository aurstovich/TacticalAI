"""Тесты ActionSource (CP2): общий интерфейс скрипта и модели."""

from __future__ import annotations

import dataclasses

import pytest

from ai.base import CommanderPolicy, Decision, DecisionKind
from ai.scripted import ScriptedCommander
from environment.action_source import (
    ActionSource,
    ModelActionSource,
    ScriptedActionSource,
)
from environment.actions import decision_to_action
from simulation.actions import Action, Posture
from simulation.scenarios import build_scenario
from simulation.view import ContactView, OrderView


def _view(config):
    world = build_scenario("A", seed=1, config=config)
    return world.view_for("blue-1")


def test_action_source_is_abstract():
    with pytest.raises(TypeError):
        ActionSource()  # type: ignore[abstract]


def test_action_source_default_reset_returns_none():
    class DummySource(ActionSource):
        def select(self, view):
            return Action.hold()

    assert DummySource().reset(seed=1) is None


def test_scripted_source_matches_policy_pipeline(config):
    view = _view(config)
    assert isinstance(view.order, OrderView)
    source = ScriptedActionSource()
    fresh_policy = ScriptedCommander()
    expected = decision_to_action(
        fresh_policy.decide(view, view.order), view, view.order
    )
    assert source.select(view) == expected
    assert isinstance(source.select(view), Action)


class _FakePolicy(CommanderPolicy):
    def __init__(self):
        self.calls = []
        self.resets = []

    def decide(self, view, order):
        self.calls.append((view, order))
        return Decision(DecisionKind.HOLD_POSITION, "fake")

    def reset(self, seed=None):
        self.resets.append(seed)


def test_scripted_source_uses_policy_and_reset_seed(config):
    view = _view(config)
    policy = _FakePolicy()
    source = ScriptedActionSource(policy)
    action = source.select(view)
    assert len(policy.calls) == 1
    assert policy.calls[0] == (view, view.order)
    assert action == Action.hold(posture=Posture.DEFENSIVE)
    source.reset(seed=17)
    source.reset(seed=None)
    assert policy.resets == [17, None]


def test_scripted_source_can_take_custom_policy():
    policy = _FakePolicy()
    assert ScriptedActionSource(policy).policy is policy


def test_model_source_fixed_and_callable_indices(config):
    view = _view(config)
    assert ModelActionSource(0).select(view) == Action.hold()
    assert ModelActionSource(1 + 30 * 50 + 12).select(view) == Action.move_to((12, 30))
    assert ModelActionSource(2501).select(view) == Action.set_posture(Posture.MOVING)
    assert ModelActionSource(2503).select(view) == Action.set_posture(Posture.PRONE)

    seen = []

    def selector(snapshot):
        seen.append(snapshot)
        return 1 + 4 * 50 + 7

    action = ModelActionSource(selector).select(view)
    assert action == Action.move_to((7, 4))
    assert seen == [view]


def test_model_source_fire_at_uses_visible_contact(config):
    view = _view(config)
    contact = ContactView(
        squad_id="red-1",
        position=(view.position[0] + 4.0, view.position[1]),
        last_seen_tick=view.tick,
        confidence=1.0,
        strength_estimate=10.0,
        age=0,
    )
    view_with_contact = dataclasses.replace(view, contacts=(contact,))
    assert ModelActionSource(5004).select(view_with_contact) == Action.fire_at("red-1")


def test_model_source_invalid_index_raises(config):
    view = _view(config)
    for index in (-1, 5004, 5008):
        with pytest.raises(ValueError):
            ModelActionSource(index).select(view)
