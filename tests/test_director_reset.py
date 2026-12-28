"""Тесты сброса Director и ограничения истории (регрессии аудита Phase 2).

Аудит нашёл: после world.reset() Director сохранял last_decision_tick,
last_action и known_contacts прошлого эпизода, из-за чего первые тики нового
боя проходили без решений. Здесь зафиксировано корректное поведение.
"""

from __future__ import annotations

from dataclasses import fields

import pytest

from ai.base import CommanderPolicy, Decision, DecisionKind
from ai.director import Director, SquadRuntime, default_policies
from environment.observations import observe
from simulation.actions import Action
from simulation.scenarios import build_scenario


class CountingPolicy(CommanderPolicy):
    """Политика, запоминающая вызовы reset и decide."""

    def __init__(self) -> None:
        self.resets: list[int | None] = []
        self.calls = 0

    def decide(self, view, order):  # noqa: ANN001, ANN201 — минимальный двойник
        self.calls += 1
        return Decision(DecisionKind.HOLD_POSITION, "тест")

    def reset(self, seed: int | None = None) -> None:
        self.resets.append(seed)
        self.calls = 0


def _trace(world, director, ticks: int = 60):
    """Трасса эпизода: тик, исход, флаг обрыва и наблюдения обоих отделений."""
    trace = []
    for _ in range(ticks):
        result = director.tick()
        trace.append(
            (
                result.tick,
                result.outcome.name,
                result.truncated,
                {
                    squad_id: observe(world.view_for(squad_id)).tolist()
                    for squad_id in sorted(world.squads)
                },
            )
        )
        if result.done:
            break
    return trace


def test_director_reset_clears_all_runtime_state(config):
    """Сброс обязан обнулить каждое поле эпизодного состояния.

    Тест перебирает поля dataclass, поэтому новое поле, забытое в reset(),
    сразу проявится как расхождение с эталонным значением.
    """
    world = build_scenario("A", seed=1, config=config)
    director = Director(world, default_policies(world))
    runtime = director.runtimes["blue-1"]

    runtime.last_decision_tick = 99
    runtime.last_decision = Decision(DecisionKind.ADVANCE, "старое")
    runtime.last_action = Action.hold()
    runtime.known_contacts = {"red-1"}
    runtime.decisions_made = 7
    runtime.forced_revisions = 3

    director.reset(seed=1)

    reference = SquadRuntime("blue-1", director.runtimes["blue-1"].policy)
    for field_info in fields(SquadRuntime):
        name = field_info.name
        if name in ("squad_id", "policy"):
            continue
        assert getattr(runtime, name) == getattr(reference, name), (
            f"поле {name} не сброшено"
        )


def test_director_reset_resets_policies_with_seed(config):
    world = build_scenario("A", seed=1, config=config)
    policies = {squad_id: CountingPolicy() for squad_id in world.squads}
    director = Director(world, policies, seed=5)
    for policy in policies.values():
        assert policy.resets == [5]

    director.reset(seed=42)
    for policy in policies.values():
        assert policy.resets[-1] == 42
        assert policy.calls == 0


def test_first_tick_after_reset_makes_decisions(config):
    """Регрессия: после reset первые 10 тиков не принималось ни одного решения."""
    world = build_scenario("A", seed=3, config=config)
    director = Director(world, default_policies(world))
    for _ in range(10):
        if director.tick().done:
            break

    world.reset(seed=3)
    director.reset(seed=3)
    runtime = director.runtimes["blue-1"]
    assert runtime.decisions_made == 0
    assert runtime.last_decision is None
    assert runtime.last_action is None
    assert runtime.known_contacts == set()

    director.tick()
    assert runtime.decisions_made == 1


def test_episode_after_reset_matches_fresh_episode(config):
    """Бой после reset неотличим от свежесобранного мира с тем же seed."""
    world = build_scenario("A", seed=7, config=config)
    director = Director(world, default_policies(world))
    _trace(world, director, ticks=40)

    world.reset(seed=7)
    director.reset(seed=7)
    replay = _trace(world, director, ticks=60)

    fresh_world = build_scenario("A", seed=7, config=config)
    fresh_director = Director(fresh_world, default_policies(fresh_world))
    reference = _trace(fresh_world, fresh_director, ticks=60)

    assert replay == reference


def test_history_default_is_unbounded(config):
    world = build_scenario("A", seed=1, config=config)
    director = Director(world, default_policies(world))
    for _ in range(20):
        if director.tick().done:
            break
    assert len(director.history) == 20


def test_history_limit_zero_disables_history(config):
    world = build_scenario("A", seed=1, config=config)
    director = Director(world, default_policies(world), history_limit=0)
    for _ in range(20):
        if director.tick().done:
            break
    assert director.history == []


def test_history_limit_is_bounded(config):
    world = build_scenario("A", seed=1, config=config)
    director = Director(world, default_policies(world), history_limit=5)
    for _ in range(20):
        if director.tick().done:
            break
    assert len(director.history) == 5
    # Сохраняются последние тики, а не первые.
    assert director.history[-1][0] == world.tick


def test_history_cleared_on_reset(config):
    world = build_scenario("A", seed=1, config=config)
    director = Director(world, default_policies(world), history_limit=10)
    for _ in range(5):
        director.tick()
    assert director.history
    director.reset(seed=1)
    assert director.history == []


def test_history_limit_rejects_negative(config):
    world = build_scenario("A", seed=1, config=config)
    with pytest.raises(ValueError):
        Director(world, default_policies(world), history_limit=-1)
