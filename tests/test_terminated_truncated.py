"""Тесты разделения terminated и truncated (CP1.3).

Естественный конец боя (победа/поражение/ничья по правилам) — terminated.
Обрыв по max_ticks — truncated. Флаги взаимоисключающи, done остаётся
совместимым со старым кодом GUI и headless.
"""

from __future__ import annotations

import numpy as np
import pytest

from runner import run_scenario
from simulation.scenarios import build_scenario
from simulation.units import SoldierStatus, SquadState
from simulation.world import Outcome, StepResult


def test_step_result_defaults_are_backwards_compatible():
    result = StepResult(0, False, Outcome.ONGOING)
    assert result.truncated is False
    assert result.terminated is False

    finished = StepResult(3, True, Outcome.DRAW)
    assert finished.truncated is False
    assert finished.terminated is True


def test_ongoing_tick_is_neither_terminated_nor_truncated(config):
    world = build_scenario("A", seed=1, config=config)
    result = world.step({})
    assert not result.done
    assert not result.terminated
    assert not result.truncated


def test_natural_win_is_terminated(config):
    """Полный отход противника — игровая победа, а не обрыв по времени."""
    world = build_scenario("A", seed=1, config=config)
    red = world.squads["red-1"]
    red.state = SquadState.ROUTED
    red.morale = 0.0

    result = world.step({})
    assert result.done
    assert result.outcome is Outcome.FRIENDLY_WIN
    assert result.terminated
    assert not result.truncated


def test_natural_loss_is_terminated(config):
    """Полный отход синих — игровое поражение, а не обрыв по времени."""
    world = build_scenario("A", seed=1, config=config)
    blue = world.squads["blue-1"]
    blue.state = SquadState.ROUTED
    blue.morale = 0.0

    result = world.step({})
    assert result.done
    assert result.outcome is Outcome.ENEMY_WIN
    assert result.terminated
    assert not result.truncated


def test_natural_draw_is_terminated(config):
    """Обе стороны уничтожены до лимита — естественная ничья."""
    world = build_scenario("A", seed=1, config=config)
    for squad in world.squads.values():
        for soldier in squad.soldiers:
            soldier.status = SoldierStatus.KILLED
        squad.state = SquadState.DESTROYED

    result = world.step({})
    assert result.done
    assert result.outcome is Outcome.DRAW
    assert result.terminated
    assert not result.truncated


def test_objective_win_is_terminated(config):
    world = build_scenario("B", seed=1, config=config)
    objective = world.objectives[0]
    blue = world.squads["blue-1"]
    red = world.squads["red-1"]
    blue.position = np.array(objective, dtype=float)
    red.position = np.array([world.map.size - 3.0, world.map.size - 3.0])

    result = None
    for _ in range(config.hold_ticks + 2):
        result = world.step({})
        if result.done:
            break

    assert result is not None and result.done
    assert result.outcome is Outcome.FRIENDLY_WIN
    assert result.terminated
    assert not result.truncated
    assert result.tick < world.max_ticks


def test_tick_limit_is_truncated_not_terminated(config):
    world = build_scenario("A", seed=1, config=config, max_ticks=1)
    result = world.step({})
    assert result.done
    assert result.truncated
    assert not result.terminated
    assert result.tick == 1
    assert result.outcome in set(Outcome)


def test_draw_at_tick_limit_is_truncated_not_terminated(config):
    """Ничья по остаткам сил на лимите — обрыв, а не естественная ничья."""
    world = build_scenario("A", seed=1, config=config, max_ticks=1)
    result = world.step({})
    assert result.outcome is Outcome.DRAW
    assert result.truncated
    assert not result.terminated


def test_truncation_reports_force_comparison_outcome(config):
    """При обрыве исход по остаткам сил сохраняется, но помечается truncated."""
    world = build_scenario("A", seed=1, config=config, max_ticks=1)
    red = world.squads["red-1"]
    for soldier in red.soldiers[1:]:
        soldier.status = SoldierStatus.KILLED
    result = world.step({})
    assert result.truncated
    assert result.outcome is Outcome.FRIENDLY_WIN


def test_step_after_truncation_raises(config):
    world = build_scenario("A", seed=1, config=config, max_ticks=1)
    world.step({})
    assert world.truncated
    with pytest.raises(RuntimeError):
        world.step({})


def test_reset_clears_truncated_flag(config):
    world = build_scenario("A", seed=1, config=config, max_ticks=1)
    world.step({})
    assert world.truncated

    world.reset(seed=1)
    assert world.truncated is False
    assert world.outcome is Outcome.ONGOING
    assert world.tick == 0


def test_run_scenario_surfaces_truncation(config):
    _, _, result = run_scenario("A", seed=1, config=config, max_ticks=1)
    assert result.done
    assert result.truncated
    assert not result.terminated
