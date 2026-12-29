"""Тесты системы наград CP3: RewardConfig, RewardModel, интеграция с TacticalEnv."""

from __future__ import annotations

import numpy as np
import pytest

from environment.gym_env import TacticalEnv
from environment.rewards import (
    DEFAULT_CASUALTY_WEIGHT,
    DEFAULT_DRAW_REWARD,
    DEFAULT_HOLD_PROGRESS_WEIGHT,
    DEFAULT_LOSS_REWARD,
    DEFAULT_TIME_PENALTY,
    DEFAULT_WIN_REWARD,
    RewardBreakdown,
    RewardConfig,
    RewardModel,
)
from simulation.units import Side
from simulation.world import Outcome


def make_env(config, **kwargs):
    kwargs.setdefault("opponent_sources", {})
    return TacticalEnv("symmetric", seed=1, config=config, **kwargs)


# --- RewardConfig -----------------------------------------------------------


def test_default_reward_config_matches_cp2():
    cfg = RewardConfig()
    assert cfg.win_reward == DEFAULT_WIN_REWARD == 1.0
    assert cfg.draw_reward == DEFAULT_DRAW_REWARD == 0.0
    assert cfg.loss_reward == DEFAULT_LOSS_REWARD == -1.0
    assert cfg.casualty_weight == DEFAULT_CASUALTY_WEIGHT == 0.05
    assert cfg.hold_progress_weight == DEFAULT_HOLD_PROGRESS_WEIGHT == 0.0
    assert cfg.time_penalty == DEFAULT_TIME_PENALTY == 0.0


def test_reward_config_is_immutable_and_supports_overrides():
    cfg = RewardConfig()
    with pytest.raises(Exception):
        cfg.casualty_weight = 1.0  # type: ignore[misc]
    other = cfg.with_overrides(casualty_weight=0.2, time_penalty=0.01)
    assert other.casualty_weight == 0.2
    assert other.time_penalty == 0.01
    assert cfg.casualty_weight == 0.05
    assert cfg.time_penalty == 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"casualty_weight": -0.1},
        {"hold_progress_weight": -1.0},
        {"time_penalty": -0.001},
        {"win_reward": float("nan")},
        {"loss_reward": float("inf")},
        {"draw_reward": "1"},
        {"casualty_weight": True},
    ],
)
def test_reward_config_validation_rejects_bad_values(kwargs):
    with pytest.raises(ValueError):
        RewardConfig(**kwargs)


# --- RewardModel -------------------------------------------------------------


def test_tick_breakdown_signs_and_weights():
    model = RewardModel(
        RewardConfig(
            casualty_weight=0.1,
            hold_progress_weight=0.25,
            time_penalty=0.01,
        )
    )
    step = model.tick_breakdown(
        own_casualties_delta=2,
        enemy_casualties_delta=5,
        hold_progress_delta=1,
        ticks=1,
    )
    assert step.casualties == pytest.approx(0.3)
    assert step.hold_progress == pytest.approx(0.25)
    assert step.time == pytest.approx(-0.01)
    assert step.terminal == 0.0
    assert step.total == pytest.approx(0.54)

    negative = model.tick_breakdown(
        own_casualties_delta=3,
        enemy_casualties_delta=0,
        hold_progress_delta=-2,
        ticks=2,
    )
    assert negative.casualties == pytest.approx(-0.3)
    assert negative.hold_progress == pytest.approx(-0.5)
    assert negative.time == pytest.approx(-0.02)
    assert negative.total == pytest.approx(-0.82)

    empty = model.tick_breakdown(ticks=5)
    assert empty.time == pytest.approx(-0.05)
    assert empty.total == pytest.approx(-0.05)


def test_breakdown_addition_and_to_dict():
    first = RewardBreakdown(casualties=0.1, hold_progress=0.2)
    second = RewardBreakdown(time=-0.01, terminal=1.0)
    total = first + second
    assert total.casualties == pytest.approx(0.1)
    assert total.hold_progress == pytest.approx(0.2)
    assert total.time == pytest.approx(-0.01)
    assert total.terminal == pytest.approx(1.0)
    assert total.total == pytest.approx(1.29)
    data = total.to_dict()
    assert data["total"] == pytest.approx(1.29)
    assert set(data) == {
        "total",
        "casualties",
        "ammo",
        "hold_progress",
        "objective_progress",
        "time",
        "terminal",
    }
    with pytest.raises(TypeError):
        _ = first + 1  # type: ignore[operator]


def test_terminal_reward_is_relative_to_own_side():
    model = RewardModel(RewardConfig(win_reward=2.0, draw_reward=0.5, loss_reward=-3.0))
    assert model.terminal_reward(Outcome.FRIENDLY_WIN, Side.FRIENDLY) == 2.0
    assert model.terminal_reward(Outcome.FRIENDLY_WIN, Side.ENEMY) == -3.0
    assert model.terminal_reward(Outcome.ENEMY_WIN, Side.ENEMY) == 2.0
    assert model.terminal_reward(Outcome.ENEMY_WIN, Side.FRIENDLY) == -3.0
    assert model.terminal_reward(Outcome.DRAW, Side.FRIENDLY) == 0.5
    assert model.terminal_reward(Outcome.DRAW, Side.ENEMY) == 0.5
    assert model.terminal_reward(Outcome.ONGOING, Side.FRIENDLY) == 0.0
    terminal = model.terminal_breakdown(Outcome.FRIENDLY_WIN, Side.FRIENDLY)
    assert terminal.terminal == 2.0
    assert terminal.total == 2.0


# --- Интеграция с TacticalEnv ------------------------------------------------


def test_env_default_reward_config_and_breakdown(config):
    env = make_env(config, frame_skip=1)
    assert env.reward_config == RewardConfig()
    assert env.casualty_weight == 0.05
    env.reset(seed=1)
    _, reward, terminated, truncated, info = env.step(0)
    assert reward == 0.0
    breakdown = info["reward_breakdown"]
    assert set(breakdown) == {
        "total",
        "casualties",
        "ammo",
        "hold_progress",
        "objective_progress",
        "time",
        "terminal",
    }
    assert breakdown["total"] == reward
    assert breakdown["terminal"] == 0.0
    assert not terminated and not truncated


def test_env_time_penalty_in_reward_config(config):
    env = make_env(
        config,
        frame_skip=5,
        reward_config=RewardConfig(time_penalty=0.02),
    )
    env.reset(seed=1)
    _, reward, terminated, truncated, info = env.step(0)
    assert not terminated and not truncated
    assert reward == pytest.approx(-0.10)
    assert info["reward_breakdown"]["time"] == pytest.approx(-0.10)
    assert info["reward_breakdown"]["total"] == pytest.approx(-0.10)


def test_env_hold_progress_reward_and_terminal(config):
    env = TacticalEnv(
        "B",
        seed=1,
        config=config,
        opponent_sources={},
        frame_skip=5,
        max_ticks=50,
        reward_config=RewardConfig(hold_progress_weight=0.1),
    )
    env.reset(seed=1)
    blue = env.world.squads["blue-1"]
    blue.position = np.array([24.5, 24.5])  # центр точки удержания сценария B
    _, reward, terminated, truncated, info = env.step(0)
    assert not terminated and not truncated
    assert env.world.hold_progress["blue-1"] == 5
    assert reward == pytest.approx(0.5)
    assert info["reward_breakdown"]["hold_progress"] == pytest.approx(0.5)
    assert info["reward_breakdown"]["terminal"] == 0.0

    _, reward, terminated, truncated, info = env.step(0)
    assert terminated and not truncated
    assert env.world.outcome is Outcome.FRIENDLY_WIN
    assert info["ticks"] == 3
    assert reward == pytest.approx(1.3)
    assert info["reward_breakdown"]["hold_progress"] == pytest.approx(0.3)
    assert info["reward_breakdown"]["terminal"] == pytest.approx(1.0)


def test_env_legacy_casualty_weight_still_works(config):
    env = make_env(config, casualty_weight=0.2)
    assert env.reward_config == RewardConfig(casualty_weight=0.2)
    assert env.casualty_weight == 0.2
    env.reset(seed=1)
    red = env.world.squads["red-1"]
    red.position = np.array([15.0, 25.0])
    env.step(0)  # контакт
    _, reward, terminated, truncated, info = env.step(5004)
    assert not terminated and not truncated
    assert reward == pytest.approx(red.casualty_count * 0.2)
    assert info["reward_breakdown"]["casualties"] == pytest.approx(reward)


def test_env_rejects_both_reward_config_and_casualty_weight(config):
    with pytest.raises(ValueError):
        TacticalEnv(
            "symmetric",
            seed=1,
            config=config,
            opponent_sources={},
            casualty_weight=0.1,
            reward_config=RewardConfig(),
        )
    with pytest.raises(ValueError):
        TacticalEnv(
            "symmetric",
            seed=1,
            config=config,
            opponent_sources={},
            casualty_weight=-0.1,
        )
