"""Тесты CP7: SeedStreamWrapper, step_action, evaluate_source_policy, требования."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

from environment.action_source import ScriptedActionSource
from environment.action_space import action_mask
from environment.evaluation import evaluate_source_policy
from environment.gym_env import TacticalEnv
from environment.training_env import (
    TRAINING_SEED_MAX,
    TRAINING_SEED_MIN,
    SeedStreamWrapper,
)
from simulation.actions import Action, Posture
from simulation.scenarios import build_scenario

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _make_wrapper(config, stream_seed=123, **kwargs):
    env = TacticalEnv("C", seed=1, config=config, opponent_sources={})
    return SeedStreamWrapper(env, seed=stream_seed, **kwargs)


# --- SeedStreamWrapper -------------------------------------------------------


def test_seed_stream_reproducible_and_in_training_range(config):
    first = _make_wrapper(config, stream_seed=123)
    second = _make_wrapper(config, stream_seed=123)
    other = _make_wrapper(config, stream_seed=124)

    obs, info = first.reset(seed=42)  # seed от SB3 игнорируется в тренировочном режиме
    seed0 = info["episode_seed"]
    assert seed0 == first.seed_history[0]
    assert TRAINING_SEED_MIN <= seed0 <= TRAINING_SEED_MAX
    assert seed0 != 42
    obs2, info2 = first.reset()
    assert info2["episode_seed"] == first.seed_history[1]
    assert info2["episode_seed"] != seed0
    assert len(first.seed_history) == 2
    assert first.episode_index == 2
    assert first.last_seed == info2["episode_seed"]

    _, info_b = second.reset(seed=42)
    assert info_b["episode_seed"] == seed0
    second.reset()
    assert second.seed_history == first.seed_history
    other.reset()
    assert other.seed_history[0] != seed0
    # Точное совпадение с формулой потока default_rng(seed).
    expected = np.random.default_rng(123).integers(
        TRAINING_SEED_MIN, TRAINING_SEED_MAX + 1, size=2
    )
    assert first.seed_history == [int(value) for value in expected]


def test_seed_stream_wrapper_changes_maps_for_c(config):
    wrapper = _make_wrapper(config, stream_seed=5)
    wrapper.reset()
    grid_first = wrapper.unwrapped.world.map.grid.copy()
    wrapper.reset()
    grid_second = wrapper.unwrapped.world.map.grid.copy()
    assert not np.array_equal(grid_first, grid_second)
    assert wrapper.unwrapped.world.tick == 0
    # Та же обёртка с тем же stream_seed воспроизводит ту же карту.
    replica = _make_wrapper(config, stream_seed=5)
    replica.reset()
    assert np.array_equal(replica.unwrapped.world.map.grid, grid_first)


def test_raw_env_reset_none_still_keeps_seed_cp5(config):
    world = build_scenario("C", seed=3, config=config)
    grid = world.map.grid.copy()
    world.reset()
    assert world.seed == 3
    assert np.array_equal(world.map.grid, grid)
    env = TacticalEnv("C", seed=3, config=config, opponent_sources={})
    env.reset(seed=3)
    grid_env = env.world.map.grid.copy()
    env.reset()
    assert env.world.seed == 3
    assert np.array_equal(env.world.map.grid, grid_env)


def test_seed_stream_honors_explicit_seed_only_when_enabled(config):
    wrapper = _make_wrapper(config, stream_seed=7, honor_explicit_seed=True)
    _, info = wrapper.reset(seed=123)
    assert info["episode_seed"] == 123
    _, info2 = wrapper.reset()
    assert TRAINING_SEED_MIN <= info2["episode_seed"] <= TRAINING_SEED_MAX
    assert wrapper.seed_history == [123, info2["episode_seed"]]
    # Явный seed не сдвинул поток: следующий seed — первый из default_rng(7).
    expected_first = int(
        np.random.default_rng(7).integers(TRAINING_SEED_MIN, TRAINING_SEED_MAX + 1)
    )
    assert info2["episode_seed"] == expected_first


def test_seed_stream_wrapper_forwards_action_masks(config):
    env = TacticalEnv("A", seed=1, config=config, opponent_sources={})
    wrapper = SeedStreamWrapper(env, seed=1)
    wrapper.reset()
    mask = wrapper.action_masks()
    assert mask.shape == (5008,)
    assert mask.dtype == bool
    assert mask[0] and mask[2501:2504].all()


# --- step_action -------------------------------------------------------------


def test_step_action_matches_step_for_hold(config):
    env_step = TacticalEnv("symmetric", seed=1, config=config, opponent_sources={}, frame_skip=5)
    env_action = TacticalEnv("symmetric", seed=1, config=config, opponent_sources={}, frame_skip=5)
    obs_step, _ = env_step.reset(seed=1)
    obs_action, _ = env_action.reset(seed=1)
    assert np.array_equal(obs_step, obs_action)

    obs_step, r_step, t_step, tr_step, info_step = env_step.step(0)
    obs_action, r_action, t_action, tr_action, info_action = env_action.step_action(Action.hold())
    assert np.array_equal(obs_step, obs_action)
    assert r_step == r_action
    assert (t_step, tr_step) == (t_action, tr_action)
    assert info_step == info_action
    assert env_step.world.truth_state() == env_action.world.truth_state()


def test_step_action_preserves_inline_posture_of_move_to(config):
    env_step = TacticalEnv("symmetric", seed=1, config=config, opponent_sources={}, frame_skip=5)
    env_action = TacticalEnv("symmetric", seed=1, config=config, opponent_sources={}, frame_skip=5)
    env_step.reset(seed=1)
    env_action.reset(seed=1)
    # Одинаковое состояние изготовки PRONE, затем MOVE_TO.
    env_step.step(2501 + int(Posture.PRONE))
    env_action.step_action(Action.set_posture(Posture.PRONE))
    obs_step, _, _, _, info_step = env_step.step(1 + 25 * 50 + 30)
    obs_action, _, _, _, info_action = env_action.step_action(
        Action.move_to((30, 25), posture=Posture.PRONE)
    )
    assert env_step.world.squads["blue-1"].posture is Posture.PRONE
    assert env_action.world.squads["blue-1"].posture is Posture.PRONE
    assert np.array_equal(obs_step, obs_action)
    assert info_step == info_action
    assert env_step.world.truth_state() == env_action.world.truth_state()


def test_step_action_rejects_non_action_and_finished_episode(config):
    env = TacticalEnv("symmetric", seed=1, config=config, opponent_sources={})
    env.reset(seed=1)
    with pytest.raises(TypeError):
        env.step_action(0)  # type: ignore[arg-type]
    world = build_scenario("symmetric", seed=1, config=config)
    world.squads["red-1"].state = world.squads["red-1"].state.DESTROYED
    env2 = TacticalEnv("symmetric", seed=1, config=config, opponent_sources={})
    env2.reset(seed=1)
    red = env2.world.squads["red-1"]
    red.state = red.state.ROUTED
    red.morale = 0.0
    _, _, terminated, _, _ = env2.step_action(Action.hold())
    assert terminated
    with pytest.raises(RuntimeError):
        env2.step_action(Action.hold())


# --- evaluate_source_policy --------------------------------------------------


def test_evaluate_source_policy_scripted_both_sides(config):
    env = TacticalEnv("symmetric", seed=1, config=config, frame_skip=5, max_ticks=40)
    first = evaluate_source_policy(env, ScriptedActionSource(), seeds=[1, 2], policy_name="scripted")
    second = evaluate_source_policy(env, ScriptedActionSource(), seeds=[1, 2], policy_name="scripted")
    assert first.to_dict() == second.to_dict()
    assert first.count == 2
    assert first.wins + first.draws + first.losses + first.truncated_count == 2
    assert first.mean_ticks <= 40.0
    assert first.early_break_counts

    env_red = TacticalEnv(
        "symmetric", seed=1, config=config, squad_id="red-1", frame_skip=5, max_ticks=40
    )
    report_red = evaluate_source_policy(
        env_red, ScriptedActionSource(), seeds=[1], policy_name="scripted"
    )
    assert report_red.count == 1
    assert report_red.episodes[0].scenario_id == "symmetric"


# --- требования CP7 ----------------------------------------------------------


def test_requirements_rl_pinned_and_main_clean():
    rl = (ROOT / "requirements-rl.txt").read_text(encoding="utf-8")
    assert "-r requirements.txt" in rl
    assert "torch==2.16.0+cpu" in rl
    assert "stable-baselines3==2.9.2" in rl
    assert "sb3-contrib==2.9.2" in rl
    assert "extra-index-url" in rl
    main = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    for token in ("torch", "stable-baselines3", "sb3-contrib"):
        assert token not in main


def test_gitignore_excludes_models_and_logs():
    content = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "models/" in content
    assert "logs/" in content
