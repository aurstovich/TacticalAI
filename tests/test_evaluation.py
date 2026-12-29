"""Тесты оценочного харнесса и метрик CP3."""

from __future__ import annotations

import ast
import json
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from environment.evaluation import (
    EpisodeMetrics,
    EvaluationReport,
    evaluate_episode,
    evaluate_policy,
    format_report,
    hold_policy,
    make_random_policy,
)
from environment.gym_env import TacticalEnv
from simulation.world import Outcome

ROOT = pathlib.Path(__file__).resolve().parent.parent
CENTER_INDEX = 1 + 24 * 50 + 24  # клетка (24, 24) — центр точки удержания B


# --- референсные политики ----------------------------------------------------


def test_hold_policy_returns_hold_index():
    mask = np.zeros(5008, dtype=bool)
    mask[0] = True
    assert hold_policy(np.zeros(57, dtype=np.float32), mask) == 0
    assert hold_policy(None, np.ones(5008, dtype=bool)) == 0  # type: ignore[arg-type]


def test_random_policy_respects_mask_and_is_deterministic():
    mask = np.zeros(5008, dtype=bool)
    mask[[0, 3, 7, 5004]] = True
    first = make_random_policy(42)
    second = make_random_policy(42)
    seq_first = [first(None, mask) for _ in range(60)]  # type: ignore[arg-type]
    seq_second = [second(None, mask) for _ in range(60)]  # type: ignore[arg-type]
    assert seq_first == seq_second
    assert set(seq_first) <= {0, 3, 7, 5004}
    assert len(set(seq_first)) > 1
    # Пустая маска не должна ронять политику.
    assert make_random_policy(1)(None, np.zeros(5008, dtype=bool)) == 0  # type: ignore[arg-type]


# --- evaluate_episode --------------------------------------------------------


def test_evaluate_episode_hold_idle_truncated(config):
    env = TacticalEnv(
        "symmetric",
        seed=1,
        config=config,
        opponent_sources={},
        frame_skip=5,
        max_ticks=12,
    )
    metrics = evaluate_episode(env, hold_policy, seed=1, policy_name="hold")
    assert isinstance(metrics, EpisodeMetrics)
    assert metrics.seed == 1
    assert metrics.scenario_id == "symmetric"
    assert metrics.policy_name == "hold"
    assert metrics.steps == 3
    assert metrics.ticks == 12
    assert metrics.terminated is False
    assert metrics.truncated is True
    assert metrics.outcome is Outcome.DRAW  # compare_forces, но не результат W/D/L
    assert metrics.result == "truncated"
    assert metrics.termination_reason == "time_limit"
    assert metrics.total_reward == 0.0
    assert metrics.reward_casualties == 0.0
    assert metrics.reward_hold_progress == 0.0
    assert metrics.reward_time == 0.0
    assert metrics.reward_terminal == 0.0
    assert metrics.own_casualties == 0
    assert metrics.enemy_casualties == 0
    assert metrics.own_ammo_spent == 0.0
    assert metrics.enemy_ammo_spent == 0.0
    assert metrics.first_contact_tick is None
    assert metrics.max_contacts == 0
    assert metrics.early_breaks == {"truncated": 1}
    assert metrics.rejected_actions == 0
    assert metrics.path_not_found == 0


def test_evaluate_episode_win_metrics(config):
    env = TacticalEnv(
        "B",
        seed=1,
        config=config,
        opponent_sources={},
        frame_skip=5,
        max_ticks=100,
    )

    def center_policy(observation, action_mask):
        return CENTER_INDEX

    metrics = evaluate_episode(env, center_policy, seed=1, policy_name="center")
    assert metrics.result == "win"
    assert metrics.outcome is Outcome.FRIENDLY_WIN
    assert metrics.terminated is True
    assert metrics.truncated is False
    assert metrics.steps == 5
    assert metrics.ticks == 22
    assert metrics.total_reward == pytest.approx(1.0)
    assert metrics.reward_terminal == pytest.approx(1.0)
    assert metrics.early_breaks == {"done": 1}
    assert metrics.own_casualties == 0 and metrics.enemy_casualties == 0


def test_evaluate_episode_result_is_relative_to_controlled_side(config):
    env = TacticalEnv(
        "B",
        seed=1,
        config=config,
        squad_id="red-1",
        opponent_sources={},
        frame_skip=5,
        max_ticks=100,
    )
    metrics = evaluate_episode(
        env, lambda obs, mask: CENTER_INDEX, seed=1, policy_name="center"
    )
    assert metrics.outcome is Outcome.ENEMY_WIN
    assert metrics.result == "win"
    assert metrics.reward_terminal == pytest.approx(1.0)


def test_evaluate_episode_contact_and_ammo_metrics(config):
    env = TacticalEnv("symmetric", seed=1, config=config, frame_skip=5, max_ticks=60)
    metrics = evaluate_episode(env, hold_policy, seed=1, policy_name="hold")
    assert metrics.terminated is True
    assert metrics.truncated is False
    assert metrics.result == "loss"
    assert metrics.outcome is Outcome.ENEMY_WIN
    assert metrics.steps == 8
    assert metrics.ticks == 36
    assert metrics.own_casualties == 4
    assert metrics.enemy_casualties == 0
    assert metrics.own_ammo_spent == 0.0
    assert metrics.enemy_ammo_spent == pytest.approx(132.0)
    assert metrics.first_contact_tick == 20
    assert metrics.max_contacts == 1
    assert metrics.early_breaks == {"done": 1, "new_contact": 1}
    assert metrics.total_reward == pytest.approx(-1.2)
    assert metrics.reward_casualties == pytest.approx(-0.2)
    assert metrics.reward_terminal == pytest.approx(-1.0)
    assert metrics.rejected_actions == 0
    assert metrics.path_not_found == 0


def test_evaluate_episode_random_policy_respects_mask(config):
    env = TacticalEnv("A", seed=1, config=config, frame_skip=5, max_ticks=30)
    inner = make_random_policy(5)
    checked = {"actions": 0}

    def spy_policy(observation, action_mask):
        action = inner(observation, action_mask)
        assert action_mask[action]
        checked["actions"] += 1
        return action

    metrics = evaluate_episode(env, spy_policy, seed=1, policy_name="random")
    assert checked["actions"] == metrics.steps
    assert metrics.steps >= 1
    assert 1 <= metrics.ticks <= 30
    assert metrics.result in {"win", "draw", "loss", "truncated"}


# --- evaluate_policy / EvaluationReport --------------------------------------


def _idle_env(config, max_ticks=12):
    return TacticalEnv(
        "symmetric",
        seed=1,
        config=config,
        opponent_sources={},
        frame_skip=5,
        max_ticks=max_ticks,
    )


def test_evaluate_policy_is_deterministic_and_aggregates(config):
    env = _idle_env(config)
    first = evaluate_policy(env, hold_policy, seeds=[1, 2, 3], policy_name="hold")
    second = evaluate_policy(env, hold_policy, seeds=[1, 2, 3], policy_name="hold")
    assert isinstance(first, EvaluationReport)
    assert first.to_dict() == second.to_dict()
    assert first.count == 3
    assert first.wins == 0 and first.losses == 0 and first.draws == 0
    assert first.win_rate == 0.0
    assert first.draw_rate == 0.0
    assert first.loss_rate == 0.0
    assert first.truncation_rate == 1.0
    assert first.terminated_count == 0
    assert first.truncated_count == 3
    assert first.mean_reward == 0.0
    assert first.mean_reward_per_step == 0.0
    assert first.mean_reward_per_tick == 0.0
    assert first.mean_reward_breakdown == {
        "casualties": 0.0,
        "ammo": 0.0,
        "hold_progress": 0.0,
        "objective_progress": 0.0,
        "time": 0.0,
        "terminal": 0.0,
    }
    assert first.mean_steps == 3.0
    assert first.mean_ticks == 12.0
    assert first.min_ticks == 12 and first.max_ticks == 12
    assert first.mean_ticks_per_step == 4.0
    assert first.mean_own_casualties == 0.0
    assert first.mean_enemy_casualties == 0.0
    assert first.mean_own_ammo_spent == 0.0
    assert first.mean_enemy_ammo_spent == 0.0
    assert first.episodes_with_contact == 0
    assert first.contact_rate == 0.0
    assert first.mean_first_contact_tick is None
    assert first.max_contacts == 0
    assert first.early_break_counts == {"truncated": 3}
    assert first.mean_rejected_actions == 0.0
    assert first.mean_path_not_found == 0.0
    summary = first.summary()
    assert summary["scenario_id"] == "symmetric"
    assert summary["policy_name"] == "hold"
    assert summary["episodes"] == 3
    data = first.to_dict()
    assert len(data["episode_metrics"]) == 3
    assert data["episode_metrics"][0]["outcome"] == "DRAW"
    assert data["episode_metrics"][0]["result"] == "truncated"
    assert data["episode_metrics"][0]["termination_reason"] == "time_limit"
    assert data["episode_metrics"][0]["policy_name"] == "hold"
    json.dumps(data)
    assert "episode_metrics" not in first.to_dict(include_episodes=False)


def test_evaluate_policy_contact_and_casualty_aggregation(config):
    env = TacticalEnv("symmetric", seed=1, config=config, frame_skip=5, max_ticks=60)
    report = evaluate_policy(env, hold_policy, seeds=[1, 2], policy_name="hold")
    assert report.losses == 2
    assert report.loss_rate == 1.0
    assert report.mean_reward == pytest.approx(
        sum(ep.total_reward for ep in report.episodes) / 2
    )
    assert report.mean_reward < -1.0
    assert report.mean_own_casualties == pytest.approx(
        sum(ep.own_casualties for ep in report.episodes) / 2
    )
    assert report.mean_own_casualties > 0.0
    assert report.mean_enemy_ammo_spent > 100.0
    assert report.episodes_with_contact == 2
    assert report.contact_rate == 1.0
    assert report.mean_first_contact_tick is not None
    assert report.max_contacts == 1
    assert report.early_break_counts == {"done": 2, "new_contact": 2}
    mean_ticks = sum(ep.ticks for ep in report.episodes) / 2
    assert report.mean_ticks == pytest.approx(mean_ticks)
    assert report.mean_reward_per_tick == pytest.approx(report.mean_reward / mean_ticks)


def test_evaluation_report_mixes_results():
    def episode(result, outcome, reward, **extra):
        defaults = dict(
            seed=1,
            scenario_id="A",
            policy_name="test",
            steps=10,
            ticks=20,
            outcome=outcome,
            result=result,
            terminated=True,
            truncated=False,
            total_reward=reward,
            reward_casualties=0.0,
            reward_hold_progress=0.0,
            reward_time=0.0,
            reward_terminal=0.0,
            own_casualties=0,
            enemy_casualties=0,
            own_ammo_spent=0.0,
            enemy_ammo_spent=0.0,
            first_contact_tick=None,
            max_contacts=0,
        )
        defaults.update(extra)
        return EpisodeMetrics(**defaults)

    report = EvaluationReport(
        scenario_id="A",
        policy_name="test",
        episodes=(
            episode("win", Outcome.FRIENDLY_WIN, 1.0, reward_terminal=1.0),
            episode("draw", Outcome.DRAW, 0.0, steps=20, ticks=100),
            episode("loss", Outcome.ENEMY_WIN, -1.5, reward_terminal=-1.0, reward_casualties=-0.5),
        ),
    )
    assert report.count == 3
    assert (report.wins, report.draws, report.losses) == (1, 1, 1)
    assert report.win_rate == pytest.approx(1 / 3)
    assert report.mean_reward == pytest.approx(-0.5 / 3)
    assert report.mean_steps == pytest.approx(40 / 3)
    assert report.mean_ticks == pytest.approx(140 / 3)
    assert report.min_ticks == 20 and report.max_ticks == 100
    assert report.mean_own_casualties == 0.0


def test_evaluate_policy_rejects_empty_seeds(config):
    env = _idle_env(config)
    with pytest.raises(ValueError):
        evaluate_policy(env, hold_policy, seeds=[], policy_name="hold")
    with pytest.raises(ValueError):
        EvaluationReport("A", "hold", ())


def test_format_report_contains_key_metrics(config):
    env = _idle_env(config)
    report = evaluate_policy(env, hold_policy, seeds=[1], policy_name="hold")
    text = format_report(report)
    for token in (
        "Политика hold",
        "сценарий symmetric",
        "эпизодов 1",
        "Исходы:",
        "Награда:",
        "Шаги:",
        "Потери:",
        "Контакты:",
        "Early break:",
        "truncated=1",
    ):
        assert token in text


# --- границы и CLI ------------------------------------------------------------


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


def test_evaluation_and_rewards_do_not_import_rl_libraries():
    forbidden = {"gymnasium", "stable_baselines3", "torch", "ai"}
    for name in ("evaluation.py", "rewards.py"):
        modules = _imported_modules(ROOT / "environment" / name)
        roots = {module.split(".")[0] for module in modules}
        assert roots.isdisjoint(forbidden), f"{name}: {roots & forbidden}"
    # CLI evaluate.py тоже не импортирует gymnasium напрямую.
    cli_roots = {
        module.split(".")[0] for module in _imported_modules(ROOT / "evaluate.py")
    }
    assert "gymnasium" not in cli_roots
    assert "stable_baselines3" not in cli_roots
    assert "torch" not in cli_roots


def test_evaluate_cli_hold_and_json(tmp_path):
    out = tmp_path / "report.json"
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    result = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            "evaluate.py",
            "--scenario",
            "symmetric",
            "--policy",
            "hold",
            "--seeds",
            "2",
            "--max-ticks",
            "12",
            "--json",
            str(out),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
    )
    assert result.returncode == 0, result.stderr
    assert "Политика hold" in result.stdout
    assert "сценарий symmetric" in result.stdout
    assert "truncated=2" in result.stdout
    data = json.loads(out.read_text(encoding="utf-8"))
    assert isinstance(data, list) and len(data) == 1
    item = data[0]
    assert item["scenario_id"] == "symmetric"
    assert item["policy_name"] == "hold"
    assert item["episodes"] == 2
    assert item["draws"] == 0
    assert item["truncated"] == 2
    assert item["truncation_rate"] == 1.0
    assert len(item["episode_metrics"]) == 2
    assert item["early_break_counts"] == {"truncated": 2}
