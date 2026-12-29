"""Тесты CP7: MaskablePPO-обучение, сохранение/загрузка, воспроизводимость, оценка."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

import pytest
import torch

pytest.importorskip("stable_baselines3")
pytest.importorskip("sb3_contrib")

from sb3_contrib import MaskablePPO  # noqa: E402

from environment.gym_env import TacticalEnv  # noqa: E402
from environment.training_env import (  # noqa: E402
    TRAINING_SEED_MAX,
    TRAINING_SEED_MIN,
)
from evaluate_ppo import (  # noqa: E402
    DEFAULT_SCENARIOS,
    DEFAULT_SIDES,
    evaluate_model_and_scripted,
    format_evaluation_table,
)
from simulation.config import SimConfig  # noqa: E402
from train import train_agent  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent

TINY_TRAIN = dict(
    timesteps=64,
    seed=7,
    checkpoint_freq=32,
    n_steps=32,
    batch_size=16,
    n_epochs=1,
    net_arch=(16, 16),
)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    base = tmp_path_factory.mktemp("cp7_model")
    summary = train_agent(
        run_name="tiny",
        models_dir=base / "models",
        logs_dir=base / "logs",
        **TINY_TRAIN,
    )
    return summary


# --- обучение и артефакты ----------------------------------------------------


def test_train_agent_saves_model_checkpoints_and_logs(trained):
    summary = trained
    assert summary["run_name"] == "tiny"
    assert summary["scenario_id"] == "C"
    assert summary["train_seed"] == 7
    assert summary["actual_timesteps"] == 64
    assert summary["hyperparameters"]["observation_version"] == 2
    assert summary["hyperparameters"]["frame_skip"] == 5
    assert summary["hyperparameters"]["max_ticks"] == 300

    model_path = pathlib.Path(summary["model_path"])
    assert model_path.name == "final_model.zip" and model_path.exists()
    assert "final_model.zip" in summary["checkpoints"] or any(
        name.startswith("checkpoint_") for name in summary["checkpoints"]
    )
    checkpoints = sorted(name for name in summary["checkpoints"] if "final_model" not in name)
    assert "checkpoint_32_steps.zip" in checkpoints
    assert "checkpoint_64_steps.zip" in checkpoints
    assert all((pathlib.Path(summary["checkpoint_dir"]) / name).exists() for name in checkpoints)

    logs = pathlib.Path(summary["logs_dir"])
    for filename in (
        "metrics.json",
        "monitor.csv",
        "seed_history.json",
        "training_summary.json",
    ):
        assert (logs / filename).exists(), filename
    metrics = json.loads((logs / "metrics.json").read_text(encoding="utf-8"))
    assert isinstance(metrics, list) and len(metrics) == 2  # 64 / n_steps(32)
    assert metrics[0]["timesteps"] == 32.0
    seeds = json.loads((logs / "seed_history.json").read_text(encoding="utf-8"))
    assert len(seeds) == summary["episodes"] >= 1
    assert all(TRAINING_SEED_MIN <= seed <= TRAINING_SEED_MAX for seed in seeds)
    assert 7 not in seeds  # seed обучения не используется как seed эпизода
    assert summary["seed_min"] == min(seeds) and summary["seed_max"] == max(seeds)


def test_model_save_load_and_deterministic_predictions(trained):
    model_path = trained["model_path"]
    model = MaskablePPO.load(model_path, device="cpu")
    twin = MaskablePPO.load(model_path, device="cpu")
    env = TacticalEnv(
        "A", seed=1, config=SimConfig.load(), opponent_sources={}
    )
    obs, _ = env.reset(seed=1)
    mask = env.action_masks()
    assert obs.shape == model.observation_space.shape == (352,)
    action_a, _ = model.predict(obs, action_masks=mask, deterministic=True)
    action_b, _ = model.predict(obs, action_masks=mask, deterministic=True)
    action_c, _ = twin.predict(obs, action_masks=mask, deterministic=True)
    assert int(action_a) == int(action_b) == int(action_c)
    assert mask[int(action_a)]
    assert 0 <= int(action_a) < 5008


def test_training_is_reproducible_for_same_seed(tmp_path):
    first = train_agent(
        run_name="repro",
        models_dir=tmp_path / "m1",
        logs_dir=tmp_path / "l1",
        **TINY_TRAIN,
    )
    second = train_agent(
        run_name="repro",
        models_dir=tmp_path / "m2",
        logs_dir=tmp_path / "l2",
        **TINY_TRAIN,
    )
    seeds_a = json.loads(
        pathlib.Path(first["seed_history_path"]).read_text(encoding="utf-8")
    )
    seeds_b = json.loads(
        pathlib.Path(second["seed_history_path"]).read_text(encoding="utf-8")
    )
    assert seeds_a == seeds_b and len(seeds_a) >= 1
    metrics_a = json.loads(
        pathlib.Path(first["metrics_path"]).read_text(encoding="utf-8")
    )
    metrics_b = json.loads(
        pathlib.Path(second["metrics_path"]).read_text(encoding="utf-8")
    )
    assert metrics_a == metrics_b
    model_a = MaskablePPO.load(first["model_path"], device="cpu")
    model_b = MaskablePPO.load(second["model_path"], device="cpu")
    params_a = list(model_a.policy.parameters())
    params_b = list(model_b.policy.parameters())
    assert len(params_a) == len(params_b) > 0
    for tensor_a, tensor_b in zip(params_a, params_b):
        assert torch.equal(tensor_a, tensor_b)


# --- оценка PPO и ScriptedActionSource --------------------------------------


def test_evaluate_model_and_scripted_both_sides_and_reproducible(trained):
    assert DEFAULT_SCENARIOS == ("A", "B", "C")
    assert DEFAULT_SIDES == ("blue-1", "red-1")
    kwargs = dict(
        model_path=trained["model_path"],
        scenarios=("symmetric",),
        seeds=range(1, 3),
        sides=("blue-1", "red-1"),
        max_ticks=30,
    )
    rows = evaluate_model_and_scripted(**kwargs)
    rows_repeat = evaluate_model_and_scripted(**kwargs)
    assert rows == rows_repeat
    assert len(rows) == 4  # 1 сценарий × 2 стороны × 2 политики
    assert {(row["scenario_id"], row["side"], row["policy"]) for row in rows} == {
        ("symmetric", "blue-1", "maskable_ppo"),
        ("symmetric", "blue-1", "scripted"),
        ("symmetric", "red-1", "maskable_ppo"),
        ("symmetric", "red-1", "scripted"),
    }
    required = {
        "wins", "draws", "losses", "truncated", "win_rate", "mean_reward",
        "mean_own_casualties", "mean_enemy_casualties", "mean_own_ammo_spent",
        "mean_enemy_ammo_spent", "mean_rejected_actions", "mean_path_not_found",
        "early_break_counts", "contact_rate", "episodes",
        "action_counts", "action_share", "fire_share", "move_share",
        "withdraw_share", "repeat_action_rate", "objective_reach_rate",
        "enemy_casualties_per_100_ammo", "truncation_rate",
    }
    for row in rows:
        assert required <= set(row)
        assert row["episodes"] == 2
        assert row["wins"] + row["draws"] + row["losses"] + row["truncated"] == 2
        assert row["win_rate"] == pytest.approx(row["wins"] / 2)
        assert row["mean_ticks"] <= 30.0
    json.dumps(rows)
    table = format_evaluation_table(rows)
    assert "maskable_ppo" in table and "scripted" in table
    assert "Сцен" in table and "blue-1" in table and "red-1" in table

    with pytest.raises(ValueError):
        evaluate_model_and_scripted(
            model_path=trained["model_path"],
            scenarios=("symmetric",),
            seeds=[TRAINING_SEED_MIN],
            sides=("blue-1",),
            include_scripted=False,
        )
    with pytest.raises(ValueError):
        evaluate_model_and_scripted(
            model_path=trained["model_path"],
            scenarios=("symmetric",),
            seeds=[-1],
            sides=("blue-1",),
            include_scripted=False,
        )


def test_evaluate_ppo_cli_writes_json(trained, tmp_path):
    out = tmp_path / "eval.json"
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    result = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            "evaluate_ppo.py",
            "--model",
            trained["model_path"],
            "--scenarios",
            "symmetric",
            "--seeds",
            "1",
            "--max-ticks",
            "20",
            "--json",
            str(out),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr
    assert "maskable_ppo" in result.stdout
    assert "scripted" in result.stdout
    rows = json.loads(out.read_text(encoding="utf-8"))
    assert len(rows) == 4
    assert {row["policy"] for row in rows} == {"maskable_ppo", "scripted"}
    assert {row["side"] for row in rows} == {"blue-1", "red-1"}
