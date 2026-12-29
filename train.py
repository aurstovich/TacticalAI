"""Обучение MaskablePPO на TacticalEnv (CP7).

Установка RL-зависимостей (CPU-only):
    .\\.venv\\Scripts\\python.exe -m pip install -r requirements-rl.txt

Примеры:
    # smoke test (50 000 шагов, сценарий C):
    .\\.venv\\Scripts\\python.exe train.py --timesteps 50000 --seed 42 --run-name smoke_50000

    # основной эксперимент (200 000–500 000 шагов):
    .\\.venv\\Scripts\\python.exe train.py --timesteps 300000 --seed 42 --run-name main_300000

Артефакты:
    models/<run_name>/checkpoints/*.zip   — контрольные точки (CheckpointCallback)
    models/<run_name>/final_model.zip     — итоговая модель
    logs/<run_name>/metrics.json          — метрики по rollout'ам
    logs/<run_name>/monitor.csv           — статистика эпизодов (SB3 Monitor)
    logs/<run_name>/training_summary.json — конфигурация, итоги, число эпизодов
    logs/<run_name>/seed_history.json     — все seed эпизодов обучения (>= 1_000_000)

Воспроизводимый поток seed (CP7): обучение идёт на сценарии C (новая
процедурная карта на каждый эпизод) через `SeedStreamWrapper`: автоматические
`reset()` SB3 получают следующий seed из детерминированного потока
`numpy.random.default_rng(seed)`. Семантика CP5 (`World.reset(None)` хранит
текущий seed) не меняется.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from environment.gym_env import TacticalEnv
from environment.training_env import SeedStreamWrapper
from simulation.config import SimConfig

DEFAULT_RUN_NAME = "maskable_ppo_C_seed{seed}"


class TrainingMetricsCallback(BaseCallback):
    """Копит числовые метрики логгера SB3 по rollout'ам в JSON."""

    def __init__(self, log_path: Path) -> None:
        super().__init__()
        self.log_path = Path(log_path)
        self.records: list[dict[str, float]] = []

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        values: dict[str, float] = {"timesteps": float(self.num_timesteps)}
        for key, value in self.model.logger.name_to_value.items():
            if isinstance(value, (int, float, np.integer, np.floating)):
                values[key] = float(value)
        self.records.append(values)

    def _on_training_end(self) -> None:
        self.log_path.write_text(
            json.dumps(self.records, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def train_agent(
    *,
    timesteps: int = 50_000,
    scenario_id: str = "C",
    seed: int = 42,
    config: SimConfig | None = None,
    frame_skip: int | None = None,
    max_ticks: int | None = None,
    run_name: str | None = None,
    models_dir: str | Path = "models",
    logs_dir: str | Path = "logs",
    checkpoint_freq: int = 10_000,
    n_steps: int = 512,
    batch_size: int = 256,
    n_epochs: int = 4,
    learning_rate: float = 3e-4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    net_arch: tuple[int, int] = (128, 128),
    device: str = "cpu",
    verbose: int = 0,
) -> dict:
    """Обучить MaskablePPO и сохранить модель/чекпоинты/логи; вернуть сводку."""
    if int(timesteps) < 1:
        raise ValueError("timesteps должен быть >= 1")
    if int(checkpoint_freq) < 0:
        raise ValueError("checkpoint_freq должен быть >= 0")
    seed = int(seed)
    name = run_name or DEFAULT_RUN_NAME.format(seed=seed)
    model_dir = Path(models_dir) / name
    log_dir = Path(logs_dir) / name
    checkpoint_dir = model_dir / "checkpoints"
    model_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # Детерминизм CPU-обучения: один поток и фиксированные seed.
    torch.set_num_threads(1)
    _seed_everything(seed)

    sim_config = config if config is not None else SimConfig.load()
    env = TacticalEnv(
        scenario_id,
        seed=seed,
        config=sim_config,
        frame_skip=frame_skip,
        max_ticks=max_ticks,
    )
    stream_env = SeedStreamWrapper(env, seed=seed)
    monitored_env = Monitor(
        stream_env,
        filename=str(log_dir / "monitor.csv"),
    )

    model = MaskablePPO(
        "MlpPolicy",
        monitored_env,
        learning_rate=float(learning_rate),
        n_steps=int(n_steps),
        batch_size=int(batch_size),
        n_epochs=int(n_epochs),
        gamma=float(gamma),
        gae_lambda=float(gae_lambda),
        policy_kwargs={
            "net_arch": {"pi": list(net_arch), "vf": list(net_arch)},
        },
        seed=seed,
        device=device,
        verbose=verbose,
    )

    metrics_callback = TrainingMetricsCallback(log_dir / "metrics.json")
    callbacks: list[BaseCallback] = [metrics_callback]
    if checkpoint_freq > 0:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        callbacks.append(
            CheckpointCallback(
                save_freq=int(checkpoint_freq),
                save_path=str(checkpoint_dir),
                name_prefix="checkpoint",
                verbose=0,
            )
        )

    started = time.perf_counter()
    model.learn(
        total_timesteps=int(timesteps),
        callback=callbacks,
        progress_bar=False,
    )
    elapsed = time.perf_counter() - started

    model.save(str(model_dir / "final_model"))
    final_model = model_dir / "final_model.zip"
    if not final_model.exists():
        raise RuntimeError(f"модель не сохранена: {final_model}")

    seed_history = list(stream_env.seed_history)
    (log_dir / "seed_history.json").write_text(
        json.dumps(seed_history, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary = {
        "run_name": name,
        "scenario_id": scenario_id,
        "train_seed": seed,
        "timesteps": int(timesteps),
        "actual_timesteps": int(model.num_timesteps),
        "episodes": len(seed_history),
        "seed_min": min(seed_history) if seed_history else None,
        "seed_max": max(seed_history) if seed_history else None,
        "elapsed_seconds": round(elapsed, 2),
        "fps": round(int(timesteps) / elapsed, 1) if elapsed > 0 else None,
        "model_path": str(final_model),
        "checkpoint_dir": str(checkpoint_dir) if checkpoint_freq > 0 else None,
        "checkpoints": sorted(path.name for path in checkpoint_dir.glob("*.zip"))
        if checkpoint_freq > 0
        else [],
        "logs_dir": str(log_dir),
        "metrics_path": str(log_dir / "metrics.json"),
        "seed_history_path": str(log_dir / "seed_history.json"),
        "hyperparameters": {
            "n_steps": int(n_steps),
            "batch_size": int(batch_size),
            "n_epochs": int(n_epochs),
            "learning_rate": float(learning_rate),
            "gamma": float(gamma),
            "gae_lambda": float(gae_lambda),
            "net_arch": list(net_arch),
            "frame_skip": env.frame_skip,
            "observation_version": env.observation_version,
            "max_ticks": env.world.max_ticks,
            "device": device,
        },
    }
    (log_dir / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    monitored_env.close()
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Tactical AI — обучение MaskablePPO на TacticalEnv (CP7)"
    )
    parser.add_argument("--timesteps", type=int, default=50_000)
    parser.add_argument("--scenario", default="C", choices=["A", "B", "C", "symmetric"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", default=None, help="путь к JSON-конфигурации")
    parser.add_argument("--frame-skip", type=int, default=None)
    parser.add_argument("--max-ticks", type=int, default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--logs-dir", default="logs")
    parser.add_argument("--checkpoint-freq", type=int, default=10_000)
    parser.add_argument("--n-steps", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-epochs", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--net-arch", type=int, nargs=2, default=[128, 128])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--verbose", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = SimConfig.load(args.config) if args.config else SimConfig.load()
    summary = train_agent(
        timesteps=args.timesteps,
        scenario_id=args.scenario,
        seed=args.seed,
        config=config,
        frame_skip=args.frame_skip,
        max_ticks=args.max_ticks,
        run_name=args.run_name,
        models_dir=args.models_dir,
        logs_dir=args.logs_dir,
        checkpoint_freq=args.checkpoint_freq,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        net_arch=tuple(args.net_arch),
        device=args.device,
        verbose=args.verbose,
    )
    print(f"Обучение завершено: {summary['run_name']}")
    print(
        f"  шагов: {summary['actual_timesteps']}, эпизодов: {summary['episodes']}, "
        f"время: {summary['elapsed_seconds']} с ({summary['fps']} шаг/с)"
    )
    print(f"  модель: {summary['model_path']}")
    print(f"  чекпоинты: {summary['checkpoint_dir']} ({len(summary['checkpoints'])})")
    print(f"  логи: {summary['logs_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
