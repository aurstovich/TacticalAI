"""Оценка обученной MaskablePPO и сравнение с ScriptedActionSource (CP7).

Примеры:
    .\\.venv\\Scripts\\python.exe evaluate_ppo.py --model models/main_300000/final_model.zip
    .\\.venv\\Scripts\\python.exe evaluate_ppo.py --model models/smoke_50000/final_model.zip --scenarios A B C --seeds 10 --json logs/eval_smoke.json

Политика PPO оценивается на A/B/C на seed 1..N (N < 1_000_000 — диапазон
не пересекается с seed обучения из SeedStreamWrapper), для обеих сторон
(blue-1 и red-1). Скриптовый baseline оценивается тем же харнессом через
ScriptedActionSource и env.step_action на тех же seed/картах.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sb3_contrib import MaskablePPO

from environment.action_source import ScriptedActionSource
from environment.evaluation import evaluate_policy, evaluate_source_policy
from environment.gym_env import TacticalEnv
from environment.training_env import TRAINING_SEED_MIN
from simulation.config import SimConfig

DEFAULT_SIDES = ("blue-1", "red-1")
DEFAULT_SCENARIOS = ("A", "B", "C")


def make_model_policy(model: MaskablePPO):
    """Обернуть модель SB3 в политику харнесса: (obs, mask) -> index."""

    def policy(observation, action_mask) -> int:
        action, _ = model.predict(
            observation,
            action_masks=action_mask,
            deterministic=True,
        )
        return int(action)

    return policy


def _summary_row(scenario_id: str, side: str, policy: str, report) -> dict:
    row = report.to_dict(include_episodes=False)
    row["scenario_id"] = scenario_id
    row["side"] = side
    row["policy"] = policy
    return row


def evaluate_model_and_scripted(
    *,
    model_path: str | Path,
    scenarios=DEFAULT_SCENARIOS,
    seeds=range(1, 11),
    sides=DEFAULT_SIDES,
    config: SimConfig | None = None,
    frame_skip: int | None = None,
    max_ticks: int | None = None,
    include_scripted: bool = True,
) -> list[dict]:
    """Оценить модель и (опционально) ScriptedActionSource; вернуть строки-сводки."""
    seed_list = [int(seed) for seed in seeds]
    if not seed_list:
        raise ValueError("seeds не должен быть пустым")
    if min(seed_list) < 0:
        raise ValueError("seed оценки должен быть >= 0")
    if max(seed_list) >= TRAINING_SEED_MIN:
        raise ValueError(
            f"seed оценки должен быть < {TRAINING_SEED_MIN}, иначе возможен "
            "пересечение с seed обучения (SeedStreamWrapper)"
        )
    side_list = list(sides)
    scenario_list = list(scenarios)
    cfg = config if config is not None else SimConfig.load()
    model = MaskablePPO.load(str(model_path), device="cpu")
    model_policy = make_model_policy(model)

    rows: list[dict] = []
    for scenario_id in scenario_list:
        for side in side_list:
            env = TacticalEnv(
                scenario_id,
                seed=seed_list[0],
                config=cfg,
                squad_id=side,
                frame_skip=frame_skip,
                max_ticks=max_ticks,
            )
            ppo_report = evaluate_policy(
                env,
                model_policy,
                seeds=seed_list,
                policy_name="maskable_ppo",
            )
            rows.append(_summary_row(scenario_id, side, "maskable_ppo", ppo_report))

            if include_scripted:
                scripted_env = TacticalEnv(
                    scenario_id,
                    seed=seed_list[0],
                    config=cfg,
                    squad_id=side,
                    frame_skip=frame_skip,
                    max_ticks=max_ticks,
                )
                source = ScriptedActionSource()
                scripted_report = evaluate_source_policy(
                    scripted_env,
                    source,
                    seeds=seed_list,
                    policy_name="scripted",
                )
                rows.append(_summary_row(scenario_id, side, "scripted", scripted_report))
    return rows


def format_evaluation_table(rows: list[dict]) -> str:
    """Компактная текстовая таблица сравнения PPO и scripted."""
    header = (
        f"{'Сцен':4} {'Сторона':7} {'Политика':12} {'W/D/L':9} {'trunc':5} "
        f"{'win%':6} {'reward':8} {'ticks':7} {'свои':5} {'враг':5} "
        f"{'БКсвои':7} {'БКвраг':7} {'rej':5} {'nopath':6} {'конт%':6}"
    )
    lines = [header, "-" * len(header)]
    for row in rows:
        wdl = f"{row['wins']}/{row['draws']}/{row['losses']}"
        lines.append(
            f"{row['scenario_id']:4} {row['side']:7} {row['policy']:12} "
            f"{wdl:9} {row['truncated']:5d} "
            f"{100.0 * row['win_rate']:6.1f} {row['mean_reward']:8.3f} "
            f"{row['mean_ticks']:7.1f} {row['mean_own_casualties']:5.2f} "
            f"{row['mean_enemy_casualties']:5.2f} "
            f"{row['mean_own_ammo_spent']:7.1f} {row['mean_enemy_ammo_spent']:7.1f} "
            f"{row['mean_rejected_actions']:5.2f} {row['mean_path_not_found']:6.2f} "
            f"{100.0 * row['contact_rate']:6.1f}"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Tactical AI — оценка MaskablePPO и сравнение со ScriptedActionSource (CP7)"
    )
    parser.add_argument("--model", required=True, help="путь к .zip модели MaskablePPO")
    parser.add_argument(
        "--scenarios", nargs="+", default=list(DEFAULT_SCENARIOS),
        choices=["A", "B", "C", "symmetric"],
    )
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--seed-start", type=int, default=1)
    parser.add_argument(
        "--sides", nargs="+", default=list(DEFAULT_SIDES),
        choices=["blue-1", "red-1"],
    )
    parser.add_argument("--config", default=None)
    parser.add_argument("--frame-skip", type=int, default=None)
    parser.add_argument("--max-ticks", type=int, default=None)
    parser.add_argument("--skip-scripted", action="store_true")
    parser.add_argument("--json", default=None, metavar="PATH")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.seeds < 1:
        parser.error("--seeds должен быть >= 1")
    if args.seed_start < 0:
        parser.error("--seed-start должен быть >= 0")
    seeds = range(args.seed_start, args.seed_start + args.seeds)
    if max(seeds) >= TRAINING_SEED_MIN:
        parser.error(
            f"--seed-start + --seeds должны быть < {TRAINING_SEED_MIN} "
            "(диапазон seed обучения), чтобы не пересекаться с обучением"
        )
    config = SimConfig.load(args.config) if args.config else SimConfig.load()
    rows = evaluate_model_and_scripted(
        model_path=args.model,
        scenarios=args.scenarios,
        seeds=seeds,
        sides=args.sides,
        config=config,
        frame_skip=args.frame_skip,
        max_ticks=args.max_ticks,
        include_scripted=not args.skip_scripted,
    )
    print(format_evaluation_table(rows))
    if args.json:
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(rows, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\nJSON: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
