"""CLI оценки встроенных политик на TacticalEnv (CP3).

Примеры:
    .\\.venv\\Scripts\\python.exe evaluate.py --policy hold --seeds 10
    .\\.venv\\Scripts\\python.exe evaluate.py --scenario A --policy random --seeds 10 --json report.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from environment.evaluation import (
    evaluate_policy,
    format_report,
    hold_policy,
    make_random_policy,
)
from environment.gym_env import TacticalEnv
from simulation.config import SimConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Tactical AI — оценка политик на TacticalEnv (CP3)"
    )
    parser.add_argument(
        "--scenario",
        default=None,
        choices=["A", "B", "C", "symmetric"],
        help="сценарий; по умолчанию все три: A, B, C",
    )
    parser.add_argument(
        "--policy",
        default="hold",
        choices=["hold", "random"],
        help="встроенная политика для оценки (по умолчанию hold)",
    )
    parser.add_argument("--seeds", type=int, default=10, help="число seed подряд")
    parser.add_argument("--seed-start", type=int, default=1)
    parser.add_argument(
        "--policy-seed",
        type=int,
        default=0,
        help="seed случайной политики (для --policy random)",
    )
    parser.add_argument("--config", default=None, help="путь к JSON-конфигурации")
    parser.add_argument(
        "--frame-skip",
        type=int,
        default=None,
        help="длина кадра (по умолчанию decision_interval из конфигурации)",
    )
    parser.add_argument("--max-ticks", type=int, default=None, help="лимит тиков эпизода")
    parser.add_argument(
        "--json",
        default=None,
        metavar="PATH",
        help="сохранить отчёты (сводка + эпизоды) в JSON",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.seeds < 1:
        parser.error("--seeds должен быть >= 1")
    config = SimConfig.load(args.config) if args.config else SimConfig.load()
    scenarios = [args.scenario] if args.scenario else ["A", "B", "C"]
    seeds = range(args.seed_start, args.seed_start + args.seeds)
    reports: list[dict] = []
    for scenario_id in scenarios:
        env = TacticalEnv(
            scenario_id,
            seed=args.seed_start,
            config=config,
            frame_skip=args.frame_skip,
            max_ticks=args.max_ticks,
        )
        if args.policy == "hold":
            policy = hold_policy
        else:
            policy = make_random_policy(args.policy_seed)
        report = evaluate_policy(env, policy, seeds=seeds, policy_name=args.policy)
        print(format_report(report))
        print()
        reports.append(report.to_dict(include_episodes=True))
    if args.json:
        Path(args.json).write_text(
            json.dumps(reports, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
