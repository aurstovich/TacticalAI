"""CLI TacticalAI: графическая и безоконная симуляция, зеркальные прогоны.

pygame импортируется только в GUI-ветке, поэтому headless-режим работает
на машине без дисплея.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter

from runner import run_scenario
from simulation.config import SimConfig
from simulation.scenarios import list_scenarios


def cmd_list() -> int:
    print("Доступные сценарии:")
    for info in list_scenarios():
        print(f"  {info.id}: {info.title} — {info.description}")
    print("  symmetric: симметричная открытая карта (для зеркальных прогонов)")
    return 0


def cmd_headless(args) -> int:
    config = SimConfig.load(args.config) if args.config else SimConfig.load()
    world, director, result = run_scenario(
        args.scenario,
        seed=args.seed,
        config=config,
        max_ticks=args.max_ticks,
    )
    print(f"Сценарий {args.scenario} ({world.scenario_title}), seed={args.seed}")
    print(f"Итог: {result.outcome.label} на тике {result.tick} из {world.max_ticks}")
    for squad in world.squads.values():
        print(
            f"  {squad.name}: сила {squad.strength}/{squad.max_size}, "
            f"потери {squad.casualty_count} (ранен {squad.wounded_count}, убит {squad.killed_count}), "
            f"БК {squad.ammo:.0f}, мораль {squad.morale:.2f}, "
            f"усталость {squad.fatigue:.2f}, состояние {squad.state.name}"
        )
    if args.verbose:
        summary = director.summary()
        print("Управление:")
        for squad_id, data in summary["squads"].items():
            print(
                f"  {squad_id}: решений {data['decisions']}, "
                f"внеплановых пересмотров {data['forced_revisions']}, "
                f"последнее {data['last_decision']} ({data['last_reason']})"
            )
        if result.events:
            print("Последние события:")
            for event in result.events[-10:]:
                print(f"  {event}")
    return 0 if result.done else 1


def cmd_mirror(args) -> int:
    """Зеркальные прогоны: распределение исходов и проверка симметрии сторон.

    Считаются две независимые вещи:
      * распределение исходов обычных прогонов (баланс сторон);
      * согласованность с перестановкой ролей: прогон с swap_sides должен
        давать зеркальный исход, иначе в коде есть структурная асимметрия.
    """
    config = SimConfig.load(args.config) if args.config else SimConfig.load()
    scenarios = [args.scenario] if args.scenario else ["A", "B", "C"]
    seeds = range(args.seed_start, args.seed_start + args.seeds)
    failures = 0
    total = 0
    symmetric_failures = 0

    for scenario_id in scenarios:
        outcomes: Counter[str] = Counter()
        ticks: list[int] = []
        mismatches = 0
        for seed in seeds:
            try:
                world, director, result = run_scenario(
                    scenario_id,
                    seed=seed,
                    config=config,
                    max_ticks=args.max_ticks,
                )
                mirrored, _, mirrored_result = run_scenario(
                    scenario_id,
                    seed=seed,
                    config=config,
                    max_ticks=args.max_ticks,
                    swap_sides=True,
                )
            except Exception as error:  # noqa: BLE001 — отчёт о сбое важнее падения
                failures += 1
                print(f"  ОШИБКА {scenario_id} seed={seed}: {error}")
                continue
            total += 1
            ticks.append(result.tick)
            outcomes[result.outcome.label] += 1

            # Перестановка ролей обязана давать зеркальный исход.
            flipped = _flip_label(mirrored_result.outcome.label)
            if flipped != result.outcome.label:
                mismatches += 1
                symmetric_failures += 1

        runs = sum(outcomes.values())
        print(f"\nСценарий {scenario_id}: прогонов {runs} (seed {args.seed_start}..{args.seed_start + args.seeds - 1})")
        for label, count in sorted(outcomes.items()):
            share = 100.0 * count / max(runs, 1)
            print(f"  {label}: {count} ({share:.1f}%)")
        if ticks:
            print(f"  средний тик завершения: {sum(ticks) / len(ticks):.1f}")
        verdict = "симметрично" if mismatches == 0 else f"расхождений {mismatches}"
        print(f"  перестановка сторон: {verdict}")

    print(f"\nВсего прогонов: {total}, ошибок: {failures}")
    print(f"Расхождений при перестановке сторон: {symmetric_failures}")
    return 0 if failures == 0 and symmetric_failures == 0 else 1


def _flip_label(label: str) -> str:
    """Зеркальный исход для переставленных ролей сторон."""
    if label == "победа синих":
        return "победа красных"
    if label == "победа красных":
        return "победа синих"
    return label


def cmd_gui(args) -> int:
    from visualization.interface import run_gui

    config = SimConfig.load(args.config) if args.config else SimConfig.load()
    run_gui(
        scenario_id=args.scenario,
        seed=args.seed,
        speed_index=args.speed,
        config=config,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Tactical AI — Phase 1")
    parser.add_argument(
        "--scenario",
        default=None,
        choices=["A", "B", "C", "symmetric"],
        help="сценарий; по умолчанию A для запуска, все три для --mirror",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--config", default=None, help="путь к JSON-конфигурации")
    parser.add_argument("--speed", type=int, default=0, choices=[0, 1, 2], help="0=x1, 1=x2, 2=x4")
    parser.add_argument("--headless", action="store_true", help="без окна")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--max-ticks", type=int, default=None)
    parser.add_argument("--list-scenarios", action="store_true")
    parser.add_argument("--mirror", action="store_true", help="серия зеркальных прогонов")
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--seed-start", type=int, default=1)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.list_scenarios:
        return cmd_list()
    if args.mirror:
        return cmd_mirror(args)
    # Одиночный запуск: по умолчанию сценарий A.
    if args.scenario is None:
        args.scenario = "A"
    if args.headless:
        return cmd_headless(args)
    return cmd_gui(args)


if __name__ == "__main__":
    sys.exit(main())
