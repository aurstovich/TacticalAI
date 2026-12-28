"""Зеркальные прогоны: проверка симметрии сторон и стабильности механики.

Тесты помечены slow: это серии прогонов, а не мгновенные проверки.
Проверяется не «красивый баланс», а отсутствие структурной асимметрии:
одинаковые условия с переставленными ролями должны давать близкие исходы.
"""

from __future__ import annotations

from collections import Counter

import pytest

from runner import run_scenario
from simulation.scenarios import build_scenario

pytestmark = pytest.mark.slow

SEED_COUNT = 20


def _flip(label: str) -> str:
    if label == "победа синих":
        return "победа красных"
    if label == "победа красных":
        return "победа синих"
    return label


@pytest.mark.parametrize("scenario_id", ["A", "B", "C"])
def test_mirror_swap_sides_is_symmetric(scenario_id, config):
    """Перестановка сторон не должна менять исход при одинаковых условиях."""
    mismatches = 0
    for seed in range(1, SEED_COUNT + 1):
        _, _, normal = run_scenario(scenario_id, seed=seed, config=config)
        _, _, swapped = run_scenario(scenario_id, seed=seed, config=config, swap_sides=True)
        if normal.outcome.label != _flip(swapped.outcome.label):
            mismatches += 1
    # Полной симметрии при независимых бросках не бывает, но структурная
    # асимметрия проявилась бы почти на всех seed.
    assert mismatches <= SEED_COUNT * 0.35, (
        f"{scenario_id}: перестановка сторон меняет исход в {mismatches}/{SEED_COUNT}"
    )


def test_mirror_no_crashes_across_seeds(config):
    failures = 0
    for scenario_id in ("A", "B", "C"):
        for seed in range(1, SEED_COUNT + 1):
            try:
                world, _, result = run_scenario(scenario_id, seed=seed, config=config)
                assert result.done
                assert result.tick > 0
            except Exception:  # noqa: BLE001 — важно посчитать все сбои
                failures += 1
    assert failures == 0


def test_mirror_outcome_distribution_not_one_sided(config):
    """Ни одна сторона не должна побеждать почти всегда."""
    for scenario_id in ("A", "B", "C"):
        outcomes: Counter[str] = Counter()
        for seed in range(1, SEED_COUNT + 1):
            _, _, result = run_scenario(scenario_id, seed=seed, config=config)
            outcomes[result.outcome.label] += 1
        total = sum(outcomes.values())
        friendly = outcomes.get("победа синих", 0)
        enemy = outcomes.get("победа красных", 0)
        # Если сторона побеждает более чем в 85% решений, это структурная проблема.
        assert friendly <= total * 0.85, f"{scenario_id}: синие побеждают слишком часто {outcomes}"
        assert enemy <= total * 0.85, f"{scenario_id}: красные побеждают слишком часто {outcomes}"


def test_mirror_varied_initial_conditions(config):
    """Перестановка начальных условий: размеры отделений и роли сторон."""
    problems = 0
    combinations = ((8, 12), (12, 8), (10, 10), (9, 11))
    for seed in range(1, 11):
        for friendly_size, enemy_size in combinations:
            for swap in (False, True):
                try:
                    world, _, result = run_scenario(
                        "A",
                        seed=seed,
                        config=config,
                        max_ticks=150,
                        swap_sides=swap,
                        friendly_size=friendly_size,
                        enemy_size=enemy_size,
                    )
                    assert result.done
                    # Размеры действительно применены.
                    blue = world.squads["blue-1"]
                    red = world.squads["red-1"]
                    assert blue.max_size == friendly_size
                    assert red.max_size == enemy_size
                except Exception:  # noqa: BLE001
                    problems += 1
    assert problems == 0


def test_mirror_equal_sizes_are_balanced(config):
    """Одинаковые отделения на симметричной карте: исходы близки к равновесию."""
    outcomes: Counter[str] = Counter()
    for seed in range(1, SEED_COUNT + 1):
        _, _, result = run_scenario("symmetric", seed=seed, config=config)
        outcomes[result.outcome.label] += 1
    total = sum(outcomes.values())
    friendly_share = outcomes.get("победа синих", 0) / total
    enemy_share = outcomes.get("победа красных", 0) / total
    assert abs(friendly_share - enemy_share) <= 0.5, outcomes
