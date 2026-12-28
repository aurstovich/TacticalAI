"""Сборка и прокрутка сценариев без графики.

Модуль намеренно вынесен из ai/: Director не должен знать о сценариях,
картах и конкретных начальных условиях. Здесь же находится единственная
точка, где политики связываются с миром для автономного прогона.
"""

from __future__ import annotations

from ai.director import Director, default_policies
from simulation.config import SimConfig
from simulation.scenarios import build_scenario
from simulation.world import StepResult, World


def run_scenario(
    scenario_id: str,
    seed: int | None = None,
    config: SimConfig | None = None,
    max_ticks: int | None = None,
    swap_sides: bool = False,
    friendly_size: int | None = None,
    enemy_size: int | None = None,
) -> tuple[World, Director, StepResult]:
    """Собрать сценарий и прокрутить его до конца без графики."""
    world = build_scenario(
        scenario_id,
        seed=seed,
        config=config,
        max_ticks=max_ticks,
        swap_sides=swap_sides,
        friendly_size=friendly_size,
        enemy_size=enemy_size,
    )
    director = Director(world, default_policies(world))
    result = director.run()
    return world, director, result
