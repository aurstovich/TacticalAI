"""Тесты сценариев: сборка, завершение, воспроизводимость, переопределения."""

from __future__ import annotations

import numpy as np
import pytest

from ai.director import Director, default_policies
from runner import run_scenario
from simulation.scenarios import SCENARIO_INFO, build_scenario, list_scenarios
from simulation.units import Side
from simulation.world import Outcome


def test_three_scenarios_registered():
    ids = [info.id for info in list_scenarios()]
    assert ids == ["A", "B", "C"]


def test_unknown_scenario_rejected(config):
    with pytest.raises(ValueError):
        build_scenario("Z", seed=1, config=config)


@pytest.mark.parametrize("scenario_id", ["A", "B", "C"])
def test_scenario_builds_with_two_squads(scenario_id, config):
    world = build_scenario(scenario_id, seed=3, config=config)
    assert len(world.squads) == 2
    sides = {squad.side for squad in world.squads.values()}
    assert sides == {Side.FRIENDLY, Side.ENEMY}
    for squad in world.squads.values():
        assert 8 <= squad.max_size <= 12


@pytest.mark.parametrize("scenario_id", ["A", "B", "C"])
def test_scenario_reaches_completion(scenario_id, config):
    world, director, result = run_scenario(scenario_id, seed=5, config=config)
    assert result.done
    assert result.outcome in set(Outcome)
    assert result.outcome is not Outcome.ONGOING
    assert 0 < result.tick <= world.max_ticks


@pytest.mark.parametrize("scenario_id", ["A", "B", "C"])
def test_scenario_is_reproducible(scenario_id, config):
    first_world, _, first = run_scenario(scenario_id, seed=13, config=config)
    second_world, _, second = run_scenario(scenario_id, seed=13, config=config)
    assert first.tick == second.tick
    assert first.outcome == second.outcome
    assert first_world.truth_state()["squads"] == second_world.truth_state()["squads"]


def test_sizes_override(config):
    world = build_scenario("A", seed=1, config=config, friendly_size=8, enemy_size=12)
    assert world.squads["blue-1"].max_size == 8
    assert world.squads["red-1"].max_size == 12


def test_max_ticks_override(config):
    world = build_scenario("A", seed=1, config=config, max_ticks=15)
    assert world.max_ticks == 15


def test_objective_scenarios_have_objectives(config):
    assert build_scenario("B", seed=1, config=config).objectives
    assert build_scenario("C", seed=1, config=config).objectives
    assert not build_scenario("A", seed=1, config=config).objectives


def test_swap_sides_swaps_roles(config):
    normal = build_scenario("A", seed=1, config=config)
    swapped = build_scenario("A", seed=1, config=config, swap_sides=True)
    assert normal.squads["blue-1"].side is Side.FRIENDLY
    assert swapped.squads["blue-1"].side is Side.ENEMY
    assert swapped.squads["red-1"].side is Side.FRIENDLY
    # Позиции при этом не меняются: меняются только роли.
    assert normal.squads["blue-1"].position.tolist() == swapped.squads["blue-1"].position.tolist()


def test_initial_orders_are_set(config):
    world = build_scenario("B", seed=1, config=config)
    for squad in world.squads.values():
        assert squad.current_order is not None
        assert squad.current_order.objective == world.objectives[0]


def test_world_rejects_step_after_completion(config):
    world, _, _ = run_scenario("A", seed=1, config=config)
    with pytest.raises(RuntimeError):
        world.step({})


def test_squad_counts_change_during_battle(config):
    """Численность отделений действительно меняется по ходу боя."""
    world, director, result = run_scenario("A", seed=7, config=config)
    total_losses = sum(squad.casualty_count for squad in world.squads.values())
    assert total_losses > 0


# --- регрессии на найденные дефекты --------------------------------------


def test_both_sides_get_different_orders(config):
    """Регрессия: обе стороны получали один и тот же приказ.

    Из-за этого одна сторона «обороняла» собственную позицию, стоя на месте,
    что давало ложную асимметрию в 60/35 в зеркальных прогонах.
    """
    for scenario_id in ("A", "symmetric"):
        world = build_scenario(scenario_id, seed=1, config=config)
        blue = world.squads["blue-1"]
        red = world.squads["red-1"]
        assert blue.current_order is not None
        assert red.current_order is not None
        assert blue.current_order.objective != red.current_order.objective, (
            f"{scenario_id}: обе стороны получили одинаковую цель приказа"
        )


def test_order_objective_is_enemy_start_not_own(config):
    """Приказ должен вести к противнику, а не на собственную позицию."""
    world = build_scenario("symmetric", seed=1, config=config)
    blue = world.squads["blue-1"]
    red = world.squads["red-1"]
    assert blue.distance_to(blue.current_order.objective) > blue.distance_to(red.position) - 1.0
    assert red.distance_to(red.current_order.objective) > red.distance_to(blue.position) - 1.0


def test_effective_strength_ignores_ammo(config):
    """Регрессия: БК входили в остаток силы и искажали исход боя.

    Победившее, но расстрелявшее патроны отделение считалось слабее
    разбитого противника, из-за чего «1 против 7» объявлялось поражением.
    """
    from simulation.units import Side, Squad

    squad = Squad.create("blue-1", Side.FRIENDLY, "синие", (10.0, 10.0), 10, config)
    full = squad.effective_strength(config)
    squad.ammo = 0.0
    assert squad.effective_strength(config) == pytest.approx(full)
    assert squad.firepower(config) == pytest.approx(0.0)


def test_routed_side_loses_the_scenario(config):
    """Регрессия: отступившая сторона не признавалась проигравшей.

    Из-за этого бой тянулся до лимита тиков при явном исходе.
    """
    from simulation.actions import Action
    from simulation.units import SquadState

    world = build_scenario("A", seed=1, config=config)
    blue = world.squads["blue-1"]
    red = world.squads["red-1"]
    # Приводим красных в состояние отступления, синих оставляем в строю.
    red.state = SquadState.ROUTED
    red.morale = 0.0
    result = world.step({})
    assert result.done
    assert result.outcome.name == "FRIENDLY_WIN"


def test_objective_victory_is_reachable(config):
    """Правило победы по удержанию точки работает детерминированно.

    Проверяется сама механика: отделение на неоспоримой точке накапливает
    прогресс и при достижении порога приносит победу своей стороне.
    """
    from simulation.units import Side

    world = build_scenario("B", seed=1, config=config)
    objective = world.objectives[0]
    blue = world.squads["blue-1"]
    red = world.squads["red-1"]

    # Красных уводим далеко, чтобы точка была неоспоримой.
    red.position = np.array([world.map.size - 3.0, world.map.size - 3.0])
    blue.position = np.array(objective)

    for _ in range(config.hold_ticks):
        if world.outcome is not Outcome.ONGOING:
            break
        world.step({})

    assert world.hold_progress[blue.id] >= config.hold_ticks or world.outcome is Outcome.FRIENDLY_WIN
    assert world.outcome is Outcome.FRIENDLY_WIN


def test_contested_objective_does_not_count_for_either_side(config):
    """Оспоренная точка не должна засчитываться ни одной стороне.

    Иначе исход решался бы порядком проверки сторон в коде, а не боем.
    """
    world = build_scenario("B", seed=1, config=config)
    objective = world.objectives[0]
    blue = world.squads["blue-1"]
    red = world.squads["red-1"]

    # Оба отделения стоят на точке в пределах радиуса удержания.
    blue.position = np.array(objective)
    red.position = np.array([objective[0] + 1.0, objective[1]])
    assert blue.distance_to(objective) <= config.hold_radius
    assert red.distance_to(objective) <= config.hold_radius

    for _ in range(config.hold_ticks + 5):
        if world.outcome is not Outcome.ONGOING:
            break
        world.step({})
        if world.outcome is not Outcome.ONGOING:
            break

    assert world.hold_progress[blue.id] == 0
    assert world.hold_progress[red.id] == 0


def test_fire_at_beyond_engage_range_is_rejected(config):
    """Регрессия: огонь вне дальности молча игнорировался."""
    from simulation.actions import Action

    world = build_scenario("A", seed=1, config=config)
    blue = world.squads["blue-1"]
    red = world.squads["red-1"]
    blue.position = [5.0, 25.0]
    red.position = [45.0, 25.0]
    world.step({})
    # Даём контакт напрямую, минуя обнаружение, чтобы проверить именно дальность.
    from simulation.detection import Contact
    import numpy as np

    blue.contacts["red-1"] = Contact(
        squad_id="red-1",
        position=np.array(red.position, dtype=float),
        last_seen_tick=world.tick,
        confidence=1.0,
        strength_estimate=10.0,
    )
    result = world.step({"blue-1": Action.fire_at("red-1")})
    assert "blue-1" in result.rejected_actions
    assert any("дальности" in error for error in result.rejected_actions["blue-1"])


def test_squad_with_distant_contact_advances_instead_of_freezing(config):
    """Регрессия: отделение застревало, видя контакт вне дальности.

    Политика выдавала SUPPRESS → FIRE_AT, мир отклонял выстрел по дальности,
    и отделение не двигалось и не стреляло — «мёртвая блокировка».
    """
    from ai.base import DecisionKind
    from ai.scripted import ScriptedCommander
    from simulation.detection import Contact
    import numpy as np

    world = build_scenario("A", seed=1, config=config)
    blue = world.squads["blue-1"]
    blue.position = [10.0, 25.0]
    blue.contacts["red-1"] = Contact(
        squad_id="red-1",
        position=np.array([10.0 + config.engage_range + 6.0, 25.0]),
        last_seen_tick=0,
        confidence=1.0,
        strength_estimate=10.0,
    )
    view = world.view_for("blue-1")
    decision = ScriptedCommander().decide(view, blue.current_order)
    assert decision.kind is DecisionKind.ADVANCE, (
        f"контакт вне дальности должен вести к сближению, получено {decision.kind.name}"
    )
