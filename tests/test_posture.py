"""Тесты ролей изготовок (CP4.5): скорость, скрытность, достижимость, PRONE-манёвр."""

from __future__ import annotations

import numpy as np
import pytest

from environment.action_space import decode_index
from simulation import combat
from simulation.actions import Action, Posture
from simulation.detection import can_detect, detection_range, update_contacts
from simulation.map import GameMap
from simulation.pathfinding import find_path
from simulation.scenarios import build_scenario
from simulation.terrain import TerrainType, properties
from simulation.units import Side, Squad
from simulation.world import Outcome

SYMMETRIC_TARGET = (6.0, 45.0)  # 20 клеток вниз от старта blue-1 на карте 50×50
POSTURE_BASE_50 = 1 + 50 * 50   # 2501


# --- коэффициенты и скорость -----------------------------------------------


def test_default_posture_coefficients(config):
    assert config.posture_speed_moving == 1.0
    assert config.posture_speed_defensive == 0.7
    assert config.posture_speed_prone == 0.25
    assert config.posture_concealment_defensive == 0.0
    assert config.posture_concealment_prone == 0.3


def _travel(world, posture, ticks=8):
    squad = world.squads["blue-1"]
    start = squad.position.copy()
    world.step({"blue-1": Action.set_posture(posture)})
    world.step({"blue-1": Action.move_to(SYMMETRIC_TARGET)})
    for _ in range(ticks):
        world.step({})
    return float(squad.distance_to(start))


def test_speed_order_and_ratios(config):
    distances = {}
    for posture in (Posture.MOVING, Posture.DEFENSIVE, Posture.PRONE):
        world = build_scenario("symmetric", seed=1, config=config)
        distances[posture] = _travel(world, posture)
    moving = distances[Posture.MOVING]
    defensive = distances[Posture.DEFENSIVE]
    prone = distances[Posture.PRONE]
    assert moving > defensive > prone > 0.0
    assert defensive / moving == pytest.approx(config.posture_speed_defensive, abs=0.02)
    assert prone / moving == pytest.approx(config.posture_speed_prone, abs=0.015)
    # PRONE медленнее MOVING не менее чем в 2 раза.
    assert moving / prone >= 2.0
    assert defensive / prone >= 2.0


def test_move_to_preserves_prone_posture(config):
    world = build_scenario("symmetric", seed=1, config=config)
    blue = world.squads["blue-1"]
    world.step({"blue-1": Action.set_posture(Posture.PRONE)})
    start = blue.position.copy()
    world.step({"blue-1": Action.move_to(SYMMETRIC_TARGET)})
    assert blue.posture is Posture.PRONE
    for _ in range(4):
        world.step({})
    assert blue.posture is Posture.PRONE
    traveled = blue.distance_to(start)
    # Пять тиков хода ползком при скорости 0.25 (~0.3 клетки/тик).
    assert 0.5 < traveled < 2.0


# --- скрытность -------------------------------------------------------------


def test_detection_range_depends_on_target_posture(config):
    game_map = GameMap.filled(config.map_size)
    open_range = {
        posture: detection_range(game_map, (5, 15), (12, 15), config, target_posture=posture)
        for posture in Posture
    }
    assert open_range[Posture.MOVING] == pytest.approx(config.vision_range)
    assert open_range[Posture.DEFENSIVE] == pytest.approx(
        config.vision_range * (1.0 - config.posture_concealment_defensive)
    )
    assert open_range[Posture.PRONE] == pytest.approx(
        config.vision_range * (1.0 - config.posture_concealment_prone)
    )
    assert open_range[Posture.MOVING] == pytest.approx(open_range[Posture.DEFENSIVE])
    assert open_range[Posture.MOVING] > open_range[Posture.PRONE]

    forest_map = GameMap.filled(config.map_size)
    forest_map.set_terrain((12, 15), TerrainType.FOREST)
    forest_concealment = properties(TerrainType.FOREST).concealment
    forest_range = {
        posture: detection_range(forest_map, (5, 15), (12, 15), config, target_posture=posture)
        for posture in Posture
    }
    assert forest_range[Posture.MOVING] == pytest.approx(
        open_range[Posture.MOVING] * (1.0 - forest_concealment)
    )
    assert forest_range[Posture.PRONE] == pytest.approx(
        open_range[Posture.PRONE] * (1.0 - forest_concealment)
    )
    assert forest_range[Posture.MOVING] == pytest.approx(forest_range[Posture.DEFENSIVE])
    assert forest_range[Posture.MOVING] > forest_range[Posture.PRONE]


def _contacts_after_update(config, game_map, red_pos, posture):
    blue = Squad.create("blue-1", Side.FRIENDLY, "синие", (5.0, 15.0), 10, config)
    red = Squad.create("red-1", Side.ENEMY, "красные", red_pos, 10, config)
    red.posture = posture
    first_seen = update_contacts(
        blue, [blue, red], game_map, config, tick=1, rng=np.random.default_rng(1)
    )
    return first_seen, blue.contacts


def test_update_contacts_uses_target_posture_in_open_field(config):
    game_map = GameMap.filled(config.map_size)
    # 13 клеток: MOVING/DEFENSIVE видны (16), PRONE скрыт (11.2).
    seen_moving, _ = _contacts_after_update(config, game_map, (18.0, 15.0), Posture.MOVING)
    seen_defensive, _ = _contacts_after_update(config, game_map, (18.0, 15.0), Posture.DEFENSIVE)
    seen_prone, contacts_prone = _contacts_after_update(config, game_map, (18.0, 15.0), Posture.PRONE)
    assert seen_moving == ["red-1"]
    assert seen_defensive == ["red-1"]
    assert seen_prone == []
    assert contacts_prone == {}


def test_update_contacts_uses_target_posture_in_forest(config):
    forest_map = GameMap.filled(config.map_size)
    forest_map.set_terrain((12, 15), TerrainType.FOREST)
    # 7 клеток в лесу: MOVING виден (8.8), PRONE скрыт (6.16).
    seen_moving, _ = _contacts_after_update(config, forest_map, (12.0, 15.0), Posture.MOVING)
    seen_prone, contacts_prone = _contacts_after_update(
        config, forest_map, (12.0, 15.0), Posture.PRONE
    )
    assert seen_moving == ["red-1"]
    assert seen_prone == []
    assert contacts_prone == {}
    # В открытом поле на той же дистанции PRONE виден.
    assert can_detect(
        GameMap.filled(config.map_size), (5, 15), (12, 15), config,
        target_posture=Posture.PRONE,
    )
    # В лесу PRONE обнаруживается только вблизи.
    assert not can_detect(
        forest_map, (5, 15), (12, 15), config, target_posture=Posture.PRONE
    )


def test_defense_bonus_unchanged(config):
    game_map = GameMap.filled(config.map_size)
    blue = Squad.create("blue-1", Side.FRIENDLY, "синие", (10.0, 10.0), 10, config)
    red = Squad.create("red-1", Side.ENEMY, "красные", (14.0, 10.0), 10, config)

    bonuses = {}
    losses = {}
    for posture in (Posture.MOVING, Posture.DEFENSIVE, Posture.PRONE):
        red.posture = posture
        bonuses[posture] = combat.defense_bonus(red)
        losses[posture] = combat.expected_losses(blue, red, game_map, config)

    assert bonuses == {
        Posture.MOVING: 0.0,
        Posture.DEFENSIVE: 1.0,
        Posture.PRONE: 0.7,
    }
    # DEFENSIVE по-прежнему защищает сильнее PRONE (защита vs скрытность).
    assert losses[Posture.DEFENSIVE] < losses[Posture.PRONE] < losses[Posture.MOVING]
    assert losses[Posture.DEFENSIVE] == pytest.approx(
        losses[Posture.MOVING] * (1.0 - config.defend_bonus * bonuses[Posture.DEFENSIVE])
    )
    assert losses[Posture.PRONE] == pytest.approx(
        losses[Posture.MOVING] * (1.0 - config.defend_bonus * bonuses[Posture.PRONE])
    )


# --- достижимость изготовок и существующие переходы -------------------------


def test_all_postures_reachable_via_action_and_codec(config):
    world = build_scenario("A", seed=1, config=config)
    view = world.view_for("blue-1")
    assert POSTURE_BASE_50 == 2501
    for offset, posture in enumerate(Posture):
        assert int(posture) == offset
        assert decode_index(POSTURE_BASE_50 + offset, view) == Action.set_posture(posture)
    for posture in (Posture.MOVING, Posture.DEFENSIVE, Posture.PRONE):
        world.step({"blue-1": Action.set_posture(posture)})
        assert world.squads["blue-1"].posture is posture
        assert world.view_for("blue-1").posture is posture


def test_set_posture_clears_path_and_withdraw_forces_moving(config):
    world = build_scenario("symmetric", seed=1, config=config)
    blue = world.squads["blue-1"]
    world.step({"blue-1": Action.move_to(SYMMETRIC_TARGET)})
    assert blue.path
    assert blue.posture is Posture.MOVING

    world.step({"blue-1": Action.set_posture(Posture.PRONE)})
    assert blue.path == []
    assert blue.posture is Posture.PRONE

    world.step({"blue-1": Action.move_to(SYMMETRIC_TARGET)})
    assert blue.path
    assert blue.posture is Posture.PRONE

    world.step({"blue-1": Action.withdraw_to((6.0, 5.0))})
    assert blue.posture is Posture.MOVING
    assert blue.path
    assert blue.path[-1] == (6, 5)


# --- обязательная проверка PRONE-манёвра (P-03) ------------------------------


def test_prone_long_maneuver_reaches_target_without_sticking(config):
    world = build_scenario("symmetric", seed=1, config=config)
    blue = world.squads["blue-1"]
    target = SYMMETRIC_TARGET
    path = find_path(world.map, blue.position, target)
    assert path is not None
    assert len(path) >= 20

    world.step({"blue-1": Action.set_posture(Posture.PRONE)})
    world.step({"blue-1": Action.move_to(target)})
    assert blue.path
    assert blue.posture is Posture.PRONE

    ticks = 2
    previous = blue.position.copy()
    while blue.path and ticks < 300:
        world.step({})
        ticks += 1
        assert world.map.is_passable(world.map.cell_of(blue.position))
        moved = float(np.hypot(*(blue.position - previous)))
        assert moved > 1e-6, "отделение застряло на границе клетки"
        previous = blue.position.copy()

    assert ticks < 300
    assert blue.distance_to(target) < 0.05
    assert blue.posture is Posture.PRONE
    assert world.map.is_passable(world.map.cell_of(blue.position))


def test_prone_maneuver_fits_max_ticks_on_scenarios(config):
    targets = {"A": (41.0, 25.0), "B": (25.0, 25.0), "C": (25.0, 25.0)}
    for scenario_id, target in targets.items():
        for seed in range(1, 6):
            world = build_scenario(scenario_id, seed=seed, config=config)
            blue = world.squads["blue-1"]
            world.step({"blue-1": Action.set_posture(Posture.PRONE)})
            world.step({"blue-1": Action.move_to(target)})
            ticks = 2
            result = None
            while ticks < 300:
                result = world.step({})
                ticks += 1
                assert world.map.is_passable(world.map.cell_of(blue.position))
                if blue.distance_to(target) < 0.05 or result.done:
                    break
            assert ticks < 300, f"{scenario_id} seed={seed}: PRONE не уложился в 300 тиков"
            assert result is not None
            if result.done:
                assert world.outcome is Outcome.FRIENDLY_WIN
            else:
                assert blue.distance_to(target) < 0.05


def test_prone_does_not_block_hold_progress(config):
    world = build_scenario("B", seed=1, config=config)
    blue = world.squads["blue-1"]
    blue.position = np.array([25.0, 25.0])
    world.step({"blue-1": Action.set_posture(Posture.PRONE)})
    assert blue.posture is Posture.PRONE
    assert world.hold_progress[blue.id] == 1
    result = None
    for _ in range(config.hold_ticks - 1):
        result = world.step({})
    assert result is not None
    assert result.done
    assert world.outcome is Outcome.FRIENDLY_WIN
    assert world.hold_progress[blue.id] >= config.hold_ticks
    assert blue.posture is Posture.PRONE
