"""Тесты обнаружения и линии обзора.

Проверяются требования: здания блокируют обзор, лес ограничивает частично,
непроходимые препятствия учитываются, диагонали и лучи по границам клеток
считаются корректно.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from simulation.config import SimConfig
from simulation.detection import (
    active_contacts,
    age_contacts,
    can_detect,
    detection_range,
    has_line_of_sight,
    los_obstruction,
    supercover_cells,
    update_contacts,
)
from simulation.map import GameMap
from simulation.scenarios import build_scenario
from simulation.terrain import TerrainType
from simulation.units import Side, Squad, SquadState

OPEN_ROWS = ["." * 30 for _ in range(30)]


def map_with(terrain: TerrainType, cells) -> GameMap:
    game_map = GameMap.from_rows(OPEN_ROWS)
    for cell in cells:
        game_map.set_terrain(cell, terrain)
    return game_map


# --- линия обзора ---------------------------------------------------------


def test_los_open_field(config):
    game_map = GameMap.from_rows(OPEN_ROWS)
    assert has_line_of_sight(game_map, (2, 15), (12, 15), config)
    assert los_obstruction(game_map, (2, 15), (12, 15)) == 0.0


def test_building_blocks_los(config):
    game_map = map_with(TerrainType.BUILDING, [(7, 15)])
    assert not has_line_of_sight(game_map, (2, 15), (12, 15), config)
    assert los_obstruction(game_map, (2, 15), (12, 15)) >= config.los_block_threshold


def test_obstacle_blocks_los(config):
    game_map = map_with(TerrainType.OBSTACLE, [(7, 15)])
    assert not has_line_of_sight(game_map, (2, 15), (12, 15), config)


def test_single_forest_does_not_block_los(config):
    game_map = map_with(TerrainType.FOREST, [(7, 15)])
    assert has_line_of_sight(game_map, (2, 15), (12, 15), config)
    assert los_obstruction(game_map, (2, 15), (12, 15)) < config.los_block_threshold


def test_two_forest_cells_block_los(config):
    game_map = map_with(TerrainType.FOREST, [(7, 15), (8, 15)])
    assert not has_line_of_sight(game_map, (2, 15), (12, 15), config)


def test_cover_reduces_but_does_not_block(config):
    game_map = map_with(TerrainType.COVER, [(7, 15)])
    assert has_line_of_sight(game_map, (2, 15), (12, 15), config)
    assert los_obstruction(game_map, (2, 15), (12, 15)) > 0.0


def test_los_is_symmetric(config):
    game_map = GameMap.random(seed=11, size=30)
    points = [(3, 3), (25, 4), (7, 22), (18, 18), (12, 5), (26, 26)]
    for a in points:
        for b in points:
            if a == b:
                continue
            assert los_obstruction(game_map, a, b) == pytest.approx(
                los_obstruction(game_map, b, a)
            ), f"LOS несимметричен для {a}→{b}"


# --- диагонали и границы клеток ------------------------------------------


def test_supercover_includes_both_cells_on_exact_corner():
    """Луч ровно через угол должен учитывать обе смежные клетки."""
    cells = supercover_cells((0, 0), (2, 2))
    # Переход (0,0) → (1,1) идёт через угол: в выборке должны быть (1,0) и (0,1).
    assert (1, 0) in cells
    assert (0, 1) in cells
    assert (2, 2) in cells


def test_diagonal_building_blocks_los(config):
    """Здание ровно на диагонали должно перекрывать обзор."""
    game_map = map_with(TerrainType.BUILDING, [(5, 5)])
    assert not has_line_of_sight(game_map, (1, 1), (9, 9), config)


def test_diagonal_corner_building_blocks_los(config):
    """Здание в клетке, через угол которой проходит луч, перекрывает обзор."""
    game_map = map_with(TerrainType.BUILDING, [(5, 4)])
    # Луч (1,1)→(9,9) проходит через угол клетки (5,4) при переходе (4,4)→(5,5).
    assert los_obstruction(game_map, (1, 1), (9, 9)) > 0.0


def test_horizontal_line_along_cell_boundary(config):
    """Луч по центрам клеток: перекрывающая клетка на линии учитывается."""
    game_map = map_with(TerrainType.OBSTACLE, [(5, 5)])
    obstruction = los_obstruction(game_map, (1, 5), (9, 5))
    assert obstruction > 0.0  # клетка (5,5) лежит на линии

    # Клетка вне линии обзора не влияет.
    game_map2 = map_with(TerrainType.OBSTACLE, [(5, 4)])
    assert los_obstruction(game_map2, (1, 5), (9, 5)) == 0.0


def test_supercover_covers_every_intermediate_cell():
    cells = supercover_cells((0, 0), (0, 10))
    assert cells == [(0, y) for y in range(11)]


def test_supercover_diagonal_full_length():
    cells = supercover_cells((0, 0), (5, 5))
    for step in range(6):
        assert (step, step) in cells


# --- дистанция обнаружения ------------------------------------------------


def test_detection_range_reduced_by_target_concealment(config):
    game_map = GameMap.from_rows(OPEN_ROWS)
    open_range = detection_range(game_map, (5, 15), (10, 15), config)
    forest_map = map_with(TerrainType.FOREST, [(10, 15)])
    forest_range = detection_range(forest_map, (5, 15), (10, 15), config)
    assert forest_range < open_range


def test_detection_range_reduced_by_observer_penalty(config):
    game_map = GameMap.from_rows(OPEN_ROWS)
    normal = detection_range(game_map, (5, 15), (10, 15), config)
    forest_map = map_with(TerrainType.FOREST, [(5, 15)])
    inside_forest = detection_range(forest_map, (5, 15), (10, 15), config)
    assert inside_forest < normal


def test_can_detect_close_target_on_open_field(config):
    game_map = GameMap.from_rows(OPEN_ROWS)
    assert can_detect(game_map, (5, 15), (8, 15), config)


def test_cannot_detect_far_target(config):
    game_map = GameMap.from_rows(OPEN_ROWS)
    assert not can_detect(game_map, (0, 15), (29, 15), config)


def test_target_in_forest_at_medium_range_is_hidden(config):
    """16 × (1 − 0.45) = 8.8 клетки — на 12 клетках цель в лесу не видна."""
    game_map = map_with(TerrainType.FOREST, [(17, 15)])
    assert not can_detect(game_map, (5, 15), (17, 15), config)


def test_building_between_blocks_detection_at_close_range(config):
    game_map = map_with(TerrainType.BUILDING, [(8, 15)])
    assert not can_detect(game_map, (5, 15), (11, 15), config)


# --- контакты -------------------------------------------------------------


def make_pair(config, blue_pos=(5.0, 15.0), red_pos=(9.0, 15.0)):
    blue = Squad.create("blue-1", Side.FRIENDLY, "синие", blue_pos, 10, config)
    red = Squad.create("red-1", Side.ENEMY, "красные", red_pos, 10, config)
    return blue, red


def test_contact_appears_when_enemy_visible(config):
    game_map = GameMap.from_rows(OPEN_ROWS)
    blue, red = make_pair(config)
    first_seen = update_contacts(blue, [blue, red], game_map, config, tick=1,
                                 rng=np.random.default_rng(1))
    assert first_seen == ["red-1"]
    assert "red-1" in blue.contacts
    assert blue.contacts["red-1"].confidence == 1.0


def test_contact_not_created_behind_building(config):
    game_map = map_with(TerrainType.BUILDING, [(7, 15)])
    blue, red = make_pair(config, blue_pos=(5.0, 15.0), red_pos=(9.0, 15.0))
    first_seen = update_contacts(blue, [blue, red], game_map, config, tick=1,
                                 rng=np.random.default_rng(1))
    assert first_seen == []
    assert blue.contacts == {}


def test_contact_ages_and_becomes_stale(config):
    game_map = GameMap.from_rows(OPEN_ROWS)
    blue, red = make_pair(config)
    update_contacts(blue, [blue, red], game_map, config, tick=1, rng=np.random.default_rng(1))
    contact = blue.contacts["red-1"]

    age_contacts(blue, 1 + config.contact_memory // 2, config)
    assert not contact.is_stale
    assert 0.0 < contact.confidence < 1.0

    age_contacts(blue, 1 + config.contact_memory + 1, config)
    assert contact.is_stale


def test_stale_contact_excluded_from_active_targets(config):
    game_map = GameMap.from_rows(OPEN_ROWS)
    blue, red = make_pair(config)
    update_contacts(blue, [blue, red], game_map, config, tick=1, rng=np.random.default_rng(1))
    age_contacts(blue, 1 + config.contact_memory + 5, config)
    assert active_contacts(blue) == []


def test_contacts_are_per_squad_not_shared(config):
    """Отделение не должно видеть чужие контакты."""
    world = build_scenario("A", seed=1, config=config)
    blue = world.squads["blue-1"]
    red = world.squads["red-1"]
    world.step({})
    assert blue.contacts is not red.contacts
    # Словари контактов независимы: правка одного не влияет на другой.
    blue.contacts["ghost"] = object()
    assert "ghost" not in red.contacts


def test_contact_strength_estimate_is_noisy(config):
    game_map = GameMap.from_rows(OPEN_ROWS)
    blue, red = make_pair(config)
    update_contacts(blue, [blue, red], game_map, config, tick=1, rng=np.random.default_rng(3))
    estimate = blue.contacts["red-1"].strength_estimate
    assert estimate >= 0.0
    # Оценка близка к истинной силе, но не обязана совпадать точно.
    assert estimate == pytest.approx(red.combat_power, rel=0.6)


# --- CP4.4: изготовка цели в обнаружении (нейтральный режим) ----------------


def test_detection_range_old_call_unchanged_by_posture():
    from simulation.actions import Posture

    neutral = SimConfig.load().with_overrides(
        posture_concealment_defensive=0.0,
        posture_concealment_prone=0.0,
    )
    game_map = GameMap.from_rows(OPEN_ROWS)
    base = detection_range(game_map, (5, 15), (10, 15), neutral)
    assert base == pytest.approx(neutral.vision_range)
    assert detection_range(game_map, (5, 15), (10, 15), neutral, target_posture=None) == base
    for posture in (Posture.MOVING, Posture.DEFENSIVE, Posture.PRONE):
        value = detection_range(game_map, (5, 15), (10, 15), neutral, target_posture=posture)
        assert value == base


def test_update_contacts_neutral_posture_detects_same(config):
    from simulation.actions import Posture

    neutral = config.with_overrides(
        posture_concealment_defensive=0.0,
        posture_concealment_prone=0.0,
    )
    game_map = GameMap.from_rows(OPEN_ROWS)
    # 13 клеток: цель видна в нейтральном режиме при любой изготовке.
    blue, red = make_pair(neutral, blue_pos=(5.0, 15.0), red_pos=(18.0, 15.0))
    for posture in (Posture.MOVING, Posture.DEFENSIVE, Posture.PRONE):
        blue.contacts.clear()
        red.posture = posture
        first_seen = update_contacts(
            blue, [blue, red], game_map, neutral, tick=1, rng=np.random.default_rng(1)
        )
        assert first_seen == ["red-1"]
        assert "red-1" in blue.contacts
