"""Тесты перемещения и поиска пути."""

from __future__ import annotations

import pytest

from simulation.map import GameMap
from simulation.pathfinding import find_path, heuristic, octile, path_cost
from simulation.terrain import TerrainType, min_passable_move_cost, properties


def test_path_straight_on_open_map(open_map):
    path = find_path(open_map, (5, 5), (15, 5))
    assert path is not None
    assert path[0] == (5, 5)
    assert path[-1] == (15, 5)
    assert len(path) == 11


def test_path_avoids_obstacles():
    rows = [
        "..........",
        "..........",
        "....#.....",
        "....#.....",
        "....#.....",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
    ]
    game_map = GameMap.from_rows(rows)
    path = find_path(game_map, (2, 4), (8, 4))
    assert path is not None
    assert (4, 2) not in path
    assert (4, 3) not in path
    assert (4, 4) not in path


def test_unreachable_goal_returns_none():
    rows = [
        "....#....",
        "....#....",
        "....#....",
        "....#....",
        "....#....",
        "....#....",
        "....#....",
        "....#....",
        "....#....",
    ]
    game_map = GameMap.from_rows(rows)
    assert find_path(game_map, (0, 4), (8, 4), allow_nearest=False) is None


def test_impassable_goal_falls_back_to_nearest(open_map):
    open_map.set_terrain((10, 10), TerrainType.OBSTACLE)
    path = find_path(open_map, (5, 5), (10, 10))
    assert path is not None
    assert path[-1] != (10, 10)
    assert open_map.is_passable(path[-1])


def test_diagonal_does_not_cut_corner():
    rows = [
        "....",
        ".#..",
        "..#.",
        "....",
    ]
    game_map = GameMap.from_rows(rows)
    path = find_path(game_map, (0, 0), (2, 2), allow_nearest=False)
    if path is not None:
        # Диагональ (1,1)→(2,2) не должна появляться, если срезает (2,1)/(1,2)
        for index in range(1, len(path)):
            x0, y0 = path[index - 1]
            x1, y1 = path[index]
            if x0 != x1 and y0 != y1:
                assert game_map.is_passable((x1, y0))
                assert game_map.is_passable((x0, y1))


def test_road_path_cheaper_than_forest_path():
    rows = [
        "=.........",
        "=.........",
        "=.........",
        "=.........",
        "=.........",
        "=.........",
        "=.........",
        "=.........",
        "=.........",
        "=.........",
    ]
    game_map = GameMap.from_rows(rows)
    road_cost = path_cost(game_map, find_path(game_map, (0, 0), (0, 9)))

    forest_rows = ["F" * 10 for _ in range(10)]
    forest_map = GameMap.from_rows(forest_rows)
    forest_cost = path_cost(forest_map, find_path(forest_map, (0, 0), (0, 9)))
    assert road_cost < forest_cost


def test_heuristic_is_admissible_with_road_cost():
    """Эвристика не должна завышать стоимость: дорога дешевле единицы."""
    road_cost = properties(TerrainType.ROAD).move_cost
    assert road_cost < 1.0
    scale = min_passable_move_cost()
    assert scale == road_cost
    # Октальная дистанция на 10 клетках по прямой = 10.
    assert octile(10, 0) == pytest.approx(10.0)
    # Допустимая оценка масштабируется вниз.
    assert heuristic((0, 0), (10, 0)) == pytest.approx(10.0 * road_cost)
    assert heuristic((0, 0), (10, 0)) <= 10.0 * road_cost


def test_astar_finds_optimal_road_route():
    """A* на карте с дешёвой дорогой обязан найти именно дорогу."""
    rows = [
        "==========",
        "##########",
        "##########",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
    ]
    game_map = GameMap.from_rows(rows)
    path = find_path(game_map, (0, 0), (9, 0), allow_nearest=False)
    assert path is not None
    assert all(game_map.terrain_at(cell) is TerrainType.ROAD for cell in path)
    expected = 9 * properties(TerrainType.ROAD).move_cost
    assert path_cost(game_map, path) == pytest.approx(expected)


def test_squad_reaches_target(config):
    from ai.director import Director, default_policies
    from simulation.scenarios import build_scenario

    world = build_scenario("A", seed=1, config=config)
    squad = world.squads["blue-1"]
    from simulation.actions import Action

    target = (15.0, 25.0)
    for _ in range(60):
        world.step({"blue-1": Action.move_to(target)})
        if squad.distance_to(target) < 0.05:
            break
    assert squad.distance_to(target) < 0.5


def test_order_change_resets_path(config):
    from simulation.actions import Action
    from simulation.scenarios import build_scenario

    world = build_scenario("A", seed=1, config=config)
    squad = world.squads["blue-1"]
    world.step({"blue-1": Action.move_to((20.0, 25.0))})
    assert squad.path
    world.step({"blue-1": Action.move_to((6.0, 40.0))})
    assert squad.path
    assert squad.path[-1] == (6, 40)


def test_movement_never_enters_obstacle(config):
    from simulation.actions import Action
    from simulation.scenarios import build_scenario

    world = build_scenario("C", seed=4, config=config)
    squad = world.squads["blue-1"]
    for _ in range(120):
        world.step({"blue-1": Action.move_to((45.0, 25.0))})
        assert world.map.is_passable(world.map.cell_of(squad.position))


def test_neutral_posture_speeds_do_not_change_movement(config):
    """CP4.4: при нейтральных коэффициентах изготовка не влияет на движение."""
    from simulation.actions import Action, Posture
    from simulation.scenarios import build_scenario

    neutral = config.with_overrides(
        map_size=30,
        posture_speed_moving=1.0,
        posture_speed_defensive=1.0,
        posture_speed_prone=1.0,
        posture_concealment_defensive=0.0,
        posture_concealment_prone=0.0,
    )
    travelled: dict[Posture, float] = {}
    for posture in (Posture.MOVING, Posture.DEFENSIVE, Posture.PRONE):
        world = build_scenario("symmetric", seed=1, config=neutral)
        squad = world.squads["blue-1"]
        start_x = float(squad.position[0])
        world.step({"blue-1": Action.set_posture(posture)})
        world.step({"blue-1": Action.move_to((20.0, 15.0))})
        for _ in range(4):
            world.step({})
        travelled[posture] = float(squad.position[0]) - start_x
    assert travelled[Posture.MOVING] > 0.0
    assert travelled[Posture.DEFENSIVE] == pytest.approx(travelled[Posture.MOVING], abs=1e-12)
    assert travelled[Posture.PRONE] == pytest.approx(travelled[Posture.MOVING], abs=1e-12)


def test_posture_speed_config_validation(config):
    from simulation.config import SimConfig

    for field_name in ("posture_speed_moving", "posture_speed_defensive", "posture_speed_prone"):
        with pytest.raises(ValueError):
            config.with_overrides(**{field_name: 0.01})
        with pytest.raises(ValueError):
            config.with_overrides(**{field_name: 1.01})
    for field_name in ("posture_concealment_defensive", "posture_concealment_prone"):
        with pytest.raises(ValueError):
            config.with_overrides(**{field_name: -0.1})
        with pytest.raises(ValueError):
            config.with_overrides(**{field_name: 1.1})
    # Граничные значения допустимы.
    boundary = config.with_overrides(
        posture_speed_prone=0.05,
        posture_speed_defensive=1.0,
        posture_concealment_prone=1.0,
    )
    assert boundary.posture_speed_prone == 0.05
    assert isinstance(SimConfig(), SimConfig)
