"""Тесты карты: размеры, типы местности, проходимость, связность."""

from __future__ import annotations

import numpy as np
import pytest

from simulation.map import GameMap
from simulation.terrain import TERRAIN_REGISTRY, TerrainType, properties


def test_default_map_is_50x50(config):
    game_map = GameMap.random(seed=1, size=config.map_size)
    assert game_map.grid.shape == (50, 50)
    assert game_map.size == 50


def test_all_cells_are_known_terrain():
    game_map = GameMap.random(seed=3, size=50)
    values = set(np.unique(game_map.grid).tolist())
    assert values <= {int(t) for t in TerrainType}


def test_passability_matches_registry():
    game_map = GameMap.random(seed=5, size=50)
    for y in range(game_map.size):
        for x in range(game_map.size):
            expected = properties(TerrainType(int(game_map.grid[y, x]))).passable
            assert game_map.is_passable((x, y)) is expected


def test_obstacle_is_impassable(open_map):
    open_map.set_terrain((10, 10), TerrainType.OBSTACLE)
    assert not open_map.is_passable((10, 10))
    assert open_map.is_passable((11, 10))


def test_spawn_areas_are_passable_and_connected(config):
    from simulation.scenarios import build_scenario

    for scenario_id in ("A", "B", "C"):
        for seed in (1, 7, 42):
            world = build_scenario(scenario_id, seed=seed, config=config)
            blue = world.squads["blue-1"]
            red = world.squads["red-1"]
            assert world.map.is_passable(world.map.cell_of(blue.position))
            assert world.map.is_passable(world.map.cell_of(red.position))
            assert world.map.is_connected(blue.position, red.position), (
                f"карта {scenario_id} seed={seed} разрезана"
            )


def test_random_maps_are_connected_for_many_seeds(config):
    from simulation.scenarios import build_scenario

    for seed in range(20):
        world = build_scenario("C", seed=seed, config=config)
        blue = world.squads["blue-1"]
        red = world.squads["red-1"]
        assert world.map.is_connected(blue.position, red.position)


def test_from_rows_and_to_ascii_roundtrip():
    rows = [
        "....#....",
        ".FFF.....",
        ".F.F..BB.",
        "....=.BB.",
        "cc..=....",
        "....=....",
        "..###....",
        "....=....",
        "....=....",
    ]
    game_map = GameMap.from_rows(rows)
    assert game_map.size == 9
    assert game_map.terrain_at((4, 0)) is TerrainType.OBSTACLE
    assert game_map.terrain_at((1, 1)) is TerrainType.FOREST
    assert game_map.terrain_at((6, 2)) is TerrainType.BUILDING
    assert game_map.terrain_at((4, 3)) is TerrainType.ROAD
    assert game_map.terrain_at((0, 4)) is TerrainType.COVER
    assert game_map.to_ascii() == "\n".join(rows)


def test_from_rows_rejects_ragged_input():
    with pytest.raises(ValueError):
        GameMap.from_rows(["...", "...."])


def test_from_rows_rejects_unknown_symbol():
    with pytest.raises(ValueError):
        GameMap.from_rows(["..X", "...."])


def test_ensure_connected_carves_corridor():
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
    assert not game_map.is_connected((0, 4), (8, 4))
    changed = game_map.ensure_connected((0, 4), (8, 4))
    assert changed
    assert game_map.is_connected((0, 4), (8, 4))


def test_registry_covers_every_terrain_type():
    assert set(TERRAIN_REGISTRY) == set(TerrainType)


def test_min_passable_cost_is_road():
    from simulation.terrain import min_passable_move_cost

    assert min_passable_move_cost() == properties(TerrainType.ROAD).move_cost
