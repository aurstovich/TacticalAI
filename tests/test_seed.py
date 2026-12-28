"""Тесты воспроизводимости: seed определяет карту и ход симуляции."""

from __future__ import annotations

from simulation.map import GameMap
from simulation.scenarios import build_scenario


def test_same_seed_same_map_bitwise():
    first = GameMap.random(seed=1234, size=50)
    second = GameMap.random(seed=1234, size=50)
    assert (first.grid == second.grid).all()


def test_different_seed_different_map():
    first = GameMap.random(seed=1, size=50)
    second = GameMap.random(seed=2, size=50)
    assert not (first.grid == second.grid).all()


def test_seed_none_is_still_random_but_valid():
    game_map = GameMap.random(seed=None, size=50)
    assert game_map.grid.shape == (50, 50)


def test_scenario_map_reproducible_for_all_scenarios(config):
    for scenario_id in ("A", "B", "C"):
        first = build_scenario(scenario_id, seed=99, config=config)
        second = build_scenario(scenario_id, seed=99, config=config)
        assert (first.map.grid == second.map.grid).all()
        assert first.squads["blue-1"].position.tolist() == second.squads["blue-1"].position.tolist()


def test_world_reset_restores_initial_state(config):
    from ai.director import Director, default_policies

    world = build_scenario("A", seed=7, config=config)
    director = Director(world, default_policies(world))
    for _ in range(20):
        director.tick()

    moved = world.squads["blue-1"].position.copy()
    world.reset()

    assert world.tick == 0
    assert world.squads["blue-1"].strength == world.squads["blue-1"].max_size
    assert world.squads["blue-1"].position.tolist() != moved.tolist()
    assert world.squads["blue-1"].position.tolist() == list(world.spawns["blue-1"]) == [6.0, 24.5]


def test_world_reset_with_new_seed_changes_generator(config):
    world = build_scenario("C", seed=1, config=config)
    world.reset(seed=2)
    assert world.seed == 2
    first = world.rng.random()
    world.reset(seed=2)
    assert world.rng.random() == first
