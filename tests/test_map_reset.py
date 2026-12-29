"""Тесты CP5: пересоздание процедурной карты в World.reset(seed)."""

from __future__ import annotations

import numpy as np
import pytest

from environment.action_space import action_mask, passable_cells
from environment.gym_env import TacticalEnv
from simulation.map import GameMap
from simulation.scenarios import build_scenario
from simulation.terrain import TerrainType
from simulation.units import Side, Squad
from simulation.world import World


def test_random_scenario_reset_with_new_seed_regenerates_map(config):
    world = build_scenario("C", seed=1, config=config)
    original = world.map.grid.copy()
    world.reset(seed=2)
    expected = build_scenario("C", seed=2, config=config)
    assert world.seed == 2
    assert world.tick == 0
    assert not np.array_equal(world.map.grid, original)
    assert np.array_equal(world.map.grid, expected.map.grid)
    assert world.squads["blue-1"].position.tolist() == [6.0, 24.5]
    assert world.squads["red-1"].position.tolist() == [43.0, 24.5]


def test_random_scenario_reset_same_seed_is_reproducible(config):
    world = build_scenario("C", seed=5, config=config)
    first = world.map.grid.copy()
    world.reset(seed=7)
    second = world.map.grid.copy()
    world.reset(seed=5)
    assert np.array_equal(world.map.grid, first)
    world.reset(seed=7)
    assert np.array_equal(world.map.grid, second)
    # reset(None) держит текущий seed=7 и ту же карту.
    world.reset(seed=None)
    assert world.seed == 7
    assert np.array_equal(world.map.grid, second)


@pytest.mark.parametrize("scenario_id", ["A", "B", "symmetric"])
def test_fixed_scenarios_ignore_seed_on_reset(scenario_id, config):
    world = build_scenario(scenario_id, seed=1, config=config)
    first = world.map.grid.copy()
    world.reset(seed=99)
    assert world.seed == 99
    assert np.array_equal(world.map.grid, first)


def test_reset_restores_modified_map(config):
    world = build_scenario("C", seed=3, config=config)
    original = world.map.grid.copy()
    world.map.set_terrain((10, 10), TerrainType.OBSTACLE)
    assert not np.array_equal(world.map.grid, original)
    world.reset(seed=3)
    assert np.array_equal(world.map.grid, original)

    world.reset(seed=4)
    grid4 = world.map.grid.copy()
    world.step({})
    world.reset(seed=4)
    assert np.array_equal(world.map.grid, grid4)


def test_generated_maps_keep_spawns_passable_and_connected(config):
    world = build_scenario("C", seed=1, config=config)
    friendly = world.spawns["blue-1"]
    enemy = world.spawns["red-1"]
    for seed in range(1, 11):
        world.reset(seed=seed)
        assert world.map.is_passable(friendly)
        assert world.map.is_passable(enemy)
        assert world.map.is_connected(friendly, enemy)
        assert world.map.size == config.map_size


def test_world_without_map_factory_keeps_map(config):
    game_map = GameMap.filled(20)
    blue = Squad.create("blue-1", Side.FRIENDLY, "синие", (3.0, 10.0), 4, config)
    red = Squad.create("red-1", Side.ENEMY, "красные", (16.0, 10.0), 4, config)
    world = World(game_map, [blue, red], config, seed=1)
    game_map.set_terrain((5, 5), TerrainType.OBSTACLE)
    world.reset(seed=2)
    assert world.map is game_map
    assert world.map.terrain_at((5, 5)) is TerrainType.OBSTACLE


# --- TacticalEnv: сброс с новой картой и обновление кэша маски --------------


def _make_c_env(config, seed=1):
    return TacticalEnv("C", seed=seed, config=config, opponent_sources={})


def test_env_reset_seed_regenerates_map_and_updates_mask(config):
    env = _make_c_env(config)
    obs1, _ = env.reset(seed=1)
    grid1 = env.world.map.grid.copy()
    mask1 = env.action_masks().copy()

    obs2, _ = env.reset(seed=2)
    grid2 = env.world.map.grid.copy()
    mask2 = env.action_masks().copy()
    assert not np.array_equal(grid1, grid2)
    assert env.world.seed == 2
    assert obs2.shape == (env.observation_space.shape[0],)
    # Маска и проходимость построены по новой карте, а не по кэшу прошлого эпизода.
    view2 = env.world.view_for("blue-1")
    assert np.array_equal(mask2, action_mask(view2))
    assert np.array_equal(mask2[1:2501].reshape(50, 50), passable_cells(view2))
    assert not np.array_equal(mask1, mask2)

    # Возврат к seed=1 восстанавливает карту, наблюдение и маску.
    obs1b, _ = env.reset(seed=1)
    assert np.array_equal(env.world.map.grid, grid1)
    assert np.array_equal(env.action_masks(), mask1)
    assert np.array_equal(obs1, obs1b)


def test_env_reset_reproduces_episode_on_new_map(config):
    env = _make_c_env(config)
    actions = [0, 0, 0, 0]

    def rollout(seed):
        obs, _ = env.reset(seed=seed)
        trace = [obs.tobytes(), env.world.map.grid.tobytes()]
        for action in actions:
            obs, reward, terminated, truncated, info = env.step(action)
            trace.append(obs.tobytes())
            trace.append(round(reward, 6))
            trace.append((terminated, truncated, info["ticks"], info["early_break"]))
            if terminated or truncated:
                break
        return trace

    first = rollout(3)
    other = rollout(4)
    assert first[1] != other[1]  # карты seed=3 и seed=4 различаются
    assert rollout(3) == first
