"""Тесты CP6: наблюдение v2 (57 + окно 7×7×6 + дедлайн = 352) и версия v1."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from environment.gym_env import TacticalEnv
from environment.observations import (
    LOCAL_WINDOW_CHANNELS,
    LOCAL_WINDOW_FEATURES,
    LOCAL_WINDOW_RADIUS,
    LOCAL_WINDOW_SIZE,
    OBSERVATION_VERSION,
    observation_size,
    observation_spec,
    observe,
)
from simulation.scenarios import build_scenario
from simulation.terrain import TerrainType

WINDOW_START = observation_size(1)  # 57: окно идёт сразу после старых признаков
TIME_INDEX = observation_size(2) - 1  # 351


def _window_obs(obs: np.ndarray) -> np.ndarray:
    return obs[WINDOW_START:WINDOW_START + LOCAL_WINDOW_FEATURES].reshape(
        LOCAL_WINDOW_SIZE, LOCAL_WINDOW_SIZE, LOCAL_WINDOW_CHANNELS
    )


def _cell(window: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Ячейка окна по смещению от центра (dx, dy) в диапазоне -3..3."""
    return window[dy + LOCAL_WINDOW_RADIUS, dx + LOCAL_WINDOW_RADIUS]


def _view_with_grid(base_view, grid: np.ndarray, position):
    frozen = np.array(grid, dtype=np.int8, copy=True)
    frozen.flags.writeable = False
    return dataclasses.replace(base_view, grid=frozen, position=(float(position[0]), float(position[1])))


def _base_view(config):
    world = build_scenario("symmetric", seed=1, config=config)
    return world.view_for("blue-1")


# --- версии и размеры --------------------------------------------------------


def test_observation_versions_and_sizes():
    assert OBSERVATION_VERSION == 2
    assert observation_size() == 57
    assert observation_size(1) == 57
    assert observation_size(2) == 352
    assert observation_size(2) == 57 + 7 * 7 * 6 + 1
    for bad in (3, 0, -1, 1.9, True, "2", None):
        with pytest.raises(ValueError):
            observation_size(bad)


def test_observation_spec_v1_and_v2():
    spec1 = observation_spec()
    assert spec1["version"] == 1
    assert spec1["shape"] == (57,)
    assert sum(spec1["layout"].values()) == 57
    assert "local_window" not in spec1["layout"]
    assert "time_remaining" not in spec1["layout"]

    spec2 = observation_spec(2)
    assert spec2["version"] == 2
    assert spec2["shape"] == (352,)
    assert sum(spec2["layout"].values()) == 352
    assert spec2["layout"]["local_window"] == LOCAL_WINDOW_FEATURES == 294
    assert spec2["layout"]["time_remaining"] == 1
    assert list(spec2["layout"])[:10] == list(spec1["layout"])
    assert list(spec2["layout"])[-2:] == ["local_window", "time_remaining"]
    window_info = spec2["local_window"]
    assert window_info["radius"] == LOCAL_WINDOW_RADIUS == 3
    assert window_info["size"] == LOCAL_WINDOW_SIZE == 7
    assert window_info["channels"] == [t.name for t in TerrainType]
    assert len(window_info["channels"]) == 6
    with pytest.raises(ValueError):
        observation_spec(3)


def test_observe_default_is_v1_and_v2_is_superset(config):
    view = _base_view(config)
    v1_default = observe(view)
    v1_explicit = observe(view, version=1)
    v2 = observe(view, version=2)
    assert v1_default.shape == (57,)
    assert np.array_equal(v1_default, v1_explicit)
    assert v2.shape == (352,)
    assert v2.dtype == np.float32
    assert np.all(np.isfinite(v2))
    assert np.all((v2 >= -1.0) & (v2 <= 1.0))
    # Первые 57 признаков v2 совпадают с v1.
    assert np.array_equal(v2[:57], v1_default)
    with pytest.raises(ValueError):
        observe(view, version=3)


# --- локальное окно местности ------------------------------------------------


def test_local_window_layout_order_and_center(config):
    base = _base_view(config)
    grid = np.full((50, 50), int(TerrainType.OPEN), dtype=np.int8)
    grid[25, 25] = int(TerrainType.BUILDING)   # центр (25, 25)
    grid[25, 26] = int(TerrainType.COVER)      # dx=+1, dy=0
    grid[24, 25] = int(TerrainType.FOREST)     # dx=0, dy=-1
    grid[27, 28] = int(TerrainType.OBSTACLE)   # dx=+3, dy=+2
    grid[28, 22] = int(TerrainType.ROAD)       # dx=-3, dy=+3
    view = _view_with_grid(base, grid, (25.0, 25.0))
    obs = observe(view, version=2)
    window = _window_obs(obs)

    np.testing.assert_array_equal(
        _cell(window, 0, 0), np.eye(LOCAL_WINDOW_CHANNELS)[int(TerrainType.BUILDING)]
    )
    np.testing.assert_array_equal(
        _cell(window, 1, 0), np.eye(LOCAL_WINDOW_CHANNELS)[int(TerrainType.COVER)]
    )
    np.testing.assert_array_equal(
        _cell(window, 0, -1), np.eye(LOCAL_WINDOW_CHANNELS)[int(TerrainType.FOREST)]
    )
    np.testing.assert_array_equal(
        _cell(window, 3, 2), np.eye(LOCAL_WINDOW_CHANNELS)[int(TerrainType.OBSTACLE)]
    )
    np.testing.assert_array_equal(
        _cell(window, -3, 3), np.eye(LOCAL_WINDOW_CHANNELS)[int(TerrainType.ROAD)]
    )
    # Каждая клетка окна — one-hot ровно по одному типу местности.
    assert np.all(window.sum(axis=2) == 1.0)
    assert np.all((window == 0.0) | (window == 1.0))
    # Порядок обхода: dy внешний, dx внутренний, канал внутренний.
    flat_index = WINDOW_START + ((3 * 7 + 4) * 6 + int(TerrainType.COVER))
    assert obs[flat_index] == 1.0


def test_local_window_center_rounding(config):
    base = _base_view(config)
    grid = np.full((50, 50), int(TerrainType.OPEN), dtype=np.int8)
    grid[25, 25] = int(TerrainType.FOREST)
    grid[26, 26] = int(TerrainType.BUILDING)
    low = _window_obs(observe(_view_with_grid(base, grid, (25.4, 25.4)), version=2))
    high = _window_obs(observe(_view_with_grid(base, grid, (25.6, 25.6)), version=2))
    np.testing.assert_array_equal(
        _cell(low, 0, 0), np.eye(6)[int(TerrainType.FOREST)]
    )
    np.testing.assert_array_equal(
        _cell(high, 0, 0), np.eye(6)[int(TerrainType.BUILDING)]
    )


def test_local_window_out_of_bounds_padding_is_zero(config):
    base = _base_view(config)
    grid = np.full((50, 50), int(TerrainType.OPEN), dtype=np.int8)
    grid[0, 0] = int(TerrainType.FOREST)
    view = _view_with_grid(base, grid, (0.0, 0.0))
    window = _window_obs(observe(view, version=2))
    # В границах только клетки x,y ∈ {0,1,2,3}: 4×4 = 16 клеток.
    assert window.sum() == 16.0
    assert np.all(window[0, 0] == 0.0)          # dx=-3, dy=-3 за картой
    assert np.all(window[3, 0] == 0.0)          # dx=-3, dy=0 за картой
    assert np.all(window[0, 3] == 0.0)          # dx=0, dy=-3 за картой
    np.testing.assert_array_equal(
        _cell(window, 0, 0), np.eye(6)[int(TerrainType.FOREST)]
    )
    np.testing.assert_array_equal(
        _cell(window, 1, 1), np.eye(6)[int(TerrainType.OPEN)]
    )


def test_local_window_changes_with_terrain_not_with_hidden_enemy(config):
    base = _base_view(config)
    grid = np.full((50, 50), int(TerrainType.OPEN), dtype=np.int8)
    view = _view_with_grid(base, grid, (25.0, 25.0))
    before = observe(view, version=2)
    grid2 = grid.copy()
    grid2[25, 28] = int(TerrainType.COVER)  # dx=+3, dy=0
    changed = observe(_view_with_grid(base, grid2, (25.0, 25.0)), version=2)
    assert not np.array_equal(before, changed)
    assert np.array_equal(before[:57], changed[:57])
    assert np.array_equal(before[TIME_INDEX:], changed[TIME_INDEX:])


# --- остаток времени эпизода -------------------------------------------------


def test_time_remaining_uses_actual_max_ticks(config):
    world = build_scenario("symmetric", seed=1, config=config, max_ticks=20)
    assert world.view_for("blue-1").max_ticks == 20
    first = observe(world.view_for("blue-1"), version=2)
    assert first[TIME_INDEX] == pytest.approx(1.0)
    for _ in range(5):
        world.step({})
    mid = observe(world.view_for("blue-1"), version=2)
    assert mid[TIME_INDEX] == pytest.approx(15.0 / 20.0)
    for _ in range(15):
        world.step({})
    assert world.truncated
    end = observe(world.view_for("blue-1"), version=2)
    assert end[TIME_INDEX] == pytest.approx(0.0)


def test_time_remaining_respects_env_max_ticks_override(config):
    env = TacticalEnv(
        "symmetric",
        seed=1,
        config=config,
        opponent_sources={},
        max_ticks=40,
        frame_skip=5,
    )
    obs, _ = env.reset(seed=1)
    assert env.world.max_ticks == 40
    assert env.world.view_for("blue-1").max_ticks == 40
    assert obs[TIME_INDEX] == pytest.approx(1.0)
    obs, _, terminated, truncated, info = env.step(0)
    assert info["ticks"] == 5 and not terminated and not truncated
    assert obs[TIME_INDEX] == pytest.approx(35.0 / 40.0)


# --- env: версия наблюдения --------------------------------------------------


def test_env_uses_observation_v2_by_default(config):
    env = TacticalEnv("symmetric", seed=1, config=config, opponent_sources={})
    assert env.observation_version == 2
    assert env.observation_space.shape == (352,)
    assert env.observation_spec == observation_spec(2)
    obs, _ = env.reset(seed=1)
    view = env.world.view_for("blue-1")
    slots = env.contact_slots.slot_contacts(view)
    assert obs.shape == (352,)
    assert np.array_equal(obs, observe(view, version=2, contact_slots=slots))
    obs2, _, _, _, _ = env.step(0)
    view2 = env.world.view_for("blue-1")
    slots2 = env.contact_slots.slot_contacts(view2)
    assert obs2.shape == (352,)
    assert np.array_equal(obs2, observe(view2, version=2, contact_slots=slots2))


def test_env_can_use_observation_v1_explicitly(config):
    env = TacticalEnv(
        "symmetric",
        seed=1,
        config=config,
        opponent_sources={},
        observation_version=1,
    )
    assert env.observation_version == 1
    assert env.observation_space.shape == (57,)
    assert env.observation_spec == observation_spec(1)
    obs, _ = env.reset(seed=1)
    view = env.world.view_for("blue-1")
    assert obs.shape == (57,)
    assert np.array_equal(obs, observe(view, version=1))
    obs2, _, _, _, _ = env.step(0)
    assert obs2.shape == (57,)


def test_env_rejects_invalid_observation_version(config):
    for bad in (3, 0, None, True, "2"):
        with pytest.raises(ValueError):
            TacticalEnv("symmetric", seed=1, config=config, observation_version=bad)


# --- отсутствие утечки в v2 --------------------------------------------------


def test_v2_hidden_enemy_movement_and_casualties_do_not_change_observation(config):
    def make_world(red_position):
        world = build_scenario("A", seed=1, config=config)
        blue = world.squads["blue-1"]
        red = world.squads["red-1"]
        blue.position = np.array([5.0, 5.0])
        red.position = np.array(red_position, dtype=float)
        world.step({})
        assert "red-1" not in blue.contacts
        return world

    first = make_world((45.0, 45.0))
    second = make_world((40.0, 47.0))
    obs_a = observe(first.view_for("blue-1"), version=2)
    obs_b = observe(second.view_for("blue-1"), version=2)
    assert np.array_equal(obs_a, obs_b)

    # Скрытые потери противника тоже не видны.
    second.squads["red-1"].apply_casualties(3, config, np.random.default_rng(1))
    obs_c = observe(second.view_for("blue-1"), version=2)
    assert np.array_equal(obs_a, obs_c)


def test_v2_visible_enemy_changes_only_contact_block(config):
    world = build_scenario("A", seed=1, config=config)
    blue = world.squads["blue-1"]
    red = world.squads["red-1"]
    blue.position = np.array([10.0, 25.0])
    red.position = np.array([15.0, 25.0])
    world.step({})
    before = observe(world.view_for("blue-1"), version=2)
    red.position = np.array([18.0, 25.0])
    world.step({})
    after = observe(world.view_for("blue-1"), version=2)
    assert not np.array_equal(before, after)
    # Окно местности и прочие не-контактные признаки не изменились (карта та же).
    assert np.array_equal(before[57:TIME_INDEX], after[57:TIME_INDEX])
    assert not np.array_equal(before[29:57], after[29:57])
