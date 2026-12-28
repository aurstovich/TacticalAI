"""Общие фикстуры тестов."""

from __future__ import annotations

import numpy as np
import pytest

from simulation.config import SimConfig
from simulation.map import GameMap
from simulation.scenarios import build_scenario


@pytest.fixture
def config() -> SimConfig:
    return SimConfig.load()


@pytest.fixture
def small_config() -> SimConfig:
    return SimConfig.load().with_overrides(map_size=20, squad_size=8, max_ticks=120)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(12345)


@pytest.fixture
def open_map(config: SimConfig) -> GameMap:
    return GameMap.filled(config.map_size)


@pytest.fixture
def world_a(config: SimConfig):
    return build_scenario("A", seed=1, config=config)
