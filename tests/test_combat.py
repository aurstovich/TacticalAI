"""Тесты условной боевой системы: только корректность механики, не баланс."""

from __future__ import annotations

import numpy as np
import pytest

from simulation import combat
from simulation.actions import Posture
from simulation.config import SimConfig
from simulation.map import GameMap
from simulation.scenarios import build_scenario
from simulation.terrain import TerrainType
from simulation.units import Side, Squad, SquadState


def make_pair(config, blue_pos=(10.0, 10.0), red_pos=(14.0, 10.0), size=10):
    blue = Squad.create("blue-1", Side.FRIENDLY, "синие", blue_pos, size, config)
    red = Squad.create("red-1", Side.ENEMY, "красные", red_pos, size, config)
    return blue, red


def test_exchange_causes_losses_to_both_sides(config):
    game_map = GameMap.filled(config.map_size)
    blue, red = make_pair(config)
    rng = np.random.default_rng(1)
    results = combat.resolve_exchange([(blue, red), (red, blue)], game_map, config, rng)
    combat.apply_results(results, {"blue-1": blue, "red-1": red}, config, rng)
    assert blue.casualty_count > 0 or red.casualty_count > 0
    assert blue.strength <= 10 and red.strength <= 10


def test_ammo_decreases_when_firing(config):
    game_map = GameMap.filled(config.map_size)
    blue, red = make_pair(config)
    rng = np.random.default_rng(2)
    results = combat.resolve_exchange([(blue, red)], game_map, config, rng)
    combat.apply_results(results, {"blue-1": blue, "red-1": red}, config, rng)
    assert blue.ammo == config.ammo_start - config.ammo_per_burst
    assert red.ammo == config.ammo_start


def test_no_fire_without_ammo(config):
    game_map = GameMap.filled(config.map_size)
    blue, red = make_pair(config)
    blue.ammo = 0.0
    expected = combat.expected_losses(blue, red, game_map, config)
    assert expected == 0.0


def test_no_fire_beyond_engage_range(config):
    game_map = GameMap.filled(config.map_size)
    blue, red = make_pair(config, blue_pos=(2.0, 2.0), red_pos=(40.0, 40.0))
    assert combat.expected_losses(blue, red, game_map, config) == 0.0


def test_cover_reduces_expected_losses(config):
    game_map = GameMap.filled(config.map_size)
    blue, red = make_pair(config)
    open_expectation = combat.expected_losses(blue, red, game_map, config)

    game_map.set_terrain(red.position, TerrainType.BUILDING)
    covered_expectation = combat.expected_losses(blue, red, game_map, config)
    assert covered_expectation < open_expectation


def test_defensive_posture_reduces_losses(config):
    game_map = GameMap.filled(config.map_size)
    blue, red = make_pair(config)
    moving = combat.expected_losses(blue, red, game_map, config)
    red.posture = Posture.DEFENSIVE
    defensive = combat.expected_losses(blue, red, game_map, config)
    assert defensive < moving


def test_expected_losses_scale_with_attacker_strength(config):
    game_map = GameMap.filled(config.map_size)
    strong, red = make_pair(config, size=12)
    weak, red2 = make_pair(config, size=4)
    assert combat.expected_losses(strong, red, game_map, config) > combat.expected_losses(
        weak, red2, game_map, config
    )


def test_same_seed_same_losses(config):
    game_map = GameMap.filled(config.map_size)
    results = []
    for _ in range(2):
        blue, red = make_pair(config)
        rng = np.random.default_rng(555)
        staged = combat.resolve_exchange([(blue, red), (red, blue)], game_map, config, rng)
        combat.apply_results(staged, {"blue-1": blue, "red-1": red}, config, rng)
        results.append((blue.strength, red.strength))
    assert results[0] == results[1]


def test_morale_drops_with_casualties(config):
    game_map = GameMap.filled(config.map_size)
    blue, red = make_pair(config)
    red.morale = 1.0
    rng = np.random.default_rng(7)
    staged = combat.resolve_exchange([(blue, red)], game_map, config, rng)
    combat.apply_results(staged, {"blue-1": blue, "red-1": red}, config, rng)
    assert red.morale < 1.0


def test_suppression_lowers_morale_even_without_losses(config):
    game_map = GameMap.filled(config.map_size)
    blue, red = make_pair(config)
    red.morale = 1.0
    # Стрельба с нулевым ожиданием потерь, но попадающая под определение «под огнём».
    result = combat.FireResult("blue-1", "red-1", 0.001, 0)
    combat.apply_results([result], {"blue-1": blue, "red-1": red}, config, np.random.default_rng(1))
    assert red.morale < 1.0


def test_state_becomes_routed_on_low_morale(config):
    game_map = GameMap.filled(config.map_size)
    blue, red = make_pair(config)
    red.morale = config.rout_morale_threshold - 0.01
    events = combat.update_squad_status({"blue-1": blue, "red-1": red}, config)
    assert red.state is SquadState.ROUTED
    assert any("отступление" in event for event in events)


def test_state_becomes_destroyed_at_zero_strength(config):
    game_map = GameMap.filled(config.map_size)
    blue, red = make_pair(config, size=2)
    red.apply_casualties(2, config, np.random.default_rng(1))
    combat.update_squad_status({"blue-1": blue, "red-1": red}, config)
    assert red.state is SquadState.DESTROYED


def test_fatigue_grows_when_moving_and_recovers(config):
    blue, red = make_pair(config)
    squads = {"blue-1": blue, "red-1": red}
    combat.update_fatigue(squads, config, moving_ids={"blue-1"})
    assert blue.fatigue > 0.0
    assert red.fatigue == 0.0
    for _ in range(50):
        combat.update_fatigue(squads, config, moving_ids=set())
    assert blue.fatigue == 0.0


def test_fire_at_unknown_contact_is_rejected_by_world(config):
    """Ключевое требование: нельзя стрелять по id, не имея контакта."""
    from simulation.actions import Action

    world = build_scenario("A", seed=1, config=config)
    result = world.step({"blue-1": Action.fire_at("red-1")})
    assert "blue-1" in result.rejected_actions
    assert world.squads["red-1"].strength == world.squads["red-1"].max_size
    assert world.squads["blue-1"].ammo == config.ammo_start


def test_fire_at_known_contact_is_executed(config):
    from simulation.actions import Action

    world = build_scenario("A", seed=1, config=config)
    blue = world.squads["blue-1"]
    red = world.squads["red-1"]
    # Ставим отделения в контакт и обновляем обнаружение.
    blue.position = np.array([10.0, 25.0])
    red.position = np.array([16.0, 25.0])
    world.step({})
    assert "red-1" in blue.contacts
    result = world.step({"blue-1": Action.fire_at("red-1")})
    assert "blue-1" not in result.rejected_actions
    assert blue.ammo < config.ammo_start


def test_destroyed_squad_ignores_actions(config):
    from simulation.actions import Action

    world = build_scenario("A", seed=1, config=config)
    blue = world.squads["blue-1"]
    blue.apply_casualties(blue.max_size, config, np.random.default_rng(1))
    result = world.step({"blue-1": Action.move_to((20.0, 25.0))})
    assert "blue-1" in result.rejected_actions
