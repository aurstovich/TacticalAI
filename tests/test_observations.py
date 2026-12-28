"""Тесты вектора наблюдения: форма, границы, раскладка."""

from __future__ import annotations

import numpy as np
import pytest

from environment.observations import (
    CONTACT_FIELDS,
    observation_size,
    observation_spec,
    observe,
)
from environment.actions import MAX_CONTACT_SLOTS
from simulation.actions import Posture
from simulation.orders import Order, OrderKind
from simulation.scenarios import build_scenario
from simulation.units import Side, Squad, SquadState


def test_observation_length_matches_spec():
    world = build_scenario("A", seed=1)
    vector = observe(world.view_for("blue-1"))
    assert vector.shape == (observation_size(),)
    assert vector.dtype == np.float32


def test_observation_values_within_bounds():
    world = build_scenario("C", seed=4)
    for _ in range(10):
        world.step({})
    for squad_id in world.squads:
        vector = observe(world.view_for(squad_id))
        assert np.all(vector >= -1.0) and np.all(vector <= 1.0)


def test_spec_matches_observation():
    spec = observation_spec()
    assert spec["shape"] == (observation_size(),)
    assert sum(spec["layout"].values()) == observation_size()


def test_contact_slots_are_zero_when_no_contacts(config):
    world = build_scenario("A", seed=1, config=config)
    view = world.view_for("blue-1")
    assert view.visible_contacts() == ()
    vector = observe(view)
    contact_block = vector[-MAX_CONTACT_SLOTS * CONTACT_FIELDS:]
    assert np.all(contact_block == 0.0)


def test_contact_slots_filled_when_enemy_visible(config):
    world = build_scenario("A", seed=1, config=config)
    blue = world.squads["blue-1"]
    red = world.squads["red-1"]
    blue.position = np.array([10.0, 25.0])
    red.position = np.array([15.0, 25.0])
    world.step({})
    view = world.view_for("blue-1")
    assert view.visible_contacts()
    vector = observe(view)
    contact_block = vector[-MAX_CONTACT_SLOTS * CONTACT_FIELDS:]
    first_slot = contact_block[:CONTACT_FIELDS]
    assert first_slot[0] == pytest.approx(1.0)
    assert first_slot[1] > 0.0  # противник восточнее
    assert first_slot[3] > 0.0


def test_order_one_hot_sums_to_one(config):
    world = build_scenario("B", seed=1, config=config)
    view = world.view_for("blue-1")
    assert view.order is not None
    vector = observe(view)
    layout = observation_spec()["layout"]
    start = layout["position"] + layout["terrain_one_hot"] + layout["self_stats"]
    order_block = vector[start:start + layout["order_one_hot"]]
    assert order_block.sum() == pytest.approx(1.0)


def test_state_and_posture_one_hot(config):
    world = build_scenario("A", seed=1, config=config)
    view = world.view_for("blue-1")
    vector = observe(view)
    layout = observation_spec()["layout"]
    state_start = (
        layout["position"]
        + layout["terrain_one_hot"]
        + layout["self_stats"]
        + layout["order_one_hot"]
        + layout["order_present"]
    )
    state_block = vector[state_start:state_start + layout["state_one_hot"]]
    assert state_block.sum() == pytest.approx(1.0)
    posture_start = state_start + layout["state_one_hot"]
    posture_block = vector[posture_start:posture_start + layout["posture_one_hot"]]
    assert posture_block.sum() == pytest.approx(1.0)


def test_observation_changes_when_own_state_changes(config):
    world = build_scenario("A", seed=1, config=config)
    before = observe(world.view_for("blue-1"))
    world.squads["blue-1"].morale = 0.42
    after = observe(world.view_for("blue-1"))
    assert not np.array_equal(before, after)


def test_no_contacts_means_no_enemy_coordinates(config):
    """Без контактов в векторе не должно быть координат противника."""
    world = build_scenario("A", seed=1, config=config)
    vector = observe(world.view_for("blue-1"))
    # Весь блок контактов обязан быть нулевым: ни позиции, ни силы врага.
    contact_block = vector[-MAX_CONTACT_SLOTS * CONTACT_FIELDS:]
    assert np.all(contact_block == 0.0)
