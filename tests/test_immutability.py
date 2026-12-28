"""Тесты неизменяемости SquadView и SimConfig (CP1.4).

Внешняя политика получает SquadView и не должна иметь ни одного способа
изменить внутреннее состояние World: ни конфигурацию, ни сетку карты, ни
контакты, ни приказ.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError, fields

import numpy as np
import pytest

from simulation.config import SimConfig
from simulation.scenarios import build_scenario
from simulation.view import ContactView, OrderView, SquadView


# --- SimConfig -------------------------------------------------------------


def test_sim_config_has_only_immutable_field_values():
    """В SimConfig нет словарей, списков, множеств и массивов."""
    config = SimConfig.load()
    mutable = (dict, list, set, bytearray)
    for field_info in fields(SimConfig):
        value = getattr(config, field_info.name)
        assert not isinstance(value, mutable), (
            f"поле {field_info.name} изменяемого типа {type(value).__name__}"
        )
        assert isinstance(value, (int, float, bool)), (
            f"поле {field_info.name} неожиданного типа {type(value).__name__}"
        )


def test_config_cannot_be_mutated_through_view(config):
    world = build_scenario("A", seed=1, config=config)
    view = world.view_for("blue-1")

    # Снимок конфигурации отделён от конфигурации мира (одна копия на мир)...
    assert view.config is not world.config
    assert view.config == world.config
    # ...обычная запись запрещена frozen=True...
    with pytest.raises(FrozenInstanceError):
        view.config.map_size = 10  # type: ignore[misc]
    assert world.config.map_size == config.map_size


def test_low_level_config_mutation_does_not_affect_world(config):
    """Даже object.__setattr__ по снимку не меняет конфигурацию симуляции."""
    world = build_scenario("A", seed=1, config=config)
    view = world.view_for("blue-1")

    object.__setattr__(view.config, "map_size", 99)
    assert view.config.map_size == 99  # испорчен только снимок
    assert world.config.map_size == config.map_size  # мир не затронут
    assert world.map.size == config.map_size


def test_config_has_no_mutable_nested_containers(config):
    """У конфигурации нет __dict__ и изменяемых вложенных структур."""
    world = build_scenario("A", seed=1, config=config)
    view = world.view_for("blue-1")

    assert not hasattr(view.config, "__dict__")
    with pytest.raises(TypeError):
        vars(view.config)  # slots=True: обход через vars() закрыт

    mutable = (dict, list, set, bytearray)
    for field_info in fields(SimConfig):
        value = getattr(view.config, field_info.name)
        assert not isinstance(value, mutable), (
            f"config.{field_info.name} — изменяемый контейнер"
        )


# --- grid ------------------------------------------------------------------


def test_forced_writeable_grid_does_not_touch_world(config):
    """Даже если снять writeable-флаг, это копия: мир остаётся прежним."""
    world = build_scenario("C", seed=2, config=config)
    view = world.view_for("blue-1")
    original = world.map.grid.copy()

    assert not view.grid.flags.writeable
    view.grid.flags.writeable = True  # защита «мягкая», но копия своя
    view.grid[0, 0] = 5

    assert np.array_equal(world.map.grid, original)
    assert view.grid is not world.map.grid


def test_new_view_after_grid_tampering_is_clean(config):
    world = build_scenario("C", seed=2, config=config)
    view = world.view_for("blue-1")
    view.grid.flags.writeable = True
    view.grid[:] = 0

    fresh = world.view_for("blue-1")
    assert np.array_equal(fresh.grid, world.map.grid)


# --- контакты, приказ, кортежи --------------------------------------------


def _view_with_contact(config):
    world = build_scenario("A", seed=1, config=config)
    world.squads["blue-1"].position = np.array([10.0, 25.0])
    world.squads["red-1"].position = np.array([15.0, 25.0])
    world.step({})
    view = world.view_for("blue-1")
    assert view.contacts
    return world, view


def test_contacts_are_frozen_and_not_aliased(config):
    world, view = _view_with_contact(config)
    contact = view.contacts[0]
    squad_contact = world.squads["blue-1"].contacts["red-1"]

    assert isinstance(contact, ContactView)
    assert contact is not squad_contact
    assert isinstance(contact.position, tuple)
    with pytest.raises(FrozenInstanceError):
        contact.position = (0.0, 0.0)  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        contact.squad_id = "other"  # type: ignore[misc]
    with pytest.raises(TypeError):
        view.contacts[0] = contact  # type: ignore[index]


def test_order_view_is_frozen(config):
    world = build_scenario("B", seed=1, config=config)
    view = world.view_for("blue-1")
    assert isinstance(view.order, OrderView)
    assert isinstance(view.order.objective, tuple)
    with pytest.raises(FrozenInstanceError):
        view.order.kind = view.order.kind  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        view.order.objective = (0.0, 0.0)  # type: ignore[misc]


def test_scalar_and_tuple_fields_are_detached_from_squad(config):
    world = build_scenario("A", seed=1, config=config)
    blue = world.squads["blue-1"]
    view = world.view_for("blue-1")

    assert isinstance(view.position, tuple)
    assert isinstance(view.path, tuple)
    assert isinstance(view.objectives, tuple)
    assert isinstance(view.spawn, tuple)

    blue.position = np.array([1.0, 2.0])
    blue.morale = 0.01
    assert view.position == (6.0, 24.5)
    assert view.morale != 0.01


def test_squad_view_has_no_world_or_squad_objects(config):
    world = build_scenario("A", seed=1, config=config)
    view = world.view_for("blue-1")
    field_names = set(SquadView.__dataclass_fields__)
    assert "world" not in field_names
    assert "squads" not in field_names
    # Ни одно поле не ссылается на объект Squad или World напрямую.
    for name in field_names:
        value = getattr(view, name)
        assert type(value).__name__ not in {"World", "Squad"}
