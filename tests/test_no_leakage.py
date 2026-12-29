"""Тесты отсутствия утечки информации о противнике.

Три независимых способа проверки:
  1) сигнатурный — observe принимает только SquadView, нет импорта World;
  2) ловушка — доступ к world.squads приводит к исключению, observe не падает;
  3) поведенческий — скрытое перемещение врага не меняет вектор наблюдения.
"""

from __future__ import annotations

import ast
import inspect
import pathlib

import numpy as np
import pytest

from environment.observations import observe
from simulation.scenarios import build_scenario
from simulation.view import SquadView


def test_observe_signature_takes_only_view():
    signature = inspect.signature(observe)
    parameters = list(signature.parameters)
    # CP6: observe(view, version=1, *, contact_slots=None); по умолчанию v1.
    assert parameters[:2] == ["view", "version"]
    assert set(parameters) <= {"view", "version", "contact_slots"}
    annotation = signature.parameters["view"].annotation
    assert annotation in (SquadView, "SquadView")
    assert signature.parameters["version"].default == 1


def test_observations_module_does_not_import_world():
    path = pathlib.Path(__file__).resolve().parent.parent / "environment" / "observations.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert "simulation.world" not in node.module
            assert node.module != "simulation"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "simulation.world"


class ExplodingSquads:
    """Объект-ловушка: любое обращение к скрытому состоянию — провал теста."""

    def __getattr__(self, name):
        raise AssertionError(f"наблюдение обратилось к скрытому состоянию: {name}")

    def __getitem__(self, key):
        raise AssertionError(f"наблюдение обратилось к скрытому состоянию по ключу {key}")

    def __iter__(self):
        raise AssertionError("наблюдение перебирало скрытое состояние мира")

    def __len__(self):
        raise AssertionError("наблюдение запрашивало размер скрытого состояния")


def test_observation_does_not_touch_hidden_world_state(config):
    world = build_scenario("A", seed=1, config=config)
    view = world.view_for("blue-1")

    # Подменяем истинное состояние ловушкой: снимок уже сделан и обязан
    # быть самодостаточным.
    original = world.squads
    world.squads = ExplodingSquads()
    try:
        vector = observe(view)
    finally:
        world.squads = original

    assert vector.shape == (len(vector),)
    assert np.all(np.isfinite(vector))


def test_squad_view_has_no_reference_to_world_or_squads():
    view_fields = set(SquadView.__dataclass_fields__)
    assert "world" not in view_fields
    assert "squads" not in view_fields
    assert "contacts" in view_fields


def test_view_is_immutable():
    world = build_scenario("A", seed=1)
    view = world.view_for("blue-1")
    with pytest.raises(Exception):
        view.morale = 0.1
    with pytest.raises(Exception):
        view.position = (1.0, 1.0)


def test_view_grid_is_read_only_copy():
    world = build_scenario("C", seed=2)
    view = world.view_for("blue-1")
    assert not view.grid.flags.writeable
    with pytest.raises(ValueError):
        view.grid[0, 0] = 5
    # Изменение карты мира не меняет уже выданный снимок.
    snapshot = view.grid.copy()
    world.map.set_terrain((0, 0), 5 if int(world.map.grid[0, 0]) != 5 else 4)
    assert np.array_equal(view.grid, snapshot)


def test_view_contacts_do_not_alias_squad_contacts():
    world = build_scenario("A", seed=1)
    blue = world.squads["blue-1"]
    red = world.squads["red-1"]
    blue.position = np.array([10.0, 25.0])
    red.position = np.array([15.0, 25.0])
    world.step({})

    view = world.view_for("blue-1")
    assert view.contacts
    before = view.contacts[0].position
    blue.contacts["red-1"].position[0] = 99.0
    assert view.contacts[0].position == before


def test_hidden_enemy_movement_does_not_change_observation(config):
    """Поведенческий тест: враг вне обзора двигается — вектор тот же."""
    world = build_scenario("A", seed=1, config=config)
    blue = world.squads["blue-1"]
    red = world.squads["red-1"]
    # Ставим врага далеко, за пределами обзора и контакта.
    red.position = np.array([45.0, 45.0])
    blue.position = np.array([5.0, 5.0])
    world.step({})
    assert "red-1" not in blue.contacts

    before = observe(world.view_for("blue-1")).copy()

    # Двигаем скрытого врага по его территории.
    red.position = np.array([40.0, 47.0])
    world.step({})
    assert "red-1" not in blue.contacts

    after = observe(world.view_for("blue-1"))
    assert np.array_equal(before, after)


def test_hidden_enemy_casualties_do_not_change_observation(config):
    """Даже потери скрытого противника не должны просачиваться в наблюдение."""
    world = build_scenario("A", seed=1, config=config)
    blue = world.squads["blue-1"]
    red = world.squads["red-1"]
    red.position = np.array([45.0, 45.0])
    blue.position = np.array([5.0, 5.0])
    world.step({})
    before = observe(world.view_for("blue-1")).copy()

    red.apply_casualties(3, config, np.random.default_rng(1))
    after = observe(world.view_for("blue-1"))
    assert np.array_equal(before, after)


def test_visible_enemy_movement_does_change_observation(config):
    """Обратная проверка: видимый враг обязан влиять на вектор."""
    world = build_scenario("A", seed=1, config=config)
    blue = world.squads["blue-1"]
    red = world.squads["red-1"]
    blue.position = np.array([10.0, 25.0])
    red.position = np.array([15.0, 25.0])
    world.step({})
    before = observe(world.view_for("blue-1")).copy()

    red.position = np.array([18.0, 25.0])
    world.step({})
    after = observe(world.view_for("blue-1"))
    assert not np.array_equal(before, after)
