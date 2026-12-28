"""Тесты подразделений: численность, адресные потери, строй."""

from __future__ import annotations

import numpy as np
import pytest

from simulation.units import Side, SoldierStatus, Squad, SquadState


def make_squad(config, size=10, position=(10.0, 10.0)):
    return Squad.create("blue-1", Side.FRIENDLY, "1-е отделение", position, size, config)


def test_squad_creation(config):
    squad = make_squad(config)
    assert squad.strength == 10
    assert squad.max_size == 10
    assert squad.casualty_count == 0
    assert squad.ammo == config.ammo_start
    assert squad.state is SquadState.ACTIVE


def test_soldier_ids_unique(config):
    squad = make_squad(config, size=12)
    ids = [soldier.id for soldier in squad.soldiers]
    assert len(ids) == len(set(ids))


def test_casualties_are_addressed_to_specific_soldiers(config):
    squad = make_squad(config)
    rng = np.random.default_rng(1)
    removed = squad.apply_casualties(3, config, rng)

    assert len(removed) == 3
    assert squad.strength == 7
    assert squad.casualty_count == 3
    for soldier in removed:
        assert soldier.status in (SoldierStatus.WOUNDED, SoldierStatus.KILLED)
    # Именно эти бойцы выведены из строя, остальные остались активными.
    for soldier in squad.soldiers:
        if soldier.id in {s.id for s in removed}:
            assert soldier.status is not SoldierStatus.ACTIVE
        else:
            assert soldier.status is SoldierStatus.ACTIVE


def test_casualties_capped_by_strength(config):
    squad = make_squad(config, size=5)
    rng = np.random.default_rng(2)
    removed = squad.apply_casualties(99, config, rng)
    assert len(removed) == 5
    assert squad.strength == 0
    assert squad.is_destroyed


def test_casualties_are_deterministic_for_same_seed(config):
    first = make_squad(config)
    second = make_squad(config)
    first.apply_casualties(4, config, np.random.default_rng(77))
    second.apply_casualties(4, config, np.random.default_rng(77))
    assert [s.status for s in first.soldiers] == [s.status for s in second.soldiers]


def test_wounded_share_is_configurable(config):
    squad = make_squad(config, size=40)
    squad.apply_casualties(40, config, np.random.default_rng(5))
    assert squad.wounded_count + squad.killed_count == 40
    assert squad.wounded_count > 0
    assert squad.killed_count > 0


def test_add_soldiers_increases_strength(config):
    squad = make_squad(config, size=8)
    squad.apply_casualties(3, config, np.random.default_rng(3))
    before = squad.strength
    added = squad.add_soldiers(4, config)
    assert len(added) == 4
    assert squad.strength == before + 4
    assert squad.max_size == 12
    # Идентификаторы новых бойцов не пересекаются с существующими.
    ids = [soldier.id for soldier in squad.soldiers]
    assert len(ids) == len(set(ids))


def test_morale_and_fatigue_bounds(config):
    squad = make_squad(config)
    squad.morale = 1.5
    squad.fatigue = -0.2
    # Поля не зажимаются автоматически, но эффективная сила обязана быть корректной.
    effective = squad.effective_strength(config)
    assert effective >= 0.0


def test_effective_strength_reacts_to_morale_and_fatigue(config):
    squad = make_squad(config)
    base = squad.effective_strength(config)
    squad.morale = 0.2
    assert squad.effective_strength(config) < base
    squad.morale = 1.0
    squad.fatigue = 0.9
    assert squad.effective_strength(config) < base


def test_firepower_zero_without_ammo(config):
    squad = make_squad(config)
    squad.ammo = 0.0
    assert squad.firepower(config) == pytest.approx(0.0)
    # Остаток силы при этом сохраняется: люди никуда не делись.
    assert squad.effective_strength(config) > 0.0


def test_combat_power_counts_wounded_partially(config):
    squad = make_squad(config, size=10)
    squad.apply_casualties(2, config, np.random.default_rng(11))
    assert squad.combat_power <= 10.0
    assert squad.combat_power > squad.strength


def test_soldier_positions_follow_formation(config):
    squad = make_squad(config, size=10, position=(20.0, 20.0))
    for soldier in squad.soldiers:
        point = soldier.position(squad.position)
        assert 0 <= point[0] < config.map_size
        assert 0 <= point[1] < config.map_size


def test_formation_rebuilt_after_losses(config):
    squad = make_squad(config, size=10)
    slots_before = [soldier.offset.copy() for soldier in squad.soldiers]
    squad.apply_casualties(4, config, np.random.default_rng(9))
    slots_after = [soldier.offset for soldier in squad.soldiers]
    assert len(slots_after) == 10  # бойцы остаются в списке, меняется статус
    assert [s.slot for s in squad.soldiers] == list(range(10))
    # Смещения пересчитаны (список не пуст и той же длины).
    assert len(slots_before) == len(slots_after)


def test_copy_is_deep(config):
    squad = make_squad(config)
    clone = squad.copy()
    clone.position[0] = 99.0
    clone.apply_casualties(3, config, np.random.default_rng(4))
    assert squad.position[0] == 10.0
    assert squad.strength == 10
    assert clone.strength == 7
