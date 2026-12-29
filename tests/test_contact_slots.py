"""Тесты CP6: ContactSlotTable, стабильные слоты и мультиотрядный env."""

from __future__ import annotations

import numpy as np
import pytest

from environment.action_space import (
    action_mask,
    decode_index,
    encode_index,
)
from environment.contact_slots import ContactSlotTable
from environment.gym_env import TacticalEnv
from environment.observations import CONTACT_FIELDS, observation_spec, observe
from simulation.actions import Action
from simulation.map import GameMap
from simulation.units import Side, Squad
from simulation.world import World

FIRE_BASE = 5004
CONTACT_START = sum(
    size
    for name, size in observation_spec(1)["layout"].items()
    if name != "contacts"
)


def make_multi_world(config, include_red_zero: bool = True) -> World:
    """Эквивалентный тестовый World: 2 синих + 5 (или 6) красных отделений."""
    game_map = GameMap.filled(config.map_size)
    squads = [
        Squad.create("blue-1", Side.FRIENDLY, "синие-1", (10.0, 25.0), 5, config),
        Squad.create("blue-2", Side.FRIENDLY, "синие-2", (10.0, 10.0), 5, config),
    ]
    positions = {
        "red-1": (14.0, 25.0),
        "red-2": (18.0, 25.0),
        "red-3": (14.0, 20.0),
        "red-4": (18.0, 30.0),
        "red-5": (20.0, 25.0),
    }
    if include_red_zero:
        positions["red-0"] = (45.0, 45.0)  # скрыт за пределами обзора
    for squad_id, position in positions.items():
        squads.append(
            Squad.create(squad_id, Side.ENEMY, squad_id, position, 5, config)
        )
    return World(game_map, squads, config, seed=1, max_ticks=300)


def prepared_world_and_view(config):
    world = make_multi_world(config)
    world.step({})  # обнаружение: blue-1 видит red-1..red-5
    view = world.view_for("blue-1")
    return world, view


def _contact_block(vector: np.ndarray) -> np.ndarray:
    return vector[CONTACT_START:CONTACT_START + 4 * CONTACT_FIELDS]


# --- таблица слотов ----------------------------------------------------------


def test_initial_assignment_is_by_squad_id_not_distance(config):
    world, view = prepared_world_and_view(config)
    # Сортировка visible_contacts по дистанции отличается от порядка по id.
    assert [c.squad_id for c in view.visible_contacts()] == [
        "red-1", "red-3", "red-2", "red-4", "red-5",
    ]
    table = ContactSlotTable()
    table.update(view)
    assert table.slots == ("red-1", "red-2", "red-3", "red-4")
    assert table.waiting == ("red-5",)
    assert table.slot_of("red-3") == 2
    assert table.slot_of("red-5") is None
    assert table.is_waiting("red-5")
    assert not table.is_waiting("red-1")
    contacts = table.slot_contacts(view)
    assert len(contacts) == 4
    assert [c.squad_id for c in contacts] == ["red-1", "red-2", "red-3", "red-4"]


def test_slots_do_not_change_when_distances_change(config):
    world, view = prepared_world_and_view(config)
    table = ContactSlotTable()
    table.update(view)
    blue = world.squads["blue-1"]
    # Меняем дистанции: red-2 дальше всех, red-4 ближе всех.
    world.squads["red-2"].position = np.array([25.0, 25.0])
    world.squads["red-4"].position = np.array([12.0, 30.0])
    world.step({})
    new_view = world.view_for("blue-1")
    order = [c.squad_id for c in new_view.visible_contacts()]
    assert order.index("red-4") < order.index("red-2")
    table.update(new_view)
    assert table.slots == ("red-1", "red-2", "red-3", "red-4")
    assert table.waiting == ("red-5",)
    contacts = table.slot_contacts(new_view)
    assert contacts[1].position == pytest.approx((25.0, 25.0))
    assert contacts[3].position == pytest.approx((12.0, 30.0))
    # Контакты в слотах — свежие (позиции обновлены разведкой).
    assert contacts[1].squad_id == "red-2"
    assert blue.contacts["red-2"].last_seen_tick == world.tick


def test_slot_freed_only_after_age_exceeds_contact_memory(config):
    world, view = prepared_world_and_view(config)
    table = ContactSlotTable()
    table.update(view)
    blue = world.squads["blue-1"]
    contact = blue.contacts["red-2"]
    # age == contact_memory: контакт ещё видим, слот сохраняется.
    contact.last_seen_tick = world.tick - config.contact_memory
    boundary_view = world.view_for("blue-1")
    assert "red-2" in [c.squad_id for c in boundary_view.visible_contacts()]
    table.update(boundary_view)
    assert table.slots == ("red-1", "red-2", "red-3", "red-4")
    assert table.waiting == ("red-5",)
    # age > contact_memory: слот освобождается, ожидающий red-5 его занимает.
    contact.last_seen_tick = world.tick - config.contact_memory - 1
    expired_view = world.view_for("blue-1")
    assert "red-2" not in [c.squad_id for c in expired_view.visible_contacts()]
    table.update(expired_view)
    assert table.slots == ("red-1", "red-5", "red-3", "red-4")
    assert table.waiting == ()
    assert table.slot_of("red-2") is None
    assert table.slot_of("red-5") == 1
    contacts = table.slot_contacts(expired_view)
    assert contacts[1].squad_id == "red-5"
    assert all(contact is not None for contact in contacts)


def test_natural_aging_frees_slot_exactly_after_memory_ticks(config):
    world = make_multi_world(config)
    world.step({})
    table = ContactSlotTable()
    blue = world.squads["blue-1"]
    table.update(world.view_for("blue-1"))
    assert "red-2" in table.slots
    # red-2 уходит из обзора; контакт стареет реальными тиками World.
    world.squads["red-2"].position = np.array([45.0, 45.0])
    last_seen = world.tick  # тик, на котором red-2 видели в последний раз
    while world.tick - last_seen < config.contact_memory:
        world.step({})
        table.update(world.view_for("blue-1"))
        assert table.slot_of("red-2") == 1  # age <= contact_memory
    assert world.tick - last_seen == config.contact_memory
    assert blue.contacts["red-2"].last_seen_tick == last_seen
    # Следующий тик: age = contact_memory + 1 -> слот освобождён.
    world.step({})
    table.update(world.view_for("blue-1"))
    assert world.tick - last_seen == config.contact_memory + 1
    assert table.slot_of("red-2") is None
    assert table.slots == ("red-1", "red-5", "red-3", "red-4")
    assert table.waiting == ()


def test_waiting_queue_is_fifo_and_ignores_id_priority(config):
    world = make_multi_world(config)
    world.step({})
    blue = world.squads["blue-1"]
    table = ContactSlotTable()
    view = world.view_for("blue-1")
    table.update(view)
    assert table.slots == ("red-1", "red-2", "red-3", "red-4")
    assert table.waiting == ("red-5",)

    # Новый контакт red-0 (id меньше red-5) появляется позже и встаёт в конец.
    world.squads["red-0"].position = np.array([12.0, 22.0])
    world.step({})
    view = world.view_for("blue-1")
    assert "red-0" in [c.squad_id for c in view.visible_contacts()]
    table.update(view)
    assert table.slots == ("red-1", "red-2", "red-3", "red-4")
    assert table.waiting == ("red-5", "red-0")

    # Освобождается слот 2 (red-3) -> его получает первый в очереди (red-5).
    blue.contacts["red-3"].last_seen_tick = world.tick - config.contact_memory - 1
    view = world.view_for("blue-1")
    table.update(view)
    assert table.slots == ("red-1", "red-2", "red-5", "red-4")
    assert table.waiting == ("red-0",)

    # Освобождается слот 0 (red-1) -> его получает red-0 (наименьший свободный).
    blue.contacts["red-1"].last_seen_tick = world.tick - config.contact_memory - 1
    view = world.view_for("blue-1")
    table.update(view)
    assert table.slots == ("red-0", "red-2", "red-5", "red-4")
    assert table.waiting == ()


def test_table_reset_clears_slots_and_waiting(config):
    world, view = prepared_world_and_view(config)
    table = ContactSlotTable()
    table.update(view)
    assert table.slots != (None, None, None, None)
    table.reset()
    assert table.slots == (None, None, None, None)
    assert table.waiting == ()
    assert table.slot_of("red-1") is None
    assert table.slot_contacts(view) == (None, None, None, None)
    with pytest.raises(ValueError):
        ContactSlotTable(capacity=0)


# --- единый порядок слотов: observe / mask / decode / encode -----------------


def test_codec_and_observation_share_slot_order(config):
    world, view = prepared_world_and_view(config)
    table = ContactSlotTable()
    table.update(view)
    slots = table.slot_contacts(view)
    assert table.slots == ("red-1", "red-2", "red-3", "red-4")

    # decode_index: слот 1 — red-2 (таблица), а не red-3 (легаси по дистанции).
    legacy = view.visible_contacts()
    assert legacy[1].squad_id == "red-3"
    assert decode_index(FIRE_BASE + 1, view).target_squad == "red-3"
    for slot, squad_id in enumerate(table.slots):
        assert decode_index(
            FIRE_BASE + slot, view, contact_slots=slots
        ) == Action.fire_at(squad_id)
        assert encode_index(
            Action.fire_at(squad_id), view, contact_slots=slots
        ) == FIRE_BASE + slot

    # Ожидающий контакт (red-5) по слоту недоступен.
    with pytest.raises(ValueError):
        encode_index(Action.fire_at("red-5"), view, contact_slots=slots)

    # Маска FIRE_AT использует те же слоты (все 4 в пределах engage_range).
    mask = action_mask(view, contact_slots=slots)
    assert mask[FIRE_BASE:FIRE_BASE + 4].tolist() == [True, True, True, True]

    # Слот с дырой: None -> маска False, decode/encode/observe согласованы.
    hole = (slots[0], None, slots[2], slots[3])
    mask_hole = action_mask(view, contact_slots=hole)
    assert mask_hole[FIRE_BASE:FIRE_BASE + 4].tolist() == [True, False, True, True]
    with pytest.raises(ValueError):
        decode_index(FIRE_BASE + 1, view, contact_slots=hole)
    with pytest.raises(ValueError):
        encode_index(Action.fire_at("red-2"), view, contact_slots=hole)

    # Наблюдение: контактный блок в порядке слотов (v1 и v2).
    v1 = observe(view, version=1, contact_slots=slots)
    v2 = observe(view, version=2, contact_slots=slots)
    assert np.array_equal(v1, v2[:57])
    block = _contact_block(v2)
    scale = max(view.map_size - 1, 1)
    for slot, squad_id in enumerate(table.slots):
        contact = view.contact_for(squad_id)
        base = slot * CONTACT_FIELDS
        assert block[base + 0] == pytest.approx(1.0)
        assert block[base + 1] == pytest.approx(
            np.clip((contact.position[0] - view.position[0]) / scale, -1.0, 1.0)
        )
        assert block[base + 2] == pytest.approx(
            np.clip((contact.position[1] - view.position[1]) / scale, -1.0, 1.0)
        )
    # Слот 1 в v2 — red-2 (dx = +8/49), а не red-3 (dx = +4/49, dy = -5/49).
    assert block[7 + 1] == pytest.approx(8.0 / 49.0)
    assert block[7 + 2] == pytest.approx(0.0)
    # Слот с дырой пуст в наблюдении.
    v2_hole = observe(view, version=2, contact_slots=hole)
    hole_block = _contact_block(v2_hole)
    assert np.all(hole_block[7:14] == 0.0)
    # Окно и дедлайн от порядка слотов не зависят.
    assert np.array_equal(v2[57:], observe(view, version=2)[57:])

    for bad in (slots[:3], slots + (slots[0],)):
        with pytest.raises(ValueError):
            action_mask(view, contact_slots=bad)
        with pytest.raises(ValueError):
            decode_index(FIRE_BASE, view, contact_slots=bad)
        with pytest.raises(ValueError):
            encode_index(Action.fire_at("red-1"), view, contact_slots=bad)
        with pytest.raises(ValueError):
            observe(view, version=2, contact_slots=bad)


# --- TacticalEnv + мультиотрядный World --------------------------------------


def test_env_multi_squad_slots_aging_and_firing(config):
    world = make_multi_world(config)
    env = TacticalEnv(
        "symmetric",
        seed=1,
        config=config,
        squad_id="blue-1",
        opponent_sources={},
        frame_skip=1,
        world=world,
    )
    obs, _ = env.reset(seed=1)
    assert obs.shape == (352,)
    assert env.contact_slots.slots == (None, None, None, None)
    assert np.all(_contact_block(obs) == 0.0)

    # Тик 1: обнаружение red-1..red-5, early break по новому контакту.
    obs, _, terminated, truncated, info = env.step(0)
    assert not terminated and not truncated
    assert info["early_break"] == ("new_contact",)
    assert env.contact_slots.slots == ("red-1", "red-2", "red-3", "red-4")
    assert env.contact_slots.waiting == ("red-5",)
    block = _contact_block(obs)
    assert [block[k * CONTACT_FIELDS] for k in range(4)] == [1.0, 1.0, 1.0, 1.0]
    assert block[7 + 1] == pytest.approx(8.0 / 49.0)   # слот 1 = red-2 (dx=+8)
    assert block[7 + 2] == pytest.approx(0.0)
    mask = env.action_masks()
    assert mask[FIRE_BASE:FIRE_BASE + 4].tolist() == [True, True, True, True]

    # Дистанции меняются: red-2 уходит на 15 клеток (вне огня), red-4 ближе.
    ev = env.world
    ev.squads["red-2"].position = np.array([25.0, 25.0])
    ev.squads["red-4"].position = np.array([12.0, 30.0])
    obs, _, _, _, info = env.step(0)
    assert info["early_break"] == ()
    assert env.contact_slots.slots == ("red-1", "red-2", "red-3", "red-4")
    assert env.contact_slots.waiting == ("red-5",)
    mask = env.action_masks()
    assert mask[FIRE_BASE:FIRE_BASE + 4].tolist() == [True, False, True, True]
    block = _contact_block(obs)
    assert block[7 + 1] == pytest.approx(15.0 / 49.0)  # слот 1 всё ещё red-2

    # red-2 уходит из обзора и его контакт устаревает (age > contact_memory).
    ev.squads["red-2"].position = np.array([45.0, 45.0])
    ev.squads["blue-1"].contacts["red-2"].last_seen_tick = (
        ev.tick - config.contact_memory - 1
    )
    mask = env.action_masks()  # синхронизация таблицы в момент маски
    assert env.contact_slots.slots == ("red-1", "red-5", "red-3", "red-4")
    assert env.contact_slots.waiting == ()
    assert mask[FIRE_BASE:FIRE_BASE + 4].tolist() == [True, True, True, True]

    # Наблюдение следующего шага показывает в слоте 1 уже red-5 (dx=+10).
    obs, _, _, _, info = env.step(0)
    assert env.contact_slots.slots == ("red-1", "red-5", "red-3", "red-4")
    block = _contact_block(obs)
    assert block[7 + 0] == pytest.approx(1.0)
    assert block[7 + 1] == pytest.approx(10.0 / 49.0)
    assert block[7 + 2] == pytest.approx(0.0)

    # FIRE_AT слота 1 стреляет по red-5 (единый порядок слотов в decode_index).
    blue = ev.squads["blue-1"]
    ammo_before = blue.ammo
    obs, reward, terminated, truncated, info = env.step(FIRE_BASE + 1)
    assert blue.firing_target == "red-5"
    assert blue.ammo == pytest.approx(ammo_before - config.ammo_per_burst)
    assert env.contact_slots.slots == ("red-1", "red-5", "red-3", "red-4")

    # reset очищает таблицу слотов.
    obs, _ = env.reset(seed=1)
    assert env.contact_slots.slots == (None, None, None, None)
    assert env.contact_slots.waiting == ()
    assert np.all(_contact_block(obs) == 0.0)
