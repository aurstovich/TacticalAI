"""Компактное дискретное пространство действий (CP4).

Плоское ``Discrete(S)`` с «рваным» кодированием: у каждого типа действия
только его собственные параметры, поэтому дубликатов нет по построению.

Для карты N×N и K слотов контактов индексы распределены так::

    0                    HOLD
    1 .. N²              MOVE_TO,     cell = index - MOVE_BASE
    N²+1 .. N²+3         SET_POSTURE, posture = index - POSTURE_BASE
    N²+4 .. 2·N²+3       WITHDRAW_TO, cell = index - WITHDRAW_BASE
    2·N²+4 .. 2·N²+3+K   FIRE_AT,     slot = index - FIRE_BASE

Клетка кодируется числом ``cell = y * N + x`` (порядок ``SquadView.grid[y, x]``).
Размер пространства: ``S(N, K) = 2·N² + 1 + |Posture| + K``; при N=50, K=4
это 5 008 индексов. Легаси-кодировщик ``environment.actions`` не меняется и
живёт рядом.

Модуль не импортирует ``ai``, ``gymnasium`` и ``stable_baselines3``: это
граница слоя ``environment``, работающая только с неизменяемым ``SquadView``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from environment.actions import MAX_CONTACT_SLOTS
from simulation.actions import Action, ActionType, Posture
from simulation.terrain import TerrainType, properties
from simulation.view import ContactView, SquadView

HOLD_INDEX = 0
MOVE_BASE = 1

# Проходимость по типу местности: порядок совпадает с TerrainType.
# Таблица нужна, чтобы строить маску из view.grid без вызовов properties()
# на каждую клетку.
PASSABLE_BY_TERRAIN = np.array(
    [properties(terrain).passable for terrain in TerrainType],
    dtype=bool,
)


def _grid_span(map_size: int) -> int:
    n = int(map_size)
    return n * n


def _posture_base(map_size: int) -> int:
    return MOVE_BASE + _grid_span(map_size)


def _withdraw_base(map_size: int) -> int:
    return _posture_base(map_size) + len(Posture)


def _fire_base(map_size: int) -> int:
    return _withdraw_base(map_size) + _grid_span(map_size)


def action_count(map_size: int, max_contacts: int = MAX_CONTACT_SLOTS) -> int:
    """Размер дискретного пространства действий: 2·N² + 1 + |Posture| + K."""
    return _fire_base(map_size) + int(max_contacts)


def action_kind_from_index(index: int, map_size: int) -> ActionType:
    """Тип действия по плоскому индексу (CP8: статистика долей действий).

    Не декодирует параметры и слоты контактов: только диапазон индекса.
    Индекс вне [0, action_count(map_size)) даёт ValueError.
    """
    index = int(index)
    total = action_count(map_size)
    if index < 0 or index >= total:
        raise ValueError(f"индекс действия {index} вне диапазона [0, {total})")
    if index == HOLD_INDEX:
        return ActionType.HOLD
    if index < _posture_base(map_size):
        return ActionType.MOVE_TO
    if index < _withdraw_base(map_size):
        return ActionType.SET_POSTURE
    if index < _fire_base(map_size):
        return ActionType.WITHDRAW_TO
    return ActionType.FIRE_AT


def _cell_index(position, map_size: int) -> int:
    """Канонический номер клетки для абсолютной позиции (x, y)."""
    x = int(round(float(position[0])))
    y = int(round(float(position[1])))
    if not (0 <= x < map_size and 0 <= y < map_size):
        raise ValueError(f"клетка ({x}, {y}) вне карты {map_size}x{map_size}")
    return y * map_size + x


def _cell_position(cell: int, map_size: int) -> tuple[float, float]:
    """Координаты клетки по её номеру: x = cell % N, y = cell // N."""
    return float(cell % map_size), float(cell // map_size)


def _resolve_contact_slots(
    view: SquadView,
    contact_slots: Sequence[ContactView | None] | None,
) -> tuple[ContactView | None, ...]:
    """Порядок слотов контактов: явный (таблица CP6) или легаси по дистанции."""
    if contact_slots is None:
        contacts = tuple(view.visible_contacts()[:MAX_CONTACT_SLOTS])
        return contacts + (None,) * (MAX_CONTACT_SLOTS - len(contacts))
    slots = tuple(contact_slots)
    if len(slots) != MAX_CONTACT_SLOTS:
        raise ValueError(
            f"contact_slots должен иметь длину {MAX_CONTACT_SLOTS}, "
            f"получено {len(slots)}"
        )
    return slots


def decode_index(
    index: int,
    view: SquadView,
    *,
    contact_slots: Sequence[ContactView | None] | None = None,
) -> Action:
    """Раскодировать плоский индекс в Action.

    Индекс вне [0, action_count) или пустой слот FIRE_AT дают ValueError.
    Проходимость клетки декодер не проверяет: за допустимость отвечает маска.
    ``contact_slots`` — упорядоченные слоты контактов (см. ContactSlotTable);
    без него используется легаси-порядок ``visible_contacts()[:4]``.
    """
    map_size = int(view.map_size)
    index = int(index)
    total = action_count(map_size)
    if index < 0 or index >= total:
        raise ValueError(f"индекс действия {index} вне диапазона [0, {total})")

    posture_base = _posture_base(map_size)
    withdraw_base = _withdraw_base(map_size)
    fire_base = _fire_base(map_size)

    if index == HOLD_INDEX:
        return Action.hold()
    if index < posture_base:
        return Action.move_to(_cell_position(index - MOVE_BASE, map_size))
    if index < withdraw_base:
        return Action.set_posture(Posture(index - posture_base))
    if index < fire_base:
        return Action.withdraw_to(_cell_position(index - withdraw_base, map_size))

    slot = index - fire_base
    contacts = _resolve_contact_slots(view, contact_slots)
    contact = contacts[slot]
    if contact is None:
        raise ValueError(f"FIRE_AT: нет видимого контакта в слоте {slot}")
    return Action.fire_at(contact.squad_id)


def encode_index(
    action: Action,
    view: SquadView,
    *,
    contact_slots: Sequence[ContactView | None] | None = None,
) -> int:
    """Закодировать Action в канонический плоский индекс.

    Изготовка, переданная внутри MOVE_TO/HOLD, схемой не выражается и при
    кодировании игнорируется: для неё есть отдельный SET_POSTURE.
    ``contact_slots`` задаёт порядок слотов FIRE_AT (по умолчанию легаси).
    """
    map_size = int(view.map_size)
    posture_base = _posture_base(map_size)
    withdraw_base = _withdraw_base(map_size)
    fire_base = _fire_base(map_size)

    kind = action.kind
    if kind is ActionType.HOLD:
        return HOLD_INDEX
    if kind is ActionType.MOVE_TO:
        if action.target_pos is None:
            raise ValueError("MOVE_TO требует target_pos")
        return MOVE_BASE + _cell_index(action.target_pos, map_size)
    if kind is ActionType.SET_POSTURE:
        if action.posture is None:
            raise ValueError("SET_POSTURE требует posture")
        return posture_base + int(action.posture)
    if kind is ActionType.WITHDRAW_TO:
        if action.target_pos is None:
            raise ValueError("WITHDRAW_TO требует target_pos")
        return withdraw_base + _cell_index(action.target_pos, map_size)
    if kind is ActionType.FIRE_AT:
        contacts = _resolve_contact_slots(view, contact_slots)
        for slot, contact in enumerate(contacts):
            if contact is not None and contact.squad_id == action.target_squad:
                return fire_base + slot
        raise ValueError(f"цель {action.target_squad} отсутствует среди слотов контактов")
    raise ValueError(f"неизвестный тип действия: {kind!r}")


def passable_cells(view: SquadView) -> np.ndarray:
    """Булев массив (N, N) проходимости клеток из снимка местности view.grid."""
    grid = np.asarray(view.grid)
    if grid.shape != (view.map_size, view.map_size):
        raise ValueError(
            f"сетка местности имеет форму {grid.shape}, ожидалось "
            f"({view.map_size}, {view.map_size})"
        )
    return PASSABLE_BY_TERRAIN[grid.astype(np.intp)]


def action_mask(
    view: SquadView,
    passable: np.ndarray | None = None,
    *,
    contact_slots: Sequence[ContactView | None] | None = None,
) -> np.ndarray:
    """Маска допустимых действий длины action_count(view.map_size).

    HOLD и три изготовки валидны всегда; MOVE_TO/WITHDRAW_TO — проходимые
    клетки; FIRE_AT — слот контакта в пределах engage_range.
    passable — заранее рассчитанная сетка passable_cells(view) (например,
    закэшированная на эпизод); без неё строится здесь же.
    ``contact_slots`` — порядок слотов контактов (по умолчанию легаси).
    """
    map_size = int(view.map_size)
    posture_base = _posture_base(map_size)
    withdraw_base = _withdraw_base(map_size)
    fire_base = _fire_base(map_size)
    total = action_count(map_size)

    if passable is None:
        passable = passable_cells(view)
    else:
        passable = np.asarray(passable, dtype=bool)
        if passable.shape != (map_size, map_size):
            raise ValueError(
                f"passable имеет форму {passable.shape}, ожидалось "
                f"({map_size}, {map_size})"
            )

    mask = np.zeros(total, dtype=bool)
    mask[HOLD_INDEX] = True
    mask[posture_base:withdraw_base] = True
    flat_passable = passable.ravel()
    mask[MOVE_BASE:posture_base] = flat_passable
    mask[withdraw_base:fire_base] = flat_passable

    contacts = _resolve_contact_slots(view, contact_slots)
    engage_range = view.config.engage_range
    for slot, contact in enumerate(contacts):
        if contact is not None and contact.distance_to(view.position) <= engage_range:
            mask[fire_base + slot] = True
    return mask
