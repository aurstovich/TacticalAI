"""Наблюдение для внешнего потребителя (CP6: версии 1 и 2).

Функция observe() принимает ТОЛЬКО SquadView и не имеет доступа к World.
Это гарантирует отсутствие утечки скрытой информации: отделение получает
ровно то, что знает само.

Версии:

* ``version=1`` (по умолчанию при прямом вызове ``observe(view)``) — прежний
  вектор из 57 признаков, без изменений;
* ``version=2`` — 57 старых признаков + локальное окно местности 7×7
  (6 каналов one-hot по TerrainType, 294 признака) + нормализованный остаток
  времени эпизода (1 признак) = **352 признака**. Именно v2 использует
  ``TacticalEnv`` по умолчанию.

Порядок признаков контактного блока (4 слота × 7 полей) задаётся
``contact_slots``: упорядоченной последовательностью ``ContactView | None``
длины 4 (см. ``environment.contact_slots.ContactSlotTable``). Без
``contact_slots`` сохраняется легаси-порядок ``visible_contacts()[:4]``
(сортировка по дистанции).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from environment.actions import MAX_CONTACT_SLOTS
from simulation.actions import Posture
from simulation.orders import OrderKind
from simulation.terrain import TerrainType
from simulation.units import SquadState
from simulation.view import ContactView, SquadView

CONTACT_FIELDS = 7  # present, dx, dy, distance, strength, age, confidence

LEGACY_OBSERVATION_VERSION = 1
OBSERVATION_VERSION = 2

LOCAL_WINDOW_RADIUS = 3
LOCAL_WINDOW_SIZE = 2 * LOCAL_WINDOW_RADIUS + 1  # 7
LOCAL_WINDOW_CHANNELS = len(TerrainType)  # 6
LOCAL_WINDOW_FEATURES = (
    LOCAL_WINDOW_SIZE * LOCAL_WINDOW_SIZE * LOCAL_WINDOW_CHANNELS
)  # 294
TIME_REMAINING_FIELDS = 1


def _legacy_size() -> int:
    return (
        2                      # своя позиция
        + len(TerrainType)     # местность под собой (one-hot)
        + 4                    # сила, мораль, усталость, БК
        + len(OrderKind) + 1   # приказ (one-hot) + наличие приказа
        + len(SquadState)      # состояние (one-hot)
        + len(Posture)         # изготовка (one-hot)
        + 3                    # вектор до цели
        + 1                    # прогресс удержания
        + MAX_CONTACT_SLOTS * CONTACT_FIELDS
    )


def _validate_version(version: int) -> int:
    if isinstance(version, bool) or not isinstance(version, (int, np.integer)):
        raise ValueError(f"неизвестная версия наблюдения: {version!r}")
    value = int(version)
    if value not in (LEGACY_OBSERVATION_VERSION, OBSERVATION_VERSION):
        raise ValueError(f"неизвестная версия наблюдения: {version!r}")
    return value


def observation_size(version: int = LEGACY_OBSERVATION_VERSION) -> int:
    """Длина вектора наблюдения версии version (по умолчанию v1 — 57)."""
    value = _validate_version(version)
    if value == LEGACY_OBSERVATION_VERSION:
        return _legacy_size()
    return _legacy_size() + LOCAL_WINDOW_FEATURES + TIME_REMAINING_FIELDS


def _one_hot(index: int, size: int) -> np.ndarray:
    vector = np.zeros(size, dtype=np.float32)
    if 0 <= index < size:
        vector[index] = 1.0
    return vector


def _resolve_contact_slots(
    view: SquadView,
    contact_slots: Sequence[ContactView | None] | None,
) -> tuple[ContactView | None, ...]:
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


def _legacy_vector(
    view: SquadView,
    contact_slots: Sequence[ContactView | None] | None = None,
) -> np.ndarray:
    """Прежний вектор из 57 признаков (v1) с учётом порядка слотов."""
    config = view.config
    scale = max(view.map_size - 1, 1)
    fields: list[np.ndarray] = []

    # Своя позиция.
    fields.append(
        np.array(
            [view.position[0] / scale, view.position[1] / scale],
            dtype=np.float32,
        )
    )

    # Местность под отделением.
    fields.append(_one_hot(int(view.terrain_at(view.position)), len(TerrainType)))

    # Свои характеристики.
    fields.append(
        np.array(
            [
                view.strength / max(view.max_size, 1),
                float(view.morale),
                float(view.fatigue),
                float(view.ammo_ratio),
            ],
            dtype=np.float32,
        )
    )

    # Приказ.
    if view.order is None:
        fields.append(np.zeros(len(OrderKind), dtype=np.float32))
        fields.append(np.zeros(1, dtype=np.float32))
    else:
        fields.append(_one_hot(int(view.order.kind), len(OrderKind)))
        fields.append(np.ones(1, dtype=np.float32))

    # Состояние и изготовка.
    fields.append(_one_hot(int(view.state), len(SquadState)))
    fields.append(_one_hot(int(view.posture), len(Posture)))

    # Вектор до цели и прогресс удержания.
    objective = view.objective()
    if objective is None:
        fields.append(np.zeros(3, dtype=np.float32))
    else:
        dx = (objective[0] - view.position[0]) / scale
        dy = (objective[1] - view.position[1]) / scale
        distance = view.distance_to(objective) / max(view.map_size * 1.415, 1.0)
        fields.append(np.array([dx, dy, min(distance, 1.0)], dtype=np.float32))
    hold_target = max(view.hold_target, 1)
    fields.append(np.array([min(view.hold_progress / hold_target, 1.0)], dtype=np.float32))

    # Контакты: только собственные наблюдения отделения, порядок — слоты.
    contacts = _resolve_contact_slots(view, contact_slots)
    contact_block = np.zeros(MAX_CONTACT_SLOTS * CONTACT_FIELDS, dtype=np.float32)
    for index, contact in enumerate(contacts):
        if contact is None:
            continue
        base = index * CONTACT_FIELDS
        dx = (contact.position[0] - view.position[0]) / scale
        dy = (contact.position[1] - view.position[1]) / scale
        distance = contact.distance_to(view.position) / max(view.map_size * 1.415, 1.0)
        contact_block[base + 0] = 1.0
        contact_block[base + 1] = float(np.clip(dx, -1.0, 1.0))
        contact_block[base + 2] = float(np.clip(dy, -1.0, 1.0))
        contact_block[base + 3] = float(min(distance, 1.0))
        contact_block[base + 4] = float(
            np.clip(contact.strength_estimate / max(view.max_size, 1), 0.0, 1.0)
        )
        contact_block[base + 5] = float(
            min(contact.age / max(config.contact_memory, 1), 1.0)
        )
        contact_block[base + 6] = float(contact.confidence)
    fields.append(contact_block)

    vector = np.concatenate(fields).astype(np.float32)
    return np.clip(vector, -1.0, 1.0)


def _local_terrain_window(view: SquadView) -> np.ndarray:
    """Локальное окно 7×7×|TerrainType| вокруг текущей позиции отделения.

    Центр — клетка ``round(view.position)``, зажатая в границы карты (то же
    округление, что у ``SquadView.terrain_at``). Порядок обхода: dy от -3 до
    +3 (внешний), dx от -3 до +3 (внутренний), каналы 0..5 в порядке
    TerrainType (внутренний). Клетки за границей карты — все каналы 0.
    В окне только местность из собственного снимка ``view.grid``.
    """
    grid = np.asarray(view.grid)
    map_size = int(view.map_size)
    center_x = min(max(int(round(float(view.position[0]))), 0), map_size - 1)
    center_y = min(max(int(round(float(view.position[1]))), 0), map_size - 1)
    window = np.zeros(
        (LOCAL_WINDOW_SIZE, LOCAL_WINDOW_SIZE, LOCAL_WINDOW_CHANNELS),
        dtype=np.float32,
    )
    for row, dy in enumerate(range(-LOCAL_WINDOW_RADIUS, LOCAL_WINDOW_RADIUS + 1)):
        y = center_y + dy
        if not (0 <= y < map_size):
            continue
        for col, dx in enumerate(
            range(-LOCAL_WINDOW_RADIUS, LOCAL_WINDOW_RADIUS + 1)
        ):
            x = center_x + dx
            if not (0 <= x < map_size):
                continue
            terrain = int(grid[y, x])
            if 0 <= terrain < LOCAL_WINDOW_CHANNELS:
                window[row, col, terrain] = 1.0
    return window.reshape(-1)


def _time_remaining(view: SquadView) -> float:
    """Нормализованный остаток времени эпизода: 1 в начале, 0 в конце."""
    max_ticks = int(view.max_ticks)
    denominator = float(max(max_ticks, 1))
    remaining = (max_ticks - int(view.tick)) / denominator
    return float(min(1.0, max(0.0, remaining)))


def observe(
    view: SquadView,
    version: int = LEGACY_OBSERVATION_VERSION,
    *,
    contact_slots: Sequence[ContactView | None] | None = None,
) -> np.ndarray:
    """Собрать вектор наблюдения из неизменяемого снимка отделения.

    По умолчанию (без version) возвращает v1 из 57 признаков — для
    совместимости. ``TacticalEnv`` вызывает ``observe(view, version=2, ...)``.
    ``contact_slots`` задаёт порядок 4 слотов контактного блока (v1 и v2);
    без него используется легаси-порядок ``view.visible_contacts()[:4]``.
    """
    value = _validate_version(version)
    legacy = _legacy_vector(view, contact_slots)
    if value == LEGACY_OBSERVATION_VERSION:
        return legacy
    window = _local_terrain_window(view)
    time_feature = np.array([_time_remaining(view)], dtype=np.float32)
    vector = np.concatenate([legacy, window, time_feature]).astype(np.float32)
    return np.clip(vector, -1.0, 1.0)


def _legacy_layout() -> dict[str, int]:
    return {
        "position": 2,
        "terrain_one_hot": len(TerrainType),
        "self_stats": 4,
        "order_one_hot": len(OrderKind),
        "order_present": 1,
        "state_one_hot": len(SquadState),
        "posture_one_hot": len(Posture),
        "objective_vector": 3,
        "hold_progress": 1,
        "contacts": MAX_CONTACT_SLOTS * CONTACT_FIELDS,
    }


def observation_spec(version: int = LEGACY_OBSERVATION_VERSION) -> dict:
    """Описание вектора наблюдения версии version (по умолчанию v1 — 57)."""
    value = _validate_version(version)
    layout = _legacy_layout()
    if value == OBSERVATION_VERSION:
        layout["local_window"] = LOCAL_WINDOW_FEATURES
        layout["time_remaining"] = TIME_REMAINING_FIELDS
    spec = {
        "version": value,
        "shape": (observation_size(value),),
        "dtype": "float32",
        "low": -1.0,
        "high": 1.0,
        "layout": layout,
        "contact_fields": CONTACT_FIELDS,
        "contact_slots": MAX_CONTACT_SLOTS,
    }
    if value == OBSERVATION_VERSION:
        spec["local_window"] = {
            "radius": LOCAL_WINDOW_RADIUS,
            "size": LOCAL_WINDOW_SIZE,
            "channels": [terrain.name for terrain in TerrainType],
            "order": "dy outer (-3..3), dx inner (-3..3), channel innermost (0..5)",
            "center": "round(position) clamped to [0, map_size-1]",
            "padding": "out-of-bounds cells are all zeros",
        }
        spec["time_remaining"] = {
            "formula": "max(0, min(1, (max_ticks - tick) / max(max_ticks, 1)))",
        }
    return spec
