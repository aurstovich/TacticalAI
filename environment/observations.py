"""Наблюдение для внешнего потребителя (будущий PPO).

Функция observe() принимает ТОЛЬКО SquadView и не имеет доступа к World.
Это гарантирует отсутствие утечки скрытой информации: отделение получает
ровно то, что знает само.
"""

from __future__ import annotations

import numpy as np

from environment.actions import MAX_CONTACT_SLOTS
from simulation.actions import Posture
from simulation.orders import OrderKind
from simulation.terrain import TerrainType
from simulation.units import SquadState
from simulation.view import SquadView

CONTACT_FIELDS = 7  # present, dx, dy, distance, strength, age, confidence


def observation_size() -> int:
    """Длина вектора наблюдения."""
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


def _one_hot(index: int, size: int) -> np.ndarray:
    vector = np.zeros(size, dtype=np.float32)
    if 0 <= index < size:
        vector[index] = 1.0
    return vector


def observe(view: SquadView) -> np.ndarray:
    """Собрать вектор наблюдения из неизменяемого снимка отделения."""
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

    # Контакты: только собственные наблюдения отделения.
    contacts = view.visible_contacts()[:MAX_CONTACT_SLOTS]
    contact_block = np.zeros(MAX_CONTACT_SLOTS * CONTACT_FIELDS, dtype=np.float32)
    for index, contact in enumerate(contacts):
        base = index * CONTACT_FIELDS
        dx = (contact.position[0] - view.position[0]) / scale
        dy = (contact.position[1] - view.position[1]) / scale
        distance = contact.distance_to(view.position) / max(view.map_size * 1.415, 1.0)
        contact_block[base + 0] = 1.0
        contact_block[base + 1] = float(np.clip(dx, -1.0, 1.0))
        contact_block[base + 2] = float(np.clip(dy, -1.0, 1.0))
        contact_block[base + 3] = float(min(distance, 1.0))
        contact_block[base + 4] = float(np.clip(contact.strength_estimate / max(view.max_size, 1), 0.0, 1.0))
        contact_block[base + 5] = float(min(contact.age / max(config.contact_memory, 1), 1.0))
        contact_block[base + 6] = float(contact.confidence)
    fields.append(contact_block)

    vector = np.concatenate(fields).astype(np.float32)
    return np.clip(vector, -1.0, 1.0)


def observation_spec() -> dict:
    """Описание вектора наблюдения для будущей обёртки Gymnasium."""
    return {
        "shape": (observation_size(),),
        "dtype": "float32",
        "low": -1.0,
        "high": 1.0,
        "layout": {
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
        },
        "contact_fields": CONTACT_FIELDS,
        "contact_slots": MAX_CONTACT_SLOTS,
    }
