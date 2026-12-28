"""Исполняемые действия — единственный язык, который понимает симуляция.

Уровень 3 модели управления: приказ задаёт задачу, тактическая политика
выбирает способ, а сюда попадает уже конкретное действие с параметрами.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


class ActionType(IntEnum):
    """Тип исполняемого действия."""

    HOLD = 0
    MOVE_TO = 1
    FIRE_AT = 2
    SET_POSTURE = 3
    WITHDRAW_TO = 4


class Posture(IntEnum):
    """Изготовка отделения."""

    MOVING = 0
    DEFENSIVE = 1
    PRONE = 2


@dataclass(frozen=True)
class Action:
    """Действие с параметрами: тип + целевая точка/цель + изготовка."""

    kind: ActionType
    target_pos: tuple[float, float] | None = None
    target_squad: str | None = None
    posture: Posture | None = None

    def __post_init__(self) -> None:
        if self.kind in (ActionType.MOVE_TO, ActionType.WITHDRAW_TO):
            if self.target_pos is None:
                raise ValueError(f"{self.kind.name} требует target_pos")
        if self.kind is ActionType.FIRE_AT and self.target_squad is None:
            raise ValueError("FIRE_AT требует target_squad")
        if self.target_pos is not None:
            if len(self.target_pos) != 2:
                raise ValueError("target_pos должен быть парой (x, y)")

    # --- удобные конструкторы ---------------------------------------------

    @classmethod
    def hold(cls, posture: Posture | None = None) -> "Action":
        return cls(ActionType.HOLD, posture=posture)

    @classmethod
    def move_to(cls, pos, posture: Posture | None = None) -> "Action":
        return cls(ActionType.MOVE_TO, target_pos=(float(pos[0]), float(pos[1])), posture=posture)

    @classmethod
    def fire_at(cls, squad_id: str) -> "Action":
        return cls(ActionType.FIRE_AT, target_squad=str(squad_id))

    @classmethod
    def set_posture(cls, posture: Posture) -> "Action":
        return cls(ActionType.SET_POSTURE, posture=posture)

    @classmethod
    def withdraw_to(cls, pos) -> "Action":
        return cls(ActionType.WITHDRAW_TO, target_pos=(float(pos[0]), float(pos[1])))


def validate_action_against(
    action: Action,
    squad_id: str,
    known_contact_ids: set[str],
    map_size: int,
) -> list[str]:
    """Проверить действие по доступному отделению знанию. Ошибки — списком строк.

    Ключевое правило: FIRE_AT допустим только по цели, которая есть среди
    известных контактов. Знания внутреннего id противника недостаточно.
    """
    errors: list[str] = []
    if not isinstance(action, Action):
        return [f"ожидалось действие Action, получено {type(action).__name__}"]

    if action.kind in (ActionType.MOVE_TO, ActionType.WITHDRAW_TO):
        if action.target_pos is None:
            errors.append(f"{action.kind.name}: не задана целевая точка")
        else:
            x, y = action.target_pos
            if not (0.0 <= x < map_size and 0.0 <= y < map_size):
                errors.append(f"{action.kind.name}: цель ({x}, {y}) вне карты")

    if action.kind is ActionType.FIRE_AT:
        target = action.target_squad
        if target is None:
            errors.append("FIRE_AT: не задана цель")
        elif target == squad_id:
            errors.append("FIRE_AT: нельзя стрелять по себе")
        elif target not in known_contact_ids:
            errors.append(f"FIRE_AT: цель {target} отсутствует среди известных контактов")

    if action.kind is ActionType.SET_POSTURE and action.posture is None:
        errors.append("SET_POSTURE: не задана изготовка")

    return errors

