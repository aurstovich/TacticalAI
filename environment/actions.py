"""Пространство действий: параметризованное и дискретное представление.

Phase 1 работает с Action напрямую. Дискретная форма нужна будущей
обёртке Gymnasium: она кодирует позиционные действия и выбор цели из
списка известных контактов.
"""

from __future__ import annotations

from simulation.actions import Action, ActionType, Posture, validate_action_against
from simulation.view import SquadView

# Сколько известных контактов может быть адресовано одним дискретным индексом.
MAX_CONTACT_SLOTS = 4

# Позиционные типы действий, кодируемые парой (x, y).
POSITIONAL_KINDS: tuple[ActionType, ...] = (
    ActionType.HOLD,
    ActionType.MOVE_TO,
    ActionType.SET_POSTURE,
    ActionType.WITHDRAW_TO,
)


def discrete_size(map_size: int) -> int:
    """Размер дискретного пространства действий."""
    return len(POSITIONAL_KINDS) * map_size * map_size + MAX_CONTACT_SLOTS


def encode_action(action: Action, view: SquadView) -> int:
    """Закодировать действие в целое число для будущего PPO."""
    map_size = view.map_size
    if action.kind is ActionType.FIRE_AT:
        contacts = view.visible_contacts()
        slot = None
        for index, contact in enumerate(contacts[:MAX_CONTACT_SLOTS]):
            if contact.squad_id == action.target_squad:
                slot = index
                break
        if slot is None:
            raise ValueError(f"цель {action.target_squad} отсутствует среди контактов")
        return len(POSITIONAL_KINDS) * map_size * map_size + slot

    kind_index = POSITIONAL_KINDS.index(action.kind)
    x, y = (0, 0)
    if action.target_pos is not None:
        x = min(max(int(round(action.target_pos[0])), 0), map_size - 1)
        y = min(max(int(round(action.target_pos[1])), 0), map_size - 1)
    return kind_index * map_size * map_size + y * map_size + x


def decode_action(index: int, view: SquadView) -> Action:
    """Раскодировать целое число в действие."""
    map_size = view.map_size
    positional_span = len(POSITIONAL_KINDS) * map_size * map_size
    index = int(index)
    if index < 0 or index >= discrete_size(map_size):
        raise ValueError(f"индекс действия {index} вне диапазона")

    if index >= positional_span:
        slot = index - positional_span
        contacts = view.visible_contacts()
        if slot >= len(contacts) or slot >= MAX_CONTACT_SLOTS:
            raise ValueError(f"нет контакта в слоте {slot}")
        return Action.fire_at(contacts[slot].squad_id)

    kind_index, remainder = divmod(index, map_size * map_size)
    y, x = divmod(remainder, map_size)
    kind = POSITIONAL_KINDS[kind_index]
    if kind is ActionType.HOLD:
        return Action.hold()
    if kind is ActionType.SET_POSTURE:
        return Action.set_posture(Posture.DEFENSIVE)
    if kind is ActionType.MOVE_TO:
        return Action.move_to((x, y))
    return Action.withdraw_to((x, y))


def action_space_spec() -> dict:
    """Описание пространства действий для будущей обёртки."""
    return {
        "parameterized": {
            "kind": [member.name for member in ActionType],
            "target_pos": "tuple(float, float) | None",
            "target_squad": "str | None (только известный контакт)",
            "posture": [member.name for member in Posture],
        },
        "discrete": {
            "positional_kinds": [member.name for member in POSITIONAL_KINDS],
            "contact_slots": MAX_CONTACT_SLOTS,
            "size_formula": "len(positional_kinds) * map_size^2 + contact_slots",
        },
    }


def validate_action(action: Action, view: SquadView) -> list[str]:
    """Проверить действие по знаниям конкретного отделения."""
    known = {contact.squad_id for contact in view.visible_contacts()}
    return validate_action_against(action, view.squad_id, known, view.map_size)


def decision_to_action(decision, view: SquadView, order) -> Action:
    """Мост «тактическое решение → исполняемое действие» (уровень 2 → 3)."""
    from ai.base import DecisionKind

    kind = decision.kind
    contact = view.nearest_contact()
    config = view.config

    if kind is DecisionKind.ENGAGE:
        if contact is not None:
            distance = contact.distance_to(view.position)
            if distance <= config.engage_range * 0.95:
                return Action.fire_at(contact.squad_id)
            return Action.move_to(contact.position, posture=Posture.DEFENSIVE)
        return Action.hold(posture=Posture.DEFENSIVE)

    if kind is DecisionKind.SUPPRESS:
        if contact is not None:
            return Action.fire_at(contact.squad_id)
        return Action.hold(posture=Posture.DEFENSIVE)

    if kind is DecisionKind.TAKE_COVER:
        anchor = decision.anchor
        if anchor is not None and view.distance_to(anchor) > 0.8:
            return Action.move_to(anchor, posture=Posture.MOVING)
        return Action.set_posture(Posture.DEFENSIVE)

    if kind is DecisionKind.ADVANCE:
        anchor = decision.anchor
        if anchor is None:
            # Приказ — первичный источник цели, наблюдение — запасной.
            if order is not None and order.objective is not None:
                anchor = order.objective
            else:
                anchor = view.objective()
        if anchor is None:
            return Action.hold(posture=Posture.DEFENSIVE)
        return Action.move_to(anchor, posture=Posture.MOVING)

    if kind is DecisionKind.WITHDRAW:
        anchor = decision.anchor if decision.anchor is not None else view.spawn
        return Action.withdraw_to(anchor)

    if kind is DecisionKind.REGROUP:
        anchor = decision.anchor if decision.anchor is not None else view.spawn
        return Action.move_to(anchor, posture=Posture.MOVING)

    if kind is DecisionKind.OBSERVE:
        return Action.set_posture(Posture.PRONE)

    # HOLD_POSITION и всё остальное.
    return Action.hold(posture=Posture.DEFENSIVE)
