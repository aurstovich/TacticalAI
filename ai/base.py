"""Базовые типы тактического уровня.

Политика получает только неизменяемый SquadView и приказ, а возвращает
решение — намерение, а не действие. Перевод решения в действие выполняет
environment.actions, а исполняет симуляция.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import IntEnum

from simulation.orders import Order
from simulation.view import SquadView


class DecisionKind(IntEnum):
    """Тактическое решение: способ выполнения приказа."""

    ADVANCE = 0
    ENGAGE = 1
    TAKE_COVER = 2
    SUPPRESS = 3
    WITHDRAW = 4
    REGROUP = 5
    OBSERVE = 6
    HOLD_POSITION = 7

    @property
    def label(self) -> str:
        return {
            DecisionKind.ADVANCE: "выдвижение",
            DecisionKind.ENGAGE: "огневой бой",
            DecisionKind.TAKE_COVER: "занять укрытие",
            DecisionKind.SUPPRESS: "подавление",
            DecisionKind.WITHDRAW: "отход",
            DecisionKind.REGROUP: "сбор",
            DecisionKind.OBSERVE: "наблюдение",
            DecisionKind.HOLD_POSITION: "удержание",
        }[self]


@dataclass(frozen=True)
class Decision:
    """Результат работы политики."""

    kind: DecisionKind
    reason: str = ""
    anchor: tuple[float, float] | None = None


class CommanderPolicy(ABC):
    """Интерфейс тактической политики. Единственная точка замены на нейросеть."""

    @abstractmethod
    def decide(self, view: SquadView, order: Order | None) -> Decision:
        """Выбрать способ выполнения приказа."""

    def reset(self, seed: int | None = None) -> None:
        """Сбросить внутреннее состояние политики между эпизодами."""
        return None
