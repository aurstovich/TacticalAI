"""Приказы — уровень 1 модели управления.

Приказ задаёт конечную задачу (что сделать) и не содержит способа исполнения.
Способ выбирает тактическая политика, а конкретику исполняет симуляция.
Приказ неизменяем: цель хранится как кортеж, а не как массив.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


class OrderKind(IntEnum):
    """Тип приказа."""

    SEIZE = 0      # овладеть точкой
    HOLD = 1       # удерживать текущую позицию
    WITHDRAW = 2   # отойти
    SCREEN = 3     # наблюдать заданный район
    SUPPORT = 4    # поддержать соседний район


@dataclass(frozen=True)
class Order:
    """Неизменяемый приказ отделению."""

    kind: OrderKind
    objective: tuple[float, float] | None = None
    hold_ticks: int = 0
    priority: int = 1
    issued_tick: int = 0
    expires_tick: int | None = None

    def __post_init__(self) -> None:
        if self.kind in (OrderKind.SEIZE, OrderKind.SCREEN, OrderKind.SUPPORT):
            if self.objective is None:
                raise ValueError(f"{self.kind.name} требует objective")
        if self.objective is not None and len(self.objective) != 2:
            raise ValueError("objective должен быть парой (x, y)")
        if self.hold_ticks < 0:
            raise ValueError("hold_ticks не может быть отрицательным")

    def is_expired(self, tick: int) -> bool:
        return self.expires_tick is not None and tick > self.expires_tick

    @property
    def objective_pos(self) -> tuple[float, float] | None:
        """Цель приказа в виде пары float (кортеж уже неизменяем)."""
        return self.objective
