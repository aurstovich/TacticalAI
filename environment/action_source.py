"""Общий интерфейс исполнения действий — ActionSource (CP2, D-06).

Скриптовая политика (`CommanderPolicy`) работает на уровне решений и
переводится в `Action` через `decision_to_action`. Нейросеть выбирает индекс
плоского пространства `Discrete(S)` и переводит его в `Action` через
`decode_index`. Обе стороны сходятся на одном интерфейсе:

    view -> ActionSource.select(view) -> Action -> World.step({squad_id: Action})

Модуль не импортирует `gymnasium` и `stable_baselines3`: это слой
`environment`, работающий только с неизменяемым `SquadView`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

from ai.base import CommanderPolicy
from environment.action_space import decode_index
from environment.actions import decision_to_action
from simulation.actions import Action
from simulation.view import SquadView


class ActionSource(ABC):
    """Источник Action по неизменяемому снимку отделения."""

    @abstractmethod
    def select(self, view: SquadView) -> Action:
        """Вернуть действие для данного снимка."""

    def reset(self, seed: int | None = None) -> None:
        """Сбросить состояние источника между эпизодами."""
        return None


class ScriptedActionSource(ActionSource):
    """Обёртка над CommanderPolicy: Decision -> decision_to_action -> Action.

    Использует только `SquadView` и `view.order` (OrderView), без доступа к
    `World`. Подходит для скриптового противника в среде (P-10) и для
    сравнения скрипта с моделью на одних seed.
    """

    def __init__(self, policy: CommanderPolicy | None = None) -> None:
        if policy is None:
            from ai.scripted import ScriptedCommander

            policy = ScriptedCommander()
        self.policy = policy

    def reset(self, seed: int | None = None) -> None:
        self.policy.reset(seed=seed)

    def select(self, view: SquadView) -> Action:
        decision = self.policy.decide(view, view.order)  # type: ignore[arg-type]
        return decision_to_action(decision, view, view.order)


class ModelActionSource(ActionSource):
    """Действие из индекса нейросети: decode_index(index, view) -> Action.

    selector — либо целое число (фиксированный индекс), либо функция
    view -> int (например, выбор модели по observe(view) и action_mask(view)).
    """

    def __init__(self, selector: int | Callable[[SquadView], int] = 0) -> None:
        self.selector = selector

    def select(self, view: SquadView) -> Action:
        index = self.selector(view) if callable(self.selector) else self.selector
        return decode_index(index, view)
