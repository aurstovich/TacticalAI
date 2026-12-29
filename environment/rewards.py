"""Система наград для TacticalEnv (CP3).

Награда считается в два масштаба:

* тик кадра — штраф/бонус за изменение потерь сторон, прогресс удержания
  точки и штраф за время;
* завершение эпизода — терминальная награда за исход относительно стороны
  управляемого отделения.

`RewardConfig` — неизменяемая конфигурация весов; значения по умолчанию
совпадают с базовой формулой CP2 (терминальная `+1/0/−1`, потери `0.05` за
бойца, без штрафа за время и удержание). Модуль не импортирует `gymnasium`,
`stable_baselines3` и `ai`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from simulation.units import Side
from simulation.world import Outcome

DEFAULT_WIN_REWARD = 1.0
DEFAULT_DRAW_REWARD = 0.0
DEFAULT_LOSS_REWARD = -1.0
DEFAULT_CASUALTY_WEIGHT = 0.05
DEFAULT_HOLD_PROGRESS_WEIGHT = 0.0
DEFAULT_TIME_PENALTY = 0.0


@dataclass(frozen=True)
class RewardConfig:
    """Веса награды.

    win_reward / draw_reward / loss_reward — терминальная награда за исход
    относительно стороны управляемого отделения; casualty_weight — вклад
    разницы потерь (потери противника минус свои) за каждого бойца;
    hold_progress_weight — вклад изменения прогресса удержания точки;
    time_penalty — штраф за каждый тик кадра.
    """

    win_reward: float = DEFAULT_WIN_REWARD
    draw_reward: float = DEFAULT_DRAW_REWARD
    loss_reward: float = DEFAULT_LOSS_REWARD
    casualty_weight: float = DEFAULT_CASUALTY_WEIGHT
    hold_progress_weight: float = DEFAULT_HOLD_PROGRESS_WEIGHT
    time_penalty: float = DEFAULT_TIME_PENALTY

    def __post_init__(self) -> None:
        for name in (
            "win_reward",
            "draw_reward",
            "loss_reward",
            "casualty_weight",
            "hold_progress_weight",
            "time_penalty",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} должен быть числом")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name}={value} должен быть конечным числом")
        for name in ("casualty_weight", "hold_progress_weight", "time_penalty"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} не может быть отрицательным")

    def with_overrides(self, **overrides) -> "RewardConfig":
        return replace(self, **overrides)


@dataclass(frozen=True)
class RewardBreakdown:
    """Вклад компонентов награды за кадр (или за один тик)."""

    casualties: float = 0.0
    hold_progress: float = 0.0
    time: float = 0.0
    terminal: float = 0.0

    @property
    def total(self) -> float:
        return self.casualties + self.hold_progress + self.time + self.terminal

    def __add__(self, other: "RewardBreakdown") -> "RewardBreakdown":
        if not isinstance(other, RewardBreakdown):
            return NotImplemented
        return RewardBreakdown(
            casualties=self.casualties + other.casualties,
            hold_progress=self.hold_progress + other.hold_progress,
            time=self.time + other.time,
            terminal=self.terminal + other.terminal,
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "total": float(self.total),
            "casualties": float(self.casualties),
            "hold_progress": float(self.hold_progress),
            "time": float(self.time),
            "terminal": float(self.terminal),
        }


class RewardModel:
    """Расчёт компонентов награды по дельтам состояния за тик и по исходу."""

    def __init__(self, config: RewardConfig | None = None) -> None:
        self.config = config if config is not None else RewardConfig()

    def tick_breakdown(
        self,
        *,
        own_casualties_delta: int = 0,
        enemy_casualties_delta: int = 0,
        hold_progress_delta: int = 0,
        ticks: int = 1,
    ) -> RewardBreakdown:
        """Награда за один тик кадра по изменениям состояния."""
        return RewardBreakdown(
            casualties=(
                int(enemy_casualties_delta) - int(own_casualties_delta)
            )
            * float(self.config.casualty_weight),
            hold_progress=int(hold_progress_delta)
            * float(self.config.hold_progress_weight),
            time=-float(ticks) * float(self.config.time_penalty),
        )

    def terminal_reward(self, outcome: Outcome, own_side: Side) -> float:
        """Терминальная награда за исход относительно стороны агента."""
        if outcome is Outcome.ONGOING:
            return 0.0
        if outcome is Outcome.DRAW:
            return float(self.config.draw_reward)
        winner = (
            Side.FRIENDLY
            if outcome is Outcome.FRIENDLY_WIN
            else Side.ENEMY
        )
        if winner is own_side:
            return float(self.config.win_reward)
        return float(self.config.loss_reward)

    def terminal_breakdown(
        self, outcome: Outcome, own_side: Side
    ) -> RewardBreakdown:
        return RewardBreakdown(
            terminal=self.terminal_reward(outcome, own_side)
        )
