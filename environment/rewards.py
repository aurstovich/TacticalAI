"""Система наград для TacticalEnv (CP3, расширена в CP8).

Награда считается в два масштаба:

* тик кадра — вклад потерь (enemy − own), расхода БК, прогресса удержания
  точки, штрафа за время; потенциальное shaping продвижения к цели
  рассчитывается на шаг решения (см. ``RewardModel.objective_shaping``);
* завершение эпизода — терминальная награда за игровой исход относительно
  стороны управляемого отделения. Начисляется только при естественном
  завершении (``terminated=True``); при обрыве по лимиту времени
  (``truncated=True``) терминальная награда не начисляется — исход в этом
  случае не считается победой/поражением (CP8, этап B).

`RewardConfig` — неизменяемая конфигурация весов; значения по умолчанию
совпадают с базовой формулой CP2/CP3 (терминальная `+1/0/−1`, потери `0.05`
за бойца, без штрафа за время, удержание, БК и shaping). Модуль не импортирует
`gymnasium`, `stable_baselines3` и `ai`.

Формулы (CP8):

* ``casualties = enemy_delta * enemy_weight - own_delta * own_weight``,
  где ``enemy_weight``/``own_weight`` берутся из явных полей, а при ``None`` —
  из общего ``casualty_weight`` (обратная совместимость CP3);
* ``ammo = -ammo_cost * max(0, own_ammo_spent)`` — плата за реально
  израсходованные боеприпасы (не за сам факт выстрела);
* ``hold_progress = hold_progress_weight * hold_progress_delta``;
* ``objective_progress = gamma * phi(s') - phi(s)``, где
  ``phi(s) = objective_progress_weight * progress(s)``,
  ``progress = clip(1 - distance_to_objective / initial_distance, 0, 1)``;
  на естественном терминальном состоянии ``phi = 0``. Это
  potential-based shaping (Ng et al., 1999): ``phi(s_0) = 0``, поэтому
  дисконтированная сумма shaping ``sum gamma^t F_t`` по любому естественно
  завершённому эпизоду равна ``gamma^T * 0 - 0 = 0``, а по усечённому —
  ``gamma^T * phi(s_T) >= 0``; оптимальные стратегии при точном учёте
  потенциала не меняются, а положительную награду нельзя получить за
  стояние на месте (progress не растёт; при ``phi > 0`` стояние даёт
  ``(gamma - 1) * phi <= 0``);
* ``time = -time_penalty * ticks``;
* ``terminal = win/draw/loss`` только при ``terminated=True``.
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
DEFAULT_AMMO_COST = 0.0
DEFAULT_OBJECTIVE_PROGRESS_WEIGHT = 0.0


def _is_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float))


@dataclass(frozen=True)
class RewardConfig:
    """Веса награды.

    win_reward / draw_reward / loss_reward — терминальная награда за исход
    относительно стороны управляемого отделения (только natural termination);
    casualty_weight — общий вес разницы потерь (enemy − own) за бойца, если не
    заданы раздельные enemy_casualty_weight / own_casualty_weight;
    hold_progress_weight — вклад изменения прогресса удержания точки;
    time_penalty — штраф за каждый тик кадра;
    ammo_cost — стоимость единицы израсходованных боеприпасов;
    objective_progress_weight — амплитуда potential-based shaping по прогрессу
    к цели (0 — выключено).
    """

    win_reward: float = DEFAULT_WIN_REWARD
    draw_reward: float = DEFAULT_DRAW_REWARD
    loss_reward: float = DEFAULT_LOSS_REWARD
    casualty_weight: float = DEFAULT_CASUALTY_WEIGHT
    hold_progress_weight: float = DEFAULT_HOLD_PROGRESS_WEIGHT
    time_penalty: float = DEFAULT_TIME_PENALTY
    enemy_casualty_weight: float | None = None
    own_casualty_weight: float | None = None
    ammo_cost: float = DEFAULT_AMMO_COST
    objective_progress_weight: float = DEFAULT_OBJECTIVE_PROGRESS_WEIGHT

    def __post_init__(self) -> None:
        for name in (
            "win_reward",
            "draw_reward",
            "loss_reward",
            "casualty_weight",
            "hold_progress_weight",
            "time_penalty",
            "ammo_cost",
            "objective_progress_weight",
        ):
            value = getattr(self, name)
            if not _is_number(value):
                raise ValueError(f"{name} должен быть числом")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name}={value} должен быть конечным числом")
        for name in (
            "casualty_weight",
            "hold_progress_weight",
            "time_penalty",
            "ammo_cost",
            "objective_progress_weight",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} не может быть отрицательным")
        for name in ("enemy_casualty_weight", "own_casualty_weight"):
            value = getattr(self, name)
            if value is None:
                continue
            if not _is_number(value):
                raise ValueError(f"{name} должен быть числом или None")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name}={value} должен быть конечным числом")
            if value < 0:
                raise ValueError(f"{name} не может быть отрицательным")

    @property
    def resolved_enemy_casualty_weight(self) -> float:
        """Вес потери противника (явный или общий casualty_weight)."""
        if self.enemy_casualty_weight is None:
            return float(self.casualty_weight)
        return float(self.enemy_casualty_weight)

    @property
    def resolved_own_casualty_weight(self) -> float:
        """Вес собственной потери (явный или общий casualty_weight)."""
        if self.own_casualty_weight is None:
            return float(self.casualty_weight)
        return float(self.own_casualty_weight)

    def with_overrides(self, **overrides) -> "RewardConfig":
        return replace(self, **overrides)

    def to_dict(self) -> dict[str, float | None]:
        return {
            "win_reward": float(self.win_reward),
            "draw_reward": float(self.draw_reward),
            "loss_reward": float(self.loss_reward),
            "casualty_weight": float(self.casualty_weight),
            "hold_progress_weight": float(self.hold_progress_weight),
            "time_penalty": float(self.time_penalty),
            "enemy_casualty_weight": None
            if self.enemy_casualty_weight is None
            else float(self.enemy_casualty_weight),
            "own_casualty_weight": None
            if self.own_casualty_weight is None
            else float(self.own_casualty_weight),
            "ammo_cost": float(self.ammo_cost),
            "objective_progress_weight": float(self.objective_progress_weight),
        }


@dataclass(frozen=True)
class RewardBreakdown:
    """Вклад компонентов награды за кадр (или за один тик/шаг)."""

    casualties: float = 0.0
    ammo: float = 0.0
    hold_progress: float = 0.0
    objective_progress: float = 0.0
    time: float = 0.0
    terminal: float = 0.0

    @property
    def total(self) -> float:
        return (
            self.casualties
            + self.ammo
            + self.hold_progress
            + self.objective_progress
            + self.time
            + self.terminal
        )

    def __add__(self, other: "RewardBreakdown") -> "RewardBreakdown":
        if not isinstance(other, RewardBreakdown):
            return NotImplemented
        return RewardBreakdown(
            casualties=self.casualties + other.casualties,
            ammo=self.ammo + other.ammo,
            hold_progress=self.hold_progress + other.hold_progress,
            objective_progress=self.objective_progress + other.objective_progress,
            time=self.time + other.time,
            terminal=self.terminal + other.terminal,
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "total": float(self.total),
            "casualties": float(self.casualties),
            "ammo": float(self.ammo),
            "hold_progress": float(self.hold_progress),
            "objective_progress": float(self.objective_progress),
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
        own_ammo_spent: float = 0.0,
    ) -> RewardBreakdown:
        """Награда за один тик кадра по изменениям состояния."""
        enemy_weight = self.config.resolved_enemy_casualty_weight
        own_weight = self.config.resolved_own_casualty_weight
        ammo_spent = max(0.0, float(own_ammo_spent))
        ticks_value = int(ticks)
        if ticks_value < 0:
            raise ValueError("ticks не может быть отрицательным")
        return RewardBreakdown(
            casualties=(
                int(enemy_casualties_delta) * enemy_weight
                - int(own_casualties_delta) * own_weight
            ),
            ammo=-ammo_spent * float(self.config.ammo_cost),
            hold_progress=int(hold_progress_delta)
            * float(self.config.hold_progress_weight),
            time=-float(ticks_value) * float(self.config.time_penalty),
        )

    def objective_potential(
        self,
        distance: float | None,
        initial_distance: float | None,
    ) -> float:
        """Потенциал phi(s) для shaping продвижения к цели (CP8).

        phi = weight * progress, progress = clip(1 - d/d0, 0, 1).
        В начале эпизода (d = d0) phi = 0; на цели (d = 0) phi = weight.
        На естественном терминальном состоянии по определению phi = 0
        (см. TacticalEnv._run_frame), поэтому сумма shaping за естественный
        эпизод равна 0 для любой траектории.
        Если вес 0, цель не задана или d0 <= 0 — потенциал 0.
        """
        weight = float(self.config.objective_progress_weight)
        if weight == 0.0 or distance is None or initial_distance is None:
            return 0.0
        initial = float(initial_distance)
        if initial <= 1e-9:
            return 0.0
        progress = 1.0 - max(0.0, float(distance)) / initial
        progress = min(1.0, max(0.0, progress))
        return weight * progress

    def objective_shaping(
        self,
        previous_potential: float,
        next_potential: float,
        gamma: float,
    ) -> float:
        """Потенциальное shaping за шаг: gamma * phi(s') - phi(s)."""
        return float(gamma) * float(next_potential) - float(previous_potential)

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


# --- именованные конфигурации CP8 -------------------------------------------


@dataclass(frozen=True)
class RewardPreset:
    """Именованная конфигурация награды для воспроизводимых экспериментов."""

    name: str
    config: RewardConfig
    description: str


# CP8-A: только исправленная семантика terminated/truncated, веса CP3.
CP8_A_CONFIG = RewardConfig()

# CP8-B: базовая + результативность боя (сильнее награда за потери противника,
# штраф за свои потери и малая плата за израсходованные боеприпасы).
CP8_B_CONFIG = RewardConfig(
    enemy_casualty_weight=0.15,
    own_casualty_weight=0.10,
    ammo_cost=0.001,
)

# CP8-C: CP8-B + тактическое продвижение (potential shaping к цели) и
# удержание точки (hold_progress_weight).
CP8_C_CONFIG = CP8_B_CONFIG.with_overrides(
    hold_progress_weight=0.10,
    objective_progress_weight=0.25,
)

# CP8-D: CP8-C + небольшой штраф за время (0.002 за тик, максимум −0.6 за
# 300 тиков при терминальной награде ±1).
CP8_D_CONFIG = CP8_C_CONFIG.with_overrides(time_penalty=0.002)

REWARD_PRESETS: dict[str, RewardPreset] = {
    "default": RewardPreset(
        name="default",
        config=RewardConfig(),
        description="Базовая награда CP3/CP7 (с исправленной семантикой truncated в CP8).",
    ),
    "cp8_a": RewardPreset(
        name="cp8_a",
        config=CP8_A_CONFIG,
        description="CP8-A: базовая награда CP3 при исправленной семантике terminated/truncated.",
    ),
    "cp8_b": RewardPreset(
        name="cp8_b",
        config=CP8_B_CONFIG,
        description=(
            "CP8-B: бой — потери противника 0.15, свои потери 0.10, "
            "расход БК 0.001 за единицу."
        ),
    ),
    "cp8_c": RewardPreset(
        name="cp8_c",
        config=CP8_C_CONFIG,
        description=(
            "CP8-C: CP8-B + potential shaping к цели 0.25 и удержание точки 0.10/тик."
        ),
    ),
    "cp8_d": RewardPreset(
        name="cp8_d",
        config=CP8_D_CONFIG,
        description="CP8-D: CP8-C + штраф за время 0.002/тик.",
    ),
}


def get_reward_preset(name: str) -> RewardPreset:
    """Вернуть пресет по имени; ValueError для неизвестного имени."""
    key = str(name).lower()
    if key not in REWARD_PRESETS:
        names = ", ".join(sorted(REWARD_PRESETS))
        raise ValueError(f"неизвестный reward preset {name!r}; доступны: {names}")
    return REWARD_PRESETS[key]
