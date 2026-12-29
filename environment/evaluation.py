"""Оценочный харнесс и метрики для TacticalEnv (CP3).

Харнесс не импортирует `gymnasium`, `stable_baselines3` и `torch`: политика —
это функция ``policy(observation, action_mask) -> index``. Модель PPO в CP7
подключается обёрткой вида::

    def model_policy(obs, mask):
        action, _ = model.predict(obs, action_masks=mask, deterministic=True)
        return int(action)

    report = evaluate_policy(env, model_policy, seeds=range(1, 51), policy_name="ppo")

Встроенные референсные политики: ``hold_policy`` (всегда HOLD) и
``make_random_policy(seed)`` (равномерный выбор по маске).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
import math
import statistics
from typing import Any

import numpy as np

from environment.action_space import action_kind_from_index
from environment.termination import (
    NATURAL as TERMINATION_NATURAL,
    ONGOING as TERMINATION_ONGOING,
    TIME_LIMIT as TERMINATION_TIME_LIMIT,
)
from simulation.units import Side
from simulation.world import Outcome

PolicyFn = Callable[[np.ndarray, np.ndarray], int]


# --- встроенные референсные политики ---------------------------------------


def hold_policy(observation: np.ndarray, action_mask: np.ndarray) -> int:
    """Всегда выбирает HOLD (индекс 0)."""
    return 0


def make_random_policy(seed: int = 0) -> PolicyFn:
    """Детерминированная случайная политика, равномерная по валидной маске."""
    rng = np.random.default_rng(seed)

    def policy(observation: np.ndarray, action_mask: np.ndarray) -> int:
        valid = np.flatnonzero(action_mask)
        if valid.size == 0:
            return 0
        return int(valid[int(rng.integers(valid.size))])

    return policy


# --- метрики одного эпизода -------------------------------------------------


def _other_side(side: Side) -> Side:
    return Side.ENEMY if side is Side.FRIENDLY else Side.FRIENDLY


def _side_casualties(world, side: Side) -> int:
    return sum(
        squad.casualty_count
        for squad in world.squads.values()
        if squad.side is side
    )


def _side_ammo(world, side: Side) -> float:
    return float(
        sum(
            squad.ammo
            for squad in world.squads.values()
            if squad.side is side
        )
    )


def _result_for(
    outcome: Outcome,
    own_side: Side,
    *,
    terminated: bool = True,
    truncated: bool = False,
) -> str:
    """Итог эпизода для W/D/L/T (CP8).

    Обрыв по лимиту времени (truncated) — отдельная категория ``truncated``:
    он не превращается в победу/поражение/ничью независимо от того, что
    вернул ``World._compare_forces()``. W/D/L считаются только для
    естественного завершения (terminated).
    """
    if truncated:
        return "truncated"
    if not terminated or outcome is Outcome.ONGOING:
        return "ongoing"
    if outcome is Outcome.DRAW:
        return "draw"
    winner = Side.FRIENDLY if outcome is Outcome.FRIENDLY_WIN else Side.ENEMY
    return "win" if winner is own_side else "loss"


@dataclass(frozen=True)
class EpisodeMetrics:
    """Метрики одного эпизода оценки (относительно управляемого отделения)."""

    seed: int | None
    scenario_id: str
    policy_name: str
    steps: int
    ticks: int
    outcome: Outcome
    result: str  # "win" | "draw" | "loss" | "truncated" | "ongoing"
    terminated: bool
    truncated: bool
    total_reward: float
    reward_casualties: float
    reward_hold_progress: float
    reward_time: float
    reward_terminal: float
    own_casualties: int
    enemy_casualties: int
    own_ammo_spent: float
    enemy_ammo_spent: float
    first_contact_tick: int | None
    max_contacts: int
    early_breaks: dict[str, int] = field(default_factory=dict)
    rejected_actions: int = 0
    path_not_found: int = 0
    reward_ammo: float = 0.0
    reward_objective_progress: float = 0.0
    action_counts: dict[str, int] = field(default_factory=dict)
    repeated_actions: int = 0
    max_hold_progress: int = 0
    reached_objective: bool = False

    @property
    def outcome_label(self) -> str:
        return self.outcome.label

    @property
    def termination_reason(self) -> str:
        if self.truncated:
            return TERMINATION_TIME_LIMIT
        if self.terminated:
            return TERMINATION_NATURAL
        return TERMINATION_ONGOING

    @property
    def action_share(self) -> dict[str, float]:
        total = sum(self.action_counts.values())
        if total == 0:
            return {}
        return {
            kind: count / total
            for kind, count in sorted(self.action_counts.items())
        }

    @property
    def reward_breakdown(self) -> dict[str, float]:
        return {
            "casualties": float(self.reward_casualties),
            "ammo": float(self.reward_ammo),
            "hold_progress": float(self.reward_hold_progress),
            "objective_progress": float(self.reward_objective_progress),
            "time": float(self.reward_time),
            "terminal": float(self.reward_terminal),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "scenario_id": self.scenario_id,
            "policy_name": self.policy_name,
            "steps": self.steps,
            "ticks": self.ticks,
            "outcome": self.outcome.name,
            "outcome_label": self.outcome.label,
            "result": self.result,
            "termination_reason": self.termination_reason,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "total_reward": float(self.total_reward),
            "reward_breakdown": self.reward_breakdown,
            "own_casualties": self.own_casualties,
            "enemy_casualties": self.enemy_casualties,
            "own_ammo_spent": float(self.own_ammo_spent),
            "enemy_ammo_spent": float(self.enemy_ammo_spent),
            "first_contact_tick": self.first_contact_tick,
            "max_contacts": self.max_contacts,
            "early_breaks": dict(self.early_breaks),
            "rejected_actions": self.rejected_actions,
            "path_not_found": self.path_not_found,
            "action_counts": dict(sorted(self.action_counts.items())),
            "action_share": self.action_share,
            "repeated_actions": self.repeated_actions,
            "max_hold_progress": self.max_hold_progress,
            "reached_objective": self.reached_objective,
        }


def _evaluate_with_stepper(
    env,
    step_once,
    *,
    seed: int | None,
    policy_name: str,
) -> EpisodeMetrics:
    """Общий цикл сбора метрик; step_once(observation) -> (kind, signature, шаг env)."""
    observation, _ = env.reset(seed=seed)
    world = env.world
    own_side = world.squads[env.squad_id].side
    enemy_side = _other_side(own_side)
    initial_own_casualties = _side_casualties(world, own_side)
    initial_enemy_casualties = _side_casualties(world, enemy_side)
    initial_own_ammo = _side_ammo(world, own_side)
    initial_enemy_ammo = _side_ammo(world, enemy_side)

    objective_point = None
    hold_radius = None
    if world.objectives:
        point = world.objectives[0]
        objective_point = (float(point[0]), float(point[1]))
        hold_radius = float(world.victory.objective_radius)

    steps = 0
    ticks = 0
    total_reward = 0.0
    breakdown_totals = {
        "casualties": 0.0,
        "ammo": 0.0,
        "hold_progress": 0.0,
        "objective_progress": 0.0,
        "time": 0.0,
        "terminal": 0.0,
    }
    early_breaks: Counter[str] = Counter()
    rejected_actions = 0
    path_not_found = 0
    first_contact_tick: int | None = None
    max_contacts = 0
    terminated = False
    truncated = False
    action_counts: Counter[str] = Counter()
    repeated_actions = 0
    previous_signature = None
    max_hold_progress = 0
    reached_objective = False

    def update_tactical_state() -> None:
        nonlocal max_hold_progress, reached_objective
        max_hold_progress = max(
            max_hold_progress,
            int(world.hold_progress.get(env.squad_id, 0)),
        )
        if objective_point is not None and not reached_objective:
            squad = world.squads.get(env.squad_id)
            if squad is not None:
                distance = math.dist(
                    (float(squad.position[0]), float(squad.position[1])),
                    objective_point,
                )
                if distance <= float(hold_radius):
                    reached_objective = True

    update_tactical_state()
    while True:
        label, signature, step_result = step_once(observation)
        observation, reward, terminated, truncated, info = step_result
        action_counts[str(label)] += 1
        if previous_signature is not None and signature == previous_signature:
            repeated_actions += 1
        previous_signature = signature
        steps += 1
        ticks += int(info["ticks"])
        total_reward += float(reward)
        breakdown = info.get("reward_breakdown", {})
        for key in breakdown_totals:
            breakdown_totals[key] += float(breakdown.get(key, 0.0))
        for reason in info["early_break"]:
            early_breaks[reason] += 1
        for errors in info["rejected_actions"].values():
            rejected_actions += len(errors)
        path_not_found += sum(
            "путь не найден" in event for event in info["events"]
        )
        contacts = world.view_for(env.squad_id).visible_contacts()
        if contacts and first_contact_tick is None:
            first_contact_tick = int(world.tick)
        max_contacts = max(max_contacts, len(contacts))
        update_tactical_state()
        if terminated or truncated:
            break

    outcome = world.outcome
    return EpisodeMetrics(
        seed=seed,
        scenario_id=str(getattr(env, "scenario_id", "")),
        policy_name=policy_name,
        steps=steps,
        ticks=ticks,
        outcome=outcome,
        result=_result_for(
            outcome,
            own_side,
            terminated=bool(terminated),
            truncated=bool(truncated),
        ),
        terminated=bool(terminated),
        truncated=bool(truncated),
        total_reward=float(total_reward),
        reward_casualties=float(breakdown_totals["casualties"]),
        reward_hold_progress=float(breakdown_totals["hold_progress"]),
        reward_time=float(breakdown_totals["time"]),
        reward_terminal=float(breakdown_totals["terminal"]),
        own_casualties=_side_casualties(world, own_side) - initial_own_casualties,
        enemy_casualties=_side_casualties(world, enemy_side) - initial_enemy_casualties,
        own_ammo_spent=initial_own_ammo - _side_ammo(world, own_side),
        enemy_ammo_spent=initial_enemy_ammo - _side_ammo(world, enemy_side),
        first_contact_tick=first_contact_tick,
        max_contacts=max_contacts,
        early_breaks=dict(sorted(early_breaks.items())),
        rejected_actions=rejected_actions,
        path_not_found=path_not_found,
        reward_ammo=float(breakdown_totals["ammo"]),
        reward_objective_progress=float(breakdown_totals["objective_progress"]),
        action_counts=dict(sorted(action_counts.items())),
        repeated_actions=repeated_actions,
        max_hold_progress=max_hold_progress,
        reached_objective=reached_objective,
    )


def evaluate_episode(
    env,
    policy: PolicyFn,
    *,
    seed: int | None = None,
    policy_name: str = "policy",
) -> EpisodeMetrics:
    """Прогнать один эпизод TacticalEnv до terminated/truncated и собрать метрики."""

    def step_once(observation):
        mask = env.action_masks()
        action = int(policy(observation, mask))
        label = action_kind_from_index(action, env.config.map_size).name
        result = env.step(action)
        return label, ("index", action), result

    return _evaluate_with_stepper(
        env, step_once, seed=seed, policy_name=policy_name
    )


def evaluate_source_episode(
    env,
    source,
    *,
    seed: int | None = None,
    policy_name: str = "scripted",
) -> EpisodeMetrics:
    """Эпизод с ActionSource (например, ScriptedActionSource) через step_action.

    Нужен для честного сравнения скрипта и модели в одном кадровом цикле
    TacticalEnv: Action источника (включая изготовку в MOVE_TO) исполняется
    как есть, без потери изготовки при кодировании в индекс (CP7).
    """
    source.reset(seed=seed)

    def step_once(observation):
        view = env.world.view_for(env.squad_id)
        action = source.select(view)
        label = action.kind.name
        signature = (
            label,
            action.target_pos,
            action.target_squad,
            None if action.posture is None else action.posture.name,
        )
        result = env.step_action(action)
        return label, signature, result

    return _evaluate_with_stepper(
        env, step_once, seed=seed, policy_name=policy_name
    )


# --- агрегированный отчёт ----------------------------------------------------


@dataclass(frozen=True)
class EvaluationReport:
    """Агрегат по серии эпизодов одной политики на одном сценарии."""

    scenario_id: str
    policy_name: str
    episodes: tuple[EpisodeMetrics, ...]

    def __post_init__(self) -> None:
        if not self.episodes:
            raise ValueError("отчёт должен содержать хотя бы один эпизод")

    @property
    def count(self) -> int:
        return len(self.episodes)

    def _count(self, result: str) -> int:
        return sum(1 for episode in self.episodes if episode.result == result)

    @property
    def wins(self) -> int:
        return self._count("win")

    @property
    def draws(self) -> int:
        return self._count("draw")

    @property
    def losses(self) -> int:
        return self._count("loss")

    @property
    def truncated_count(self) -> int:
        return sum(1 for episode in self.episodes if episode.truncated)

    @property
    def terminated_count(self) -> int:
        return sum(1 for episode in self.episodes if episode.terminated)

    def _rate(self, count: int) -> float:
        return count / self.count

    @property
    def win_rate(self) -> float:
        return self._rate(self.wins)

    @property
    def draw_rate(self) -> float:
        return self._rate(self.draws)

    @property
    def loss_rate(self) -> float:
        return self._rate(self.losses)

    @property
    def truncation_rate(self) -> float:
        return self._rate(self.truncated_count)

    @property
    def mean_reward(self) -> float:
        return statistics.fmean(ep.total_reward for ep in self.episodes)

    @property
    def mean_reward_per_step(self) -> float:
        steps = sum(ep.steps for ep in self.episodes)
        if steps == 0:
            return 0.0
        return sum(ep.total_reward for ep in self.episodes) / steps

    @property
    def mean_reward_per_tick(self) -> float:
        ticks = sum(ep.ticks for ep in self.episodes)
        if ticks == 0:
            return 0.0
        return sum(ep.total_reward for ep in self.episodes) / ticks

    @property
    def mean_reward_breakdown(self) -> dict[str, float]:
        return {
            "casualties": statistics.fmean(ep.reward_casualties for ep in self.episodes),
            "ammo": statistics.fmean(ep.reward_ammo for ep in self.episodes),
            "hold_progress": statistics.fmean(ep.reward_hold_progress for ep in self.episodes),
            "objective_progress": statistics.fmean(
                ep.reward_objective_progress for ep in self.episodes
            ),
            "time": statistics.fmean(ep.reward_time for ep in self.episodes),
            "terminal": statistics.fmean(ep.reward_terminal for ep in self.episodes),
        }

    @property
    def mean_steps(self) -> float:
        return statistics.fmean(ep.steps for ep in self.episodes)

    @property
    def mean_ticks(self) -> float:
        return statistics.fmean(ep.ticks for ep in self.episodes)

    @property
    def min_ticks(self) -> int:
        return min(ep.ticks for ep in self.episodes)

    @property
    def max_ticks(self) -> int:
        return max(ep.ticks for ep in self.episodes)

    @property
    def mean_ticks_per_step(self) -> float:
        steps = sum(ep.steps for ep in self.episodes)
        if steps == 0:
            return 0.0
        return sum(ep.ticks for ep in self.episodes) / steps

    @property
    def mean_own_casualties(self) -> float:
        return statistics.fmean(ep.own_casualties for ep in self.episodes)

    @property
    def mean_enemy_casualties(self) -> float:
        return statistics.fmean(ep.enemy_casualties for ep in self.episodes)

    @property
    def mean_own_ammo_spent(self) -> float:
        return statistics.fmean(ep.own_ammo_spent for ep in self.episodes)

    @property
    def mean_enemy_ammo_spent(self) -> float:
        return statistics.fmean(ep.enemy_ammo_spent for ep in self.episodes)

    @property
    def episodes_with_contact(self) -> int:
        return sum(1 for ep in self.episodes if ep.first_contact_tick is not None)

    @property
    def contact_rate(self) -> float:
        return self.episodes_with_contact / self.count

    @property
    def mean_first_contact_tick(self) -> float | None:
        ticks = [
            ep.first_contact_tick
            for ep in self.episodes
            if ep.first_contact_tick is not None
        ]
        return statistics.fmean(ticks) if ticks else None

    @property
    def max_contacts(self) -> int:
        return max(ep.max_contacts for ep in self.episodes)

    @property
    def early_break_counts(self) -> dict[str, int]:
        totals: Counter[str] = Counter()
        for episode in self.episodes:
            totals.update(episode.early_breaks)
        return dict(sorted(totals.items()))

    @property
    def mean_rejected_actions(self) -> float:
        return statistics.fmean(ep.rejected_actions for ep in self.episodes)

    @property
    def mean_path_not_found(self) -> float:
        return statistics.fmean(ep.path_not_found for ep in self.episodes)

    @property
    def action_counts(self) -> dict[str, int]:
        """Суммарные счётчики типов действий по всем эпизодам (CP8)."""
        totals: Counter[str] = Counter()
        for episode in self.episodes:
            totals.update(episode.action_counts)
        return dict(sorted(totals.items()))

    @property
    def action_share(self) -> dict[str, float]:
        """Доли типов действий (0..1) от общего числа шагов (CP8)."""
        totals = self.action_counts
        total = sum(totals.values())
        if total == 0:
            return {}
        return {kind: count / total for kind, count in totals.items()}

    @property
    def fire_share(self) -> float:
        return self.action_share.get("FIRE_AT", 0.0)

    @property
    def move_share(self) -> float:
        return self.action_share.get("MOVE_TO", 0.0)

    @property
    def withdraw_share(self) -> float:
        return self.action_share.get("WITHDRAW_TO", 0.0)

    @property
    def hold_share(self) -> float:
        return self.action_share.get("HOLD", 0.0)

    @property
    def set_posture_share(self) -> float:
        return self.action_share.get("SET_POSTURE", 0.0)

    @property
    def repeat_action_rate(self) -> float:
        """Доля шагов с повтором сигнатуры предыдущего действия (CP8).

        Знаменатель — число шагов, для которых есть предыдущий шаг в том же
        эпизоде: sum(max(steps - 1, 0)). Повтор — точное совпадение сигнатуры
        (индекс для PPO; тип+параметры для ActionSource).
        """
        comparisons = sum(max(ep.steps - 1, 0) for ep in self.episodes)
        if comparisons <= 0:
            return 0.0
        repeats = sum(ep.repeated_actions for ep in self.episodes)
        return repeats / comparisons

    @property
    def mean_max_hold_progress(self) -> float:
        return statistics.fmean(ep.max_hold_progress for ep in self.episodes)

    @property
    def objective_reach_rate(self) -> float:
        """Доля эпизодов, где управляемое отделение достигало радиуса цели."""
        return statistics.fmean(1.0 if ep.reached_objective else 0.0 for ep in self.episodes)

    @property
    def enemy_casualties_per_100_ammo(self) -> float:
        """Эффективность БК: потери противника на 100 единиц своего расхода БК."""
        own_ammo = sum(ep.own_ammo_spent for ep in self.episodes)
        if own_ammo <= 0.0:
            return 0.0
        enemy_casualties = sum(ep.enemy_casualties for ep in self.episodes)
        return 100.0 * enemy_casualties / own_ammo

    def summary(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "policy_name": self.policy_name,
            "episodes": self.count,
            "wins": self.wins,
            "draws": self.draws,
            "losses": self.losses,
            "truncated": self.truncated_count,
            "terminated": self.terminated_count,
            "win_rate": self.win_rate,
            "draw_rate": self.draw_rate,
            "loss_rate": self.loss_rate,
            "truncation_rate": self.truncation_rate,
            "mean_reward": self.mean_reward,
            "mean_reward_per_step": self.mean_reward_per_step,
            "mean_reward_per_tick": self.mean_reward_per_tick,
            "mean_reward_breakdown": self.mean_reward_breakdown,
            "mean_steps": self.mean_steps,
            "mean_ticks": self.mean_ticks,
            "min_ticks": self.min_ticks,
            "max_ticks": self.max_ticks,
            "mean_ticks_per_step": self.mean_ticks_per_step,
            "mean_own_casualties": self.mean_own_casualties,
            "mean_enemy_casualties": self.mean_enemy_casualties,
            "mean_own_ammo_spent": self.mean_own_ammo_spent,
            "mean_enemy_ammo_spent": self.mean_enemy_ammo_spent,
            "episodes_with_contact": self.episodes_with_contact,
            "contact_rate": self.contact_rate,
            "mean_first_contact_tick": self.mean_first_contact_tick,
            "max_contacts": self.max_contacts,
            "early_break_counts": self.early_break_counts,
            "mean_rejected_actions": self.mean_rejected_actions,
            "mean_path_not_found": self.mean_path_not_found,
            "action_counts": self.action_counts,
            "action_share": self.action_share,
            "fire_share": self.fire_share,
            "move_share": self.move_share,
            "withdraw_share": self.withdraw_share,
            "hold_share": self.hold_share,
            "set_posture_share": self.set_posture_share,
            "repeat_action_rate": self.repeat_action_rate,
            "mean_max_hold_progress": self.mean_max_hold_progress,
            "objective_reach_rate": self.objective_reach_rate,
            "enemy_casualties_per_100_ammo": self.enemy_casualties_per_100_ammo,
        }

    def to_dict(self, *, include_episodes: bool = True) -> dict[str, Any]:
        data = self.summary()
        if include_episodes:
            data["episode_metrics"] = [ep.to_dict() for ep in self.episodes]
        return data


def evaluate_policy(
    env,
    policy: PolicyFn,
    *,
    seeds: Iterable[int],
    policy_name: str = "policy",
) -> EvaluationReport:
    """Оценить политику на наборе seed; среда переиспользуется между эпизодами.

    ``env.reset(seed)`` сбрасывает RNG мира, состояние среды и (CP5)
    пересоздаёт карту сценария по seed: для C — новую процедурную карту, для
    A/B/symmetric — ту же детерминированную раскладку.
    """
    seed_list = list(seeds)
    if not seed_list:
        raise ValueError("seeds не должен быть пустым")
    episodes = tuple(
        evaluate_episode(env, policy, seed=int(seed), policy_name=policy_name)
        for seed in seed_list
    )
    return EvaluationReport(
        scenario_id=str(getattr(env, "scenario_id", "")),
        policy_name=policy_name,
        episodes=episodes,
    )


def evaluate_source_policy(
    env,
    source,
    *,
    seeds: Iterable[int],
    policy_name: str = "scripted",
) -> EvaluationReport:
    """Оценить ActionSource (скрипт) на серии seed через env.step_action."""
    seed_list = list(seeds)
    if not seed_list:
        raise ValueError("seeds не должен быть пустым")
    episodes = tuple(
        evaluate_source_episode(env, source, seed=int(seed), policy_name=policy_name)
        for seed in seed_list
    )
    return EvaluationReport(
        scenario_id=str(getattr(env, "scenario_id", "")),
        policy_name=policy_name,
        episodes=episodes,
    )


def format_report(report: EvaluationReport) -> str:
    """Человекочитаемая сводка отчёта (для CLI и логов)."""
    first_contact = (
        "—"
        if report.mean_first_contact_tick is None
        else f"{report.mean_first_contact_tick:.1f}"
    )
    breaks = (
        ", ".join(f"{key}={value}" for key, value in report.early_break_counts.items())
        or "—"
    )
    mb = report.mean_reward_breakdown
    return "\n".join(
        [
            f"Политика {report.policy_name} | сценарий {report.scenario_id} | эпизодов {report.count}",
            f"  Исходы: побед {report.wins} ({100.0 * report.win_rate:.1f}%), "
            f"ничьих {report.draws} ({100.0 * report.draw_rate:.1f}%), "
            f"поражений {report.losses} ({100.0 * report.loss_rate:.1f}%), "
            f"truncated (лимит времени, не W/D/L) {report.truncated_count} "
            f"({100.0 * report.truncation_rate:.1f}%)",
            f"  Награда: средняя {report.mean_reward:.3f} "
            f"(за шаг {report.mean_reward_per_step:.4f}, за тик {report.mean_reward_per_tick:.4f}); "
            f"компоненты: потери {mb['casualties']:.3f}, БК {mb['ammo']:.3f}, "
            f"удержание {mb['hold_progress']:.3f}, продвижение {mb['objective_progress']:.3f}, "
            f"время {mb['time']:.3f}, исход {mb['terminal']:.3f}",
            f"  Действия: FIRE_AT {100.0 * report.fire_share:.1f}%, "
            f"MOVE_TO {100.0 * report.move_share:.1f}%, "
            f"WITHDRAW_TO {100.0 * report.withdraw_share:.1f}%, "
            f"HOLD {100.0 * report.hold_share:.1f}%, "
            f"SET_POSTURE {100.0 * report.set_posture_share:.1f}%; "
            f"повтор действия {100.0 * report.repeat_action_rate:.1f}%; "
            f"достижение цели {100.0 * report.objective_reach_rate:.1f}% "
            f"(средний max hold {report.mean_max_hold_progress:.1f}); "
            f"потерь противника на 100 БК {report.enemy_casualties_per_100_ammo:.2f}",
            f"  Шаги: {report.mean_steps:.1f}; тики: {report.mean_ticks:.1f} "
            f"(min {report.min_ticks}, max {report.max_ticks}; "
            f"{report.mean_ticks_per_step:.2f} тиков/шаг)",
            f"  Потери: свои {report.mean_own_casualties:.2f}, противника {report.mean_enemy_casualties:.2f}; "
            f"БК: свои {report.mean_own_ammo_spent:.1f}, противника {report.mean_enemy_ammo_spent:.1f}",
            f"  Контакты: эпизодов с контактом {report.episodes_with_contact}/{report.count} "
            f"({100.0 * report.contact_rate:.1f}%), средний тик первого контакта {first_contact}, "
            f"макс. контактов {report.max_contacts}",
            f"  Early break: {breaks}; отклонённых действий {report.mean_rejected_actions:.2f}; "
            f"«путь не найден» {report.mean_path_not_found:.2f}",
        ]
    )
