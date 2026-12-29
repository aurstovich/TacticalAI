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
import statistics
from typing import Any

import numpy as np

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


def _result_for(outcome: Outcome, own_side: Side) -> str:
    if outcome is Outcome.ONGOING:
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
    result: str  # "win" | "draw" | "loss" | "ongoing"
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

    @property
    def outcome_label(self) -> str:
        return self.outcome.label

    @property
    def reward_breakdown(self) -> dict[str, float]:
        return {
            "casualties": float(self.reward_casualties),
            "hold_progress": float(self.reward_hold_progress),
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
        }


def _evaluate_with_stepper(
    env,
    step_once,
    *,
    seed: int | None,
    policy_name: str,
) -> EpisodeMetrics:
    """Общий цикл сбора метрик; step_once(observation) делает один шаг env."""
    observation, _ = env.reset(seed=seed)
    world = env.world
    own_side = world.squads[env.squad_id].side
    enemy_side = _other_side(own_side)
    initial_own_casualties = _side_casualties(world, own_side)
    initial_enemy_casualties = _side_casualties(world, enemy_side)
    initial_own_ammo = _side_ammo(world, own_side)
    initial_enemy_ammo = _side_ammo(world, enemy_side)

    steps = 0
    ticks = 0
    total_reward = 0.0
    breakdown_totals = {
        "casualties": 0.0,
        "hold_progress": 0.0,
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

    while True:
        observation, reward, terminated, truncated, info = step_once(observation)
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
        result=_result_for(outcome, own_side),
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
        return env.step(action)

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
        return env.step_action(source.select(view))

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
            "hold_progress": statistics.fmean(ep.reward_hold_progress for ep in self.episodes),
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

    def summary(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "policy_name": self.policy_name,
            "episodes": self.count,
            "wins": self.wins,
            "draws": self.draws,
            "losses": self.losses,
            "truncated": self.truncated_count,
            "win_rate": self.win_rate,
            "draw_rate": self.draw_rate,
            "loss_rate": self.loss_rate,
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
            f"truncated {report.truncated_count}",
            f"  Награда: средняя {report.mean_reward:.3f} "
            f"(за шаг {report.mean_reward_per_step:.4f}, за тик {report.mean_reward_per_tick:.4f}); "
            f"компоненты: потери {mb['casualties']:.3f}, удержание {mb['hold_progress']:.3f}, "
            f"время {mb['time']:.3f}, исход {mb['terminal']:.3f}",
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
