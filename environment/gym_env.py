"""Gymnasium-среда TacticalAI (CP2, CP5, CP6, CP8).

Один шаг среды — один цикл принятия решения, а не один тик `World`:
индекс действия декодируется кодеком CP4, затем `World.step()` крутится
до `frame_skip` тиков (по умолчанию `config.decision_interval = 5`) с
досрочным разрывом кадра по правилам P-08:

* появился новый id контакта у управляемого отделения;
* действие `FIRE_AT`, а цель больше не видна;
* действие отклонено миром (`rejected_actions`);
* эпизод завершён (`done` / `truncated`).

Правила отправки действий в кадре (P-07): `MOVE_TO`, `WITHDRAW_TO`, `HOLD`,
`SET_POSTURE` отправляются один раз в начале кадра; `FIRE_AT` — каждый тик.

Противники по умолчанию управляются скриптовой политикой через
`ScriptedActionSource` (P-10). Политика агента получает только наблюдение
(CP6: версия 2 по умолчанию, 352 признака) и маску `action_masks()`;
`Director` не используется.

CP6: среда владеет `ContactSlotTable` (стабильные слоты контактов 0..3 на
эпизод). Таблица обновляется в моменты формирования наблюдения и маски, а
один и тот же порядок слотов передаётся в `observe`, `action_mask`,
`decode_index`, `encode_index`.

CP8: семантика terminated/truncated и расширенная награда. Естественное
завершение (`terminated=True`) начисляет терминальную награду по исходу;
обрыв по лимиту тиков (`truncated=True`) терминальной награды не получает —
исход `World._compare_forces()` остаётся информационным и не превращается в
победу/поражение (Gymnasium bootstrap в PPO). В `info` добавлено
`termination_reason` (`natural`/`time_limit`/None), в награду — компоненты
`ammo` и `objective_progress` (potential-based shaping; `gamma` задаётся
параметром среды).
"""

from __future__ import annotations

import math

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from environment.action_source import ActionSource, ScriptedActionSource
from environment.action_space import (
    action_count,
    action_mask,
    decode_index,
    passable_cells,
)
from environment.contact_slots import ContactSlotTable
from environment.observations import (
    OBSERVATION_VERSION,
    observation_size,
    observation_spec,
    observe,
)
from environment.rewards import (
    DEFAULT_CASUALTY_WEIGHT,
    DEFAULT_DRAW_REWARD,
    DEFAULT_LOSS_REWARD,
    DEFAULT_WIN_REWARD,
    RewardBreakdown,
    RewardConfig,
    RewardModel,
)
from environment.termination import NATURAL as TERMINATION_NATURAL
from environment.termination import TIME_LIMIT as TERMINATION_TIME_LIMIT
from simulation.actions import Action, ActionType
from simulation.config import SimConfig
from simulation.scenarios import build_scenario
from simulation.units import Side, SquadState
from simulation.world import Outcome, World

# Коды причин досрочного завершения кадра (info["early_break"]).
EARLY_BREAK_NEW_CONTACT = "new_contact"
EARLY_BREAK_TARGET_LOST = "target_lost"
EARLY_BREAK_REJECTED_ACTION = "rejected_action"
EARLY_BREAK_DONE = "done"
EARLY_BREAK_TRUNCATED = "truncated"

# Реэкспорт констант награды по умолчанию (CP2-совместимость; CP3 — RewardConfig).
WIN_REWARD = DEFAULT_WIN_REWARD
DRAW_REWARD = DEFAULT_DRAW_REWARD
LOSS_REWARD = DEFAULT_LOSS_REWARD


def _other_side(side: Side) -> Side:
    return Side.ENEMY if side is Side.FRIENDLY else Side.FRIENDLY


class TacticalEnv(gym.Env):
    """Дискретная среда боя «отделение против отделения».

    Пространство действий — `Discrete(action_count(map_size))` (5 008 для
    карты 50×50). Наблюдение — `Box(-1, 1, (352,), float32)` по умолчанию
    (observation v2, CP6); при `observation_version=1` — `(57,)`. Маска
    допустимых действий доступна через `action_masks()` (контракт
    `sb3-contrib`).

    `world` позволяет передать заранее собранный (в т.ч. мультиотрядный)
    World для тестов/кастомных сценариев; тогда `scenario_id`, `config` и
    `max_ticks` берутся из него.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        scenario_id: str = "A",
        seed: int | None = None,
        config: SimConfig | None = None,
        *,
        squad_id: str = "blue-1",
        frame_skip: int | None = None,
        max_ticks: int | None = None,
        opponent_sources: dict[str, ActionSource] | None = None,
        casualty_weight: float | None = None,
        reward_config: RewardConfig | None = None,
        observation_version: int = OBSERVATION_VERSION,
        world: World | None = None,
        gamma: float = 0.99,
    ) -> None:
        super().__init__()
        if world is not None:
            self.world = world
            self.config = world.config
            self.scenario_id = str(getattr(world, "scenario_id", scenario_id))
        else:
            self.config = config if config is not None else SimConfig.load()
            self.scenario_id = scenario_id
            self.world = build_scenario(
                scenario_id,
                seed=seed,
                config=self.config,
                max_ticks=max_ticks,
            )
        self.squad_id = squad_id
        self.frame_skip = int(
            self.config.decision_interval if frame_skip is None else frame_skip
        )
        if self.frame_skip < 1:
            raise ValueError("frame_skip должен быть >= 1")
        if reward_config is not None and casualty_weight is not None:
            raise ValueError(
                "нельзя задавать одновременно reward_config и casualty_weight"
            )
        if reward_config is None:
            weight = (
                DEFAULT_CASUALTY_WEIGHT
                if casualty_weight is None
                else float(casualty_weight)
            )
            reward_config = RewardConfig(casualty_weight=weight)
        self.reward_config = reward_config
        self.reward_model = RewardModel(reward_config)
        gamma_value = float(gamma)
        if not (0.0 < gamma_value <= 1.0) or not math.isfinite(gamma_value):
            raise ValueError("gamma должен быть в (0, 1]")
        self.gamma = gamma_value

        if squad_id not in self.world.squads:
            raise ValueError(f"нет отделения {squad_id!r} в мире")

        other_ids = [sid for sid in self.world.squads if sid != squad_id]
        if opponent_sources is None:
            self.opponent_sources: dict[str, ActionSource] = {
                sid: ScriptedActionSource() for sid in other_ids
            }
        else:
            for sid in opponent_sources:
                if sid == squad_id:
                    raise ValueError("управляемое отделение не может быть противником")
                if sid not in self.world.squads:
                    raise ValueError(f"неизвестное отделение противника: {sid!r}")
            self.opponent_sources = dict(opponent_sources)

        # observation_spec проверяет версию (ValueError для неизвестной/нечисловой).
        self.observation_spec = observation_spec(observation_version)
        self.observation_version = int(self.observation_spec["version"])
        self.action_space = spaces.Discrete(action_count(self.config.map_size))
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(observation_size(self.observation_version),),
            dtype=np.float32,
        )
        self.contact_slots = ContactSlotTable()

        self._known_contacts: set[str] = set()
        self._passable: np.ndarray | None = None
        self._done = False
        self._objective_point_pos: tuple[float, float] | None = None
        self._objective_initial_distance: float | None = None
        self._objective_prev_potential: float = 0.0

    @property
    def casualty_weight(self) -> float:
        """Вес потерь из текущей RewardConfig (обратная совместимость с CP2)."""
        return float(self.reward_config.casualty_weight)

    # --- Gymnasium API -----------------------------------------------------

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        """Сбросить мир и собственное состояние среды (Director не создаётся)."""
        super().reset(seed=seed)
        self.world.reset(seed=seed)
        for source in self.opponent_sources.values():
            source.reset(seed=self.world.seed)
        self._known_contacts = set()
        self._passable = None
        self._done = False
        self.contact_slots.reset()
        # CP8: потенциал продвижения к цели отсчитывается от состояния reset.
        self._objective_point_pos = self._objective_point()
        if self._objective_point_pos is not None:
            squad = self.world.squads[self.squad_id]
            self._objective_initial_distance = math.dist(
                (float(squad.position[0]), float(squad.position[1])),
                self._objective_point_pos,
            )
        else:
            self._objective_initial_distance = None
        self._objective_prev_potential = self.reward_model.objective_potential(
            self._objective_initial_distance,
            self._objective_initial_distance,
        )

        view = self.world.view_for(self.squad_id)
        self._passable = passable_cells(view)
        slots = self._sync_contact_slots(view)
        observation = observe(
            view,
            version=self.observation_version,
            contact_slots=slots,
        )
        info = {
            "ticks": 0,
            "early_break": (),
            "events": [],
            "rejected_actions": {},
            "decision_tick": int(self.world.tick),
            "outcome": self.world.outcome.label,
            "termination_reason": None,
            "reward_breakdown": RewardBreakdown().to_dict(),
        }
        return observation, info

    def _ensure_not_done(self) -> None:
        if self._done or self.world.outcome is not Outcome.ONGOING:
            raise RuntimeError("эпизод завершён, вызовите reset()")

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Выполнить один цикл решения: декодировать индекс и прокрутить кадр."""
        self._ensure_not_done()
        decision_view = self.world.view_for(self.squad_id)
        decision_slots = self._sync_contact_slots(decision_view)
        decoded = decode_index(action, decision_view, contact_slots=decision_slots)
        return self._run_frame(decoded)

    def step_action(
        self, action: Action
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Выполнить кадр для явного Action (путь ScriptedActionSource, CP7).

        Отличается от step(index) только способом задания действия: индекс
        декодируется через таблицу слотов, а Action (включая изготовку в
        MOVE_TO) исполняется как есть. Награда, early break, противники и
        наблюдение — тот же кадровый цикл.
        """
        self._ensure_not_done()
        if not isinstance(action, Action):
            raise TypeError(
                f"step_action ожидает Action, получено {type(action).__name__}"
            )
        # Как и в step(): синхронизируем таблицу слотов на снимке решения.
        self._sync_contact_slots(self.world.view_for(self.squad_id))
        return self._run_frame(action)

    def _run_frame(
        self, decoded: Action
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        decision_tick = int(self.world.tick)
        decision_view = self.world.view_for(self.squad_id)

        # Известные контакты на момент данного решения (источник — SquadView).
        self._known_contacts = {
            contact.squad_id for contact in decision_view.visible_contacts()
        }
        opponent_actions = self._collect_opponent_actions()

        own_side = self.world.squads[self.squad_id].side
        enemy_side = _other_side(own_side)
        own_casualties = self._casualties(own_side)
        enemy_casualties = self._casualties(enemy_side)
        own_ammo = self._ammo(own_side)
        hold_progress = int(self.world.hold_progress.get(self.squad_id, 0))

        ticks = 0
        reasons: list[str] = []
        events: list[str] = []
        rejected: dict[str, list[str]] = {}
        breakdown = RewardBreakdown()
        result = None

        while ticks < self.frame_skip:
            actions = self._frame_actions(decoded, opponent_actions, ticks)
            result = self.world.step(actions)
            ticks += 1
            events.extend(result.events)
            for sid, errors in result.rejected_actions.items():
                rejected.setdefault(sid, []).extend(errors)

            own_now = self._casualties(own_side)
            enemy_now = self._casualties(enemy_side)
            own_ammo_now = self._ammo(own_side)
            hold_now = int(self.world.hold_progress.get(self.squad_id, 0))
            breakdown = breakdown + self.reward_model.tick_breakdown(
                own_casualties_delta=own_now - own_casualties,
                enemy_casualties_delta=enemy_now - enemy_casualties,
                hold_progress_delta=hold_now - hold_progress,
                ticks=1,
                own_ammo_spent=own_ammo - own_ammo_now,
            )
            own_casualties, enemy_casualties = own_now, enemy_now
            own_ammo = own_ammo_now
            hold_progress = hold_now

            current_view = self.world.view_for(self.squad_id)
            current_ids = {
                contact.squad_id for contact in current_view.visible_contacts()
            }
            if current_ids - self._known_contacts:
                reasons.append(EARLY_BREAK_NEW_CONTACT)
                self._known_contacts.update(current_ids)
            if (
                decoded.kind is ActionType.FIRE_AT
                and current_view.contact_for(decoded.target_squad or "") is None
            ):
                reasons.append(EARLY_BREAK_TARGET_LOST)
            if result.rejected_actions:
                reasons.append(EARLY_BREAK_REJECTED_ACTION)
            if result.done:
                reasons.append(
                    EARLY_BREAK_TRUNCATED if result.truncated else EARLY_BREAK_DONE
                )
            if reasons:
                break

        assert result is not None
        termination_reason: str | None = None
        if result.done:
            self._done = True
            if result.terminated:
                termination_reason = TERMINATION_NATURAL
                # Терминальная награда — только за игровой исход.
                breakdown = breakdown + self.reward_model.terminal_breakdown(
                    self.world.outcome, own_side
                )
            else:
                # Лимит тиков: исход не начисляется как победа/поражение;
                # PPO/SB3 bootstrap-ит стоимость последнего наблюдения.
                termination_reason = TERMINATION_TIME_LIMIT

        # Potential-based shaping продвижения к цели (CP8-C/D).
        if float(self.reward_config.objective_progress_weight) > 0.0:
            next_potential = (
                0.0 if result.terminated else self._current_objective_potential()
            )
            shaping = self.reward_model.objective_shaping(
                self._objective_prev_potential,
                next_potential,
                self.gamma,
            )
            breakdown = breakdown + RewardBreakdown(objective_progress=shaping)
            self._objective_prev_potential = next_potential

        reward = float(breakdown.total)
        final_view = self.world.view_for(self.squad_id)
        final_slots = self._sync_contact_slots(final_view)
        observation = observe(
            final_view,
            version=self.observation_version,
            contact_slots=final_slots,
        )
        info = {
            "ticks": ticks,
            "early_break": tuple(reasons),
            "events": events,
            "rejected_actions": rejected,
            "decision_tick": decision_tick,
            "outcome": self.world.outcome.label,
            "termination_reason": termination_reason,
            "reward_breakdown": breakdown.to_dict(),
        }
        return observation, reward, bool(result.terminated), bool(result.truncated), info

    def action_masks(self) -> np.ndarray:
        """Булева маска допустимых действий (5 008) для управляемого отделения."""
        view = self.world.view_for(self.squad_id)
        if self._passable is None:
            self._passable = passable_cells(view)
        slots = self._sync_contact_slots(view)
        return action_mask(view, passable=self._passable, contact_slots=slots)

    # --- внутренние помощники ---------------------------------------------

    def _sync_contact_slots(self, view):
        """Обновить таблицу слотов по снимку и вернуть упорядоченные слоты."""
        self.contact_slots.update(view)
        return self.contact_slots.slot_contacts(view)

    def _collect_opponent_actions(self) -> dict[str, Action]:
        actions: dict[str, Action] = {}
        for sid, source in self.opponent_sources.items():
            squad = self.world.squads.get(sid)
            if squad is None:
                continue
            if squad.state is SquadState.DESTROYED or squad.strength <= 0:
                continue
            actions[sid] = source.select(self.world.view_for(squad))
        return actions

    def _frame_actions(
        self,
        controlled_action: Action,
        opponent_actions: dict[str, Action],
        tick_index: int,
    ) -> dict[str, Action]:
        """Действия на тик кадра: FIRE_AT повторяется, остальные — один раз."""
        actions: dict[str, Action] = {}
        if tick_index == 0 or controlled_action.kind is ActionType.FIRE_AT:
            actions[self.squad_id] = controlled_action
        for sid, action in opponent_actions.items():
            if tick_index == 0 or action.kind is ActionType.FIRE_AT:
                actions[sid] = action
        return actions

    def _casualties(self, side: Side) -> int:
        return sum(
            squad.casualty_count
            for squad in self.world.squads.values()
            if squad.side is side
        )

    def _ammo(self, side: Side) -> float:
        return float(
            sum(
                squad.ammo
                for squad in self.world.squads.values()
                if squad.side is side
            )
        )

    def _objective_point(self) -> tuple[float, float] | None:
        """Цель для shaping: приказ отделения, иначе первая точка сценария."""
        squad = self.world.squads[self.squad_id]
        order = getattr(squad, "current_order", None)
        objective = getattr(order, "objective_pos", None)
        if objective is not None:
            return (float(objective[0]), float(objective[1]))
        if self.world.objectives:
            point = self.world.objectives[0]
            return (float(point[0]), float(point[1]))
        return None

    def _current_objective_potential(self) -> float:
        if self._objective_point_pos is None:
            return 0.0
        squad = self.world.squads[self.squad_id]
        distance = math.dist(
            (float(squad.position[0]), float(squad.position[1])),
            self._objective_point_pos,
        )
        return self.reward_model.objective_potential(
            distance,
            self._objective_initial_distance,
        )
