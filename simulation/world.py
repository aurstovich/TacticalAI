"""Мир: истинное состояние симуляции и игровой цикл.

World не импортирует pygame, ai и visualization — логика симуляции полностью
независима от графики и от того, кто принимает решения.

Порядок шага (ТЗ §10):
  1. тик
  2. обнаружение и старение контактов
  3. валидация и применение действий, построение маршрутов
  4. движение
  5. огневое взаимодействие
  6. потери, мораль, усталость, БК, состояния
  7. проверка завершения сценария
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import IntEnum

import numpy as np

from simulation import combat
from simulation.actions import Action, ActionType, Posture, validate_action_against
from simulation.config import SimConfig
from simulation.detection import active_contacts, age_contacts, update_contacts
from simulation.map import GameMap
from simulation.orders import Order
from simulation.pathfinding import find_path
from simulation.units import Side, Squad, SquadState
from simulation.view import SquadView, make_squad_view


class Outcome(IntEnum):
    """Итог сценария."""

    ONGOING = 0
    FRIENDLY_WIN = 1
    ENEMY_WIN = 2
    DRAW = 3

    @property
    def label(self) -> str:
        return {
            Outcome.ONGOING: "продолжается",
            Outcome.FRIENDLY_WIN: "победа синих",
            Outcome.ENEMY_WIN: "победа красных",
            Outcome.DRAW: "ничья",
        }[self]


@dataclass
class StepResult:
    """Результат одного тика.

    done        — эпизод остановлен (терминальное или усечённое завершение);
    terminated  — бой завершился естественно (победа/поражение/ничья);
    truncated   — эпизод оборван лимитом тиков.

    terminated и truncated взаимоисключающи; для будущей Gymnasium-среды это
    ровно те два флага, которые ожидает API. done оставлен для совместимости
    с существующим кодом GUI/headless.
    """

    tick: int
    done: bool
    outcome: Outcome
    events: list[str] = field(default_factory=list)
    rejected_actions: dict[str, list[str]] = field(default_factory=dict)
    truncated: bool = False

    @property
    def terminated(self) -> bool:
        """Бой завершён по игровым правилам, а не по лимиту времени."""
        return self.done and not self.truncated


@dataclass
class VictoryRule:
    """Правило победы сценария."""

    mode: str = "attrition"  # "attrition" | "objective"
    hold_ticks: int = 30
    objective_radius: float = 2.0


class World:
    """Истинное состояние боя и пошаговый цикл."""

    def __init__(
        self,
        game_map: GameMap,
        squads: list[Squad],
        config: SimConfig,
        seed: int | None = None,
        objectives: list[tuple[float, float]] | None = None,
        victory: VictoryRule | None = None,
        max_ticks: int | None = None,
    ) -> None:
        self.map = game_map
        self.config = config
        # Отдельный снимок конфигурации для SquadView. Копия делается один раз
        # на мир (не на тик): политика не может через снимок изменить даже
        # низкоуровневым object.__setattr__ конфигурацию самой симуляции.
        self._view_config = replace(config)
        self.seed = seed
        self.objectives = [(float(x), float(y)) for x, y in (objectives or [])]
        self.victory = victory or VictoryRule(hold_ticks=config.hold_ticks,
                                             objective_radius=config.hold_radius)
        self.max_ticks = int(max_ticks if max_ticks is not None else config.max_ticks)
        self.squads: dict[str, Squad] = {squad.id: squad for squad in squads}
        self.spawns: dict[str, tuple[float, float]] = {
            squad.id: (float(squad.position[0]), float(squad.position[1]))
            for squad in squads
        }
        self._initial = [squad.copy() for squad in squads]
        self.rng = np.random.default_rng(seed)
        self.tick = 0
        self.outcome = Outcome.ONGOING
        self.truncated = False
        self.hold_progress: dict[str, int] = {squad.id: 0 for squad in squads}
        self.events: list[str] = []
        self.rejected_actions: dict[str, list[str]] = {}
        # Фабрика карты для reset(seed); None — карта не пересоздаётся (CP5).
        self._map_factory: Callable[[int | None], GameMap] | None = None

    # --- сброс -------------------------------------------------------------

    def set_map_factory(self, factory: Callable[[int | None], GameMap]) -> None:
        """Задать фабрику карты: reset(seed) пересоздаёт карту по текущему seed.

        Сценарии (`build_scenario`) задают фабрику для всех сценариев:
        A/B/symmetric детерминированы и не зависят от seed, C генерирует новую
        процедурную карту на каждый seed. Без фабрики карта остаётся прежней
        (поведение World, созданного вручную).
        """
        self._map_factory = factory

    def reset(self, seed: int | None = None) -> None:
        """Вернуть мир в начальное состояние (ТЗ §14).

        CP5: при заданной фабрике карта пересоздаётся по итоговому seed;
        для сценария C смена seed в reset(seed) даёт новую карту.
        """
        if seed is not None:
            self.seed = seed
        if self._map_factory is not None:
            self.map = self._map_factory(self.seed)
        self.squads = {squad.id: squad.copy() for squad in self._initial}
        self.rng = np.random.default_rng(self.seed)
        self.tick = 0
        self.outcome = Outcome.ONGOING
        self.truncated = False
        self.hold_progress = {squad_id: 0 for squad_id in self.squads}
        self.events = []
        self.rejected_actions = {}

    # --- доступ к состоянию ------------------------------------------------

    def squad(self, squad_id: str) -> Squad:
        return self.squads[squad_id]

    def squads_of(self, side: Side) -> list[Squad]:
        return [squad for squad in self.squads.values() if squad.side is side]

    def living_squads(self, side: Side) -> list[Squad]:
        """Отделения стороны, сохранившие личный состав."""
        return [
            squad
            for squad in self.squads_of(side)
            if squad.state is not SquadState.DESTROYED and squad.strength > 0
        ]

    def fighting_squads(self, side: Side) -> list[Squad]:
        """Отделения, способные продолжать бой: живы и не отступили."""
        return [
            squad
            for squad in self.living_squads(side)
            if squad.state is not SquadState.ROUTED
        ]

    def view_for(self, squad_or_id) -> SquadView:
        """Неизменяемый снимок для внешнего потребителя."""
        squad = squad_or_id if isinstance(squad_or_id, Squad) else self.squads[squad_or_id]
        return make_squad_view(
            tick=self.tick,
            squad=squad,
            config=self._view_config,
            grid=self.map.grid,
            objectives=self.objectives,
            hold_progress=self.hold_progress.get(squad.id, 0),
            spawn=self.spawns[squad.id],
            max_ticks=self.max_ticks,
        )

    def truth_state(self) -> dict:
        """Структурированный снимок истинного состояния (для отчётов и тестов)."""
        return {
            "tick": self.tick,
            "seed": self.seed,
            "outcome": int(self.outcome),
            "squads": {
                squad.id: {
                    "side": int(squad.side),
                    "position": [float(squad.position[0]), float(squad.position[1])],
                    "strength": squad.strength,
                    "wounded": squad.wounded_count,
                    "killed": squad.killed_count,
                    "morale": round(float(squad.morale), 4),
                    "fatigue": round(float(squad.fatigue), 4),
                    "ammo": round(float(squad.ammo), 2),
                    "state": int(squad.state),
                    "contacts": sorted(squad.contacts),
                }
                for squad in self.squads.values()
            },
        }

    def initial_orders(self) -> dict[str, Order | None]:
        return {squad.id: squad.current_order for squad in self.squads.values()}

    # --- основной шаг ------------------------------------------------------

    def step(
        self,
        actions: dict[str, Action] | None = None,
        actions_provider=None,
    ) -> StepResult:
        """Выполнить один тик. actions — действия по id отделения.

        actions_provider — функция (world) -> actions, вызываемая сразу после
        фазы обнаружения. Так внешний управляющий слой (Director) принимает
        решения по уже обновлённым контактам текущего тика, не дожидаясь
        следующего шага расписания.
        """
        if self.outcome is not Outcome.ONGOING:
            raise RuntimeError("сценарий завершён, вызовите reset()")
        if actions is not None and actions_provider is not None:
            raise ValueError("нельзя передать одновременно actions и actions_provider")
        self.tick += 1
        self.events = []
        self.rejected_actions = {}

        # 2. Обнаружение: контакты обновляются, старые стареют.
        self._update_detection()

        # 3. Применение действий и построение маршрутов.
        if actions_provider is not None:
            actions = actions_provider(self)
        self._apply_actions(actions or {})

        # 4. Движение.
        moving = self._move_squads()

        # 5. Огневой контакт.
        pairs = self._collect_firing_pairs()
        results = combat.resolve_exchange(pairs, self.map, self.config, self.rng)

        # 6. Потери, мораль, усталость, состояния.
        self.events.extend(combat.apply_results(results, self.squads, self.config, self.rng))
        combat.update_fatigue(self.squads, self.config, moving)
        self._force_rout_retreat()
        self.events.extend(combat.update_squad_status(self.squads, self.config))

        # 7. Завершение сценария.
        self._update_hold_progress()
        self._check_outcome()

        return StepResult(
            tick=self.tick,
            done=self.outcome is not Outcome.ONGOING,
            outcome=self.outcome,
            events=list(self.events),
            rejected_actions={key: list(value) for key, value in self.rejected_actions.items()},
            truncated=self.truncated,
        )

    # --- внутренние шаги ---------------------------------------------------

    def _update_detection(self) -> None:
        squads = list(self.squads.values())
        newly_seen: dict[str, list[str]] = {}
        for observer in squads:
            if observer.state is SquadState.DESTROYED or observer.strength <= 0:
                continue
            first_seen = update_contacts(
                observer, squads, self.map, self.config, self.tick, self.rng
            )
            newly_seen[observer.id] = first_seen
        for observer in squads:
            age_contacts(observer, self.tick, self.config)
        self.newly_seen = newly_seen

    def _apply_actions(self, actions: dict[str, Action]) -> None:
        for squad in self.squads.values():
            squad.firing_target = None

        for squad_id in sorted(actions):
            squad = self.squads.get(squad_id)
            if squad is None:
                self.rejected_actions[squad_id] = [f"неизвестное отделение {squad_id}"]
                continue
            if squad.state is SquadState.DESTROYED or squad.strength <= 0:
                self.rejected_actions[squad_id] = ["отделение уничтожено"]
                continue
            if squad.state is SquadState.ROUTED:
                # Отступающее отделение не принимает приказов от политики.
                self.rejected_actions[squad_id] = ["отделение отступает"]
                continue

            action = actions[squad_id]
            known = {
                contact.squad_id
                for contact in active_contacts(squad)
            }
            errors = validate_action_against(
                action, squad_id, known, self.map.size
            )
            if errors:
                self.rejected_actions[squad_id] = errors
                continue

            # Дальность проверяется миром: политика может ошибиться, но
            # молча игнорировать FIRE_AT нельзя — это скрывает ошибки.
            if action.kind is ActionType.FIRE_AT:
                defender = self.squads.get(action.target_squad or "")
                if defender is None:
                    self.rejected_actions[squad_id] = ["FIRE_AT: цель не существует"]
                    continue
                distance = math.dist(
                    (float(squad.position[0]), float(squad.position[1])),
                    (float(defender.position[0]), float(defender.position[1])),
                )
                if distance > self.config.engage_range:
                    self.rejected_actions[squad_id] = [
                        f"FIRE_AT: цель на {distance:.1f} вне дальности "
                        f"{self.config.engage_range:g}"
                    ]
                    continue

            self._execute_action(squad, action)

    def _execute_action(self, squad: Squad, action: Action) -> None:
        if action.posture is not None:
            squad.posture = action.posture

        if action.kind is ActionType.HOLD:
            squad.clear_path()
            if action.posture is None and squad.posture is Posture.MOVING:
                squad.posture = Posture.DEFENSIVE
        elif action.kind is ActionType.SET_POSTURE:
            squad.clear_path()
        elif action.kind in (ActionType.MOVE_TO, ActionType.WITHDRAW_TO):
            self._set_route(squad, action.target_pos, retreat=action.kind is ActionType.WITHDRAW_TO)
        elif action.kind is ActionType.FIRE_AT:
            squad.firing_target = action.target_squad
            squad.clear_path()

    def _set_route(self, squad: Squad, target, retreat: bool = False) -> None:
        if target is None:
            return
        path = find_path(self.map, squad.position, target)
        if path is None:
            self.events.append(f"{squad.side.label} {squad.name}: путь не найден")
            squad.clear_path()
            return
        # Первая клетка — текущая позиция, её проходить не нужно.
        squad.path = list(path[1:]) if len(path) > 1 else []
        if retreat:
            squad.posture = Posture.MOVING

    def _posture_speed(self, posture: Posture) -> float:
        """Множитель скорости по изготовке (нейтральные значения — 1.0)."""
        if posture is Posture.DEFENSIVE:
            return self.config.posture_speed_defensive
        if posture is Posture.PRONE:
            return self.config.posture_speed_prone
        return self.config.posture_speed_moving

    def _move_squads(self) -> set[str]:
        moving: set[str] = set()
        for squad in self.squads.values():
            if squad.state is SquadState.DESTROYED or squad.strength <= 0:
                continue
            if not squad.path:
                continue
            speed = self.config.squad_speed * (1.0 - 0.4 * min(1.0, squad.fatigue))
            terrain = self.map.properties_at(squad.position)
            if terrain.move_cost > 0:
                speed /= max(terrain.move_cost, 0.25)
            speed *= self._posture_speed(squad.posture)
            travelled = self._advance_along_path(squad, speed)
            if travelled > 0.0:
                moving.add(squad.id)
            # Усталость и удержание позиции при достижении конца маршрута.
            if not squad.path:
                if squad.posture is Posture.MOVING:
                    squad.posture = Posture.DEFENSIVE
        return moving

    def _advance_along_path(self, squad: Squad, budget: float) -> float:
        """Продвинуть отделение по маршруту на budget единиц длины."""
        remaining = budget
        travelled = 0.0
        guard = 0
        while squad.path and remaining > 1e-9 and guard < 200:
            guard += 1
            target = np.array(squad.path[0], dtype=float)
            delta = target - squad.position
            distance = float(math.hypot(delta[0], delta[1]))
            if distance <= 1e-9:
                squad.path.pop(0)
                continue
            if distance <= remaining:
                candidate = target
                remaining -= distance
                travelled += distance
            else:
                candidate = squad.position + delta * (remaining / distance)
                travelled += remaining
                remaining = 0.0
            if self._can_stand(candidate, squad):
                squad.position = candidate
            else:
                # Клетка непроходима — маршрут устарел, останавливаемся.
                squad.clear_path()
                break
            if float(math.hypot(*(candidate - target))) <= 1e-9:
                squad.path.pop(0)
        return travelled

    def _can_stand(self, position, squad: Squad) -> bool:
        if not self.map.in_bounds(position):
            return False
        cell = self.map.cell_of(position)
        if not self.map.is_passable(cell):
            return False
        # Не вставать вплотную к центру непроходимой клетки.
        for other in self.squads.values():
            if other.id == squad.id or other.state is SquadState.DESTROYED:
                continue
            if other.strength <= 0:
                continue
            if math.dist(
                (float(other.position[0]), float(other.position[1])),
                (float(position[0]), float(position[1])),
            ) < 0.9:
                return False
        return True

    def _collect_firing_pairs(self) -> list[tuple[Squad, Squad]]:
        """Пары «стрелок → цель» по явным действиям FIRE_AT."""
        pairs: list[tuple[Squad, Squad]] = []
        used_defenders: set[str] = set()
        for squad in sorted(self.squads.values(), key=lambda s: s.id):
            if squad.firing_target is None:
                continue
            if squad.state in (SquadState.DESTROYED, SquadState.ROUTED):
                continue
            if squad.ammo <= 0 or squad.strength <= 0:
                continue
            defender = self.squads.get(squad.firing_target)
            if defender is None:
                continue
            if defender.side is squad.side:
                continue
            if defender.state is SquadState.DESTROYED or defender.strength <= 0:
                continue
            # Стрелять можно только по известному контакту и в пределах дальности.
            contact = squad.contacts.get(defender.id)
            if contact is None or contact.is_stale:
                continue
            distance = math.dist(
                (float(squad.position[0]), float(squad.position[1])),
                (float(defender.position[0]), float(defender.position[1])),
            )
            if distance > self.config.engage_range:
                continue
            pairs.append((squad, defender))
            used_defenders.add(defender.id)
        return pairs

    def _force_rout_retreat(self) -> None:
        """Отступающее отделение само отходит к своей кромке."""
        for squad in self.squads.values():
            if squad.state is not SquadState.ROUTED or squad.strength <= 0:
                continue
            if squad.path:
                continue
            spawn = self.spawns[squad.id]
            path = find_path(self.map, squad.position, spawn)
            if path and len(path) > 1:
                squad.path = list(path[1:])
                squad.posture = Posture.MOVING

    def _update_hold_progress(self) -> None:
        """Прогресс удержания точки.

        Точку контролирует сторона с бо́льшим присутствием на ней (по числу
        бойцов в радиусе). Только её отделения накапливают прогресс; при
        равенстве присутствия не накапливает никто.

        Правило симметрично по сторонам: исход не может зависеть от порядка
        перебора отделений в словаре. Отступившие и уничтоженные отделения
        точку не занимают и в расчёте присутствия не участвуют.
        """
        if not self.objectives:
            return
        radius = self.victory.objective_radius

        on_point: dict[str, bool] = {}
        for squad in self.squads.values():
            if squad.state in (SquadState.DESTROYED, SquadState.ROUTED):
                on_point[squad.id] = False
                continue
            if squad.strength <= 0:
                on_point[squad.id] = False
                continue
            on_point[squad.id] = any(
                squad.distance_to(point) <= radius for point in self.objectives
            )

        presence: dict[Side, int] = {Side.FRIENDLY: 0, Side.ENEMY: 0}
        for squad in self.squads.values():
            if on_point[squad.id]:
                presence[squad.side] += squad.strength

        if presence[Side.FRIENDLY] > presence[Side.ENEMY]:
            controller: Side | None = Side.FRIENDLY
        elif presence[Side.ENEMY] > presence[Side.FRIENDLY]:
            controller = Side.ENEMY
        else:
            controller = None  # точка оспорена в равной степени

        for squad in self.squads.values():
            if on_point[squad.id] and controller is squad.side:
                self.hold_progress[squad.id] += 1
            else:
                self.hold_progress[squad.id] = 0

    def _check_outcome(self) -> None:
        """Определить исход боя.

        Победа — уничтожение противника ИЛИ полный отход всех его отделений
        (ТЗ §10). Отступившее отделение продолжает существовать физически,
        но бой за сторону больше не ведёт, поэтому сценарий не должен
        тянуться до лимита тиков.
        """
        friendly_alive = self.living_squads(Side.FRIENDLY)
        enemy_alive = self.living_squads(Side.ENEMY)
        friendly_fighting = self.fighting_squads(Side.FRIENDLY)
        enemy_fighting = self.fighting_squads(Side.ENEMY)

        if not friendly_alive and not enemy_alive:
            self.outcome = Outcome.DRAW
            return
        if not enemy_alive:
            self.outcome = Outcome.FRIENDLY_WIN
            return
        if not friendly_alive:
            self.outcome = Outcome.ENEMY_WIN
            return

        # Все отделения стороны вышли из боя отступлением.
        if not enemy_fighting and friendly_fighting:
            self.outcome = Outcome.FRIENDLY_WIN
            return
        if not friendly_fighting and enemy_fighting:
            self.outcome = Outcome.ENEMY_WIN
            return
        if not friendly_fighting and not enemy_fighting:
            self.outcome = Outcome.DRAW
            return

        if self.victory.mode == "objective" and self.objectives:
            friendly_hold = max(
                (self.hold_progress.get(squad.id, 0) for squad in friendly_fighting),
                default=0,
            )
            enemy_hold = max(
                (self.hold_progress.get(squad.id, 0) for squad in enemy_fighting),
                default=0,
            )
            if friendly_hold >= self.victory.hold_ticks:
                self.outcome = Outcome.FRIENDLY_WIN
                return
            if enemy_hold >= self.victory.hold_ticks:
                self.outcome = Outcome.ENEMY_WIN
                return

        if self.tick >= self.max_ticks:
            # Лимит тиков — не игровой исход, а обрыв эпизода по времени.
            # Победитель по остаткам сил всё равно определяется, но флаг
            # truncated сообщает среде, что это не естественное завершение.
            self.truncated = True
            self.outcome = self._compare_forces()

    def _compare_forces(self) -> Outcome:
        """Сравнение остатков сил при исчерпании лимита тиков."""
        friendly = sum(
            squad.effective_strength(self.config) for squad in self.living_squads(Side.FRIENDLY)
        )
        enemy = sum(
            squad.effective_strength(self.config) for squad in self.living_squads(Side.ENEMY)
        )
        if abs(friendly - enemy) < 0.5:
            return Outcome.DRAW
        return Outcome.FRIENDLY_WIN if friendly > enemy else Outcome.ENEMY_WIN
