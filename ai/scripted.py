"""Алгоритмический командир без нейросетей.

Работает только по SquadView и приказу: никаких импортов сценариев,
никаких координат конкретных карт, никакого знания о типе местности сценария.
Поэтому он корректен при любом seed, любой карте и любых начальных условиях.
"""

from __future__ import annotations

import math

from ai.base import CommanderPolicy, Decision, DecisionKind
from simulation.orders import Order, OrderKind
from simulation.units import SquadState
from simulation.view import ContactView, SquadView

# Пороги принятия решений. Это тактические предпочтения, а не баланс боя.
MORALE_WITHDRAW = 0.30
MORALE_CAUTIOUS = 0.55
AMMO_WITHDRAW_RATIO = 0.12
AMMO_CAUTIOUS_RATIO = 0.35
STRENGTH_ADVANTAGE = 1.25
STRENGTH_DISADVANTAGE = 0.80
COVER_SEARCH_RADIUS = 5
COVER_SUFFICIENT = 0.25
HYSTERESIS_INTERVALS = 2


class ScriptedCommander(CommanderPolicy):
    """Конечный автомат с гистерезисом, без обучения."""

    def __init__(self) -> None:
        self._last_kind: DecisionKind | None = None
        self._pending_kind: DecisionKind | None = None
        self._pending_count = 0
        self._intervals = 0

    def reset(self, seed: int | None = None) -> None:
        self._last_kind = None
        self._pending_kind = None
        self._pending_count = 0
        self._intervals = 0

    # --- вспомогательные оценки -------------------------------------------

    def _best_cover_near(self, view: SquadView, anchor) -> tuple[float, float] | None:
        """Лучшая по защите проходимая клетка рядом с anchor.

        Если отделение уже в укрытии, новая не ищется: иначе оно бесконечно
        перебегает между почти одинаковыми клетками вместо выполнения задачи.
        """
        if anchor is None:
            return None
        current_cover = view.properties_at(view.position).cover
        if current_cover >= COVER_SUFFICIENT:
            return None
        ax, ay = int(round(anchor[0])), int(round(anchor[1]))
        best: tuple[float, float] | None = None
        best_score = current_cover + 0.05  # искать только заметно лучше текущего
        for dy in range(-COVER_SEARCH_RADIUS, COVER_SEARCH_RADIUS + 1):
            for dx in range(-COVER_SEARCH_RADIUS, COVER_SEARCH_RADIUS + 1):
                if dx * dx + dy * dy > COVER_SEARCH_RADIUS * COVER_SEARCH_RADIUS:
                    continue
                cell = (ax + dx, ay + dy)
                if not view.is_passable(cell):
                    continue
                props = view.properties_at(cell)
                if props.cover <= 0.0:
                    continue
                distance = math.hypot(dx, dy)
                score = props.cover - 0.04 * distance
                if score > best_score:
                    best_score = score
                    best = (float(cell[0]), float(cell[1]))
        return best

    def _threat_ratio(self, view: SquadView, contact: ContactView) -> float:
        """Отношение своей силы к оценке силы противника (>1 — преимущество)."""
        own = max(float(view.strength), 0.5)
        enemy = max(float(contact.strength_estimate), 0.5)
        return own / enemy

    def _should_advance(self, view: SquadView) -> bool:
        return view.state in (SquadState.ACTIVE, SquadState.SUPPRESSED)

    # --- основное решение -------------------------------------------------

    def decide(self, view: SquadView, order: Order | None) -> Decision:
        self._intervals += 1
        decision = self._raw_decision(view, order)
        return self._apply_hysteresis(decision, view)

    def _raw_decision(self, view: SquadView, order: Order | None) -> Decision:
        config = view.config
        contact = view.nearest_contact()
        spawn = view.spawn

        # 1. Критическое состояние: отход независимо от приказа.
        if view.state is SquadState.ROUTED:
            return Decision(DecisionKind.WITHDRAW, "отделение отступает", anchor=spawn)
        if view.morale <= MORALE_WITHDRAW:
            return Decision(DecisionKind.WITHDRAW, "низкая мораль", anchor=spawn)
        if view.ammo_ratio <= AMMO_WITHDRAW_RATIO:
            return Decision(DecisionKind.REGROUP, "кончились боеприпасы", anchor=spawn)

        # 2. Есть контакт: бой, укрытие или сближение.
        if contact is not None:
            ratio = self._threat_ratio(view, contact)
            distance = contact.distance_to(view.position)
            # Стрелять можно только в пределах дальности огня. Вне её любое
            # «оборонительное» решение превратилось бы в вечное стояние,
            # поэтому далеко находящийся контакт означает сближение.
            in_range = distance <= config.engage_range

            # Осторожность включается при слабости ИЛИ низкой морали, но
            # явное превосходство в силах важнее просевшей морали: иначе
            # отделение бесконечно ищет укрытие вместо выполнения задачи.
            outmatched = ratio < STRENGTH_DISADVANTAGE
            cautious = outmatched or (
                view.morale < MORALE_CAUTIOUS and ratio < STRENGTH_ADVANTAGE
            )

            if cautious:
                if in_range:
                    cover = self._best_cover_near(view, view.position)
                    if cover is not None and view.distance_to(cover) > 0.8:
                        return Decision(
                            DecisionKind.TAKE_COVER,
                            f"слабее противника ({ratio:.2f})",
                            anchor=cover,
                        )
                    if outmatched and ratio < STRENGTH_DISADVANTAGE * 0.85:
                        return Decision(
                            DecisionKind.WITHDRAW,
                            "значительное превосходство противника",
                            anchor=spawn,
                        )
                    return Decision(DecisionKind.SUPPRESS, "подавление из укрытия")
                if outmatched and ratio < STRENGTH_DISADVANTAGE * 0.85:
                    return Decision(
                        DecisionKind.WITHDRAW,
                        "слабее и контакт вне дальности",
                        anchor=spawn,
                    )
                return Decision(
                    DecisionKind.ADVANCE,
                    f"сближение с контактом на {distance:.1f}",
                    anchor=contact.position,
                )

            if view.ammo_ratio <= AMMO_CAUTIOUS_RATIO and in_range:
                return Decision(DecisionKind.SUPPRESS, "экономный огонь")

            if in_range:
                return Decision(
                    DecisionKind.ENGAGE,
                    f"контакт на {distance:.1f}, соотношение {ratio:.2f}",
                )
            return Decision(
                DecisionKind.ADVANCE,
                f"сближение с контактом на {distance:.1f}",
                anchor=contact.position,
            )

        # 3. Контакта нет: выполняем приказ.
        if order is None:
            anchor = view.objective()
            if anchor is None:
                return Decision(DecisionKind.OBSERVE, "нет приказа и цели")
            return Decision(DecisionKind.ADVANCE, "нет приказа, движение к цели", anchor=anchor)

        if order.kind is OrderKind.HOLD:
            anchor = order.objective if order.objective is not None else view.position
            if view.distance_to(anchor) > config.hold_radius:
                return Decision(DecisionKind.ADVANCE, "выход на рубеж удержания", anchor=anchor)
            cover = self._best_cover_near(view, view.position)
            if cover is not None and view.distance_to(cover) > 0.8:
                return Decision(DecisionKind.TAKE_COVER, "занять укрытие на рубеже", anchor=cover)
            return Decision(DecisionKind.HOLD_POSITION, "удержание рубежа")

        if order.kind is OrderKind.WITHDRAW:
            anchor = order.objective if order.objective is not None else spawn
            return Decision(DecisionKind.WITHDRAW, "приказ на отход", anchor=anchor)

        if order.kind in (OrderKind.SEIZE, OrderKind.SCREEN, OrderKind.SUPPORT):
            anchor = order.objective if order.objective is not None else view.objective()
            if anchor is None:
                return Decision(DecisionKind.OBSERVE, "цель приказа не задана")
            if view.distance_to(anchor) <= config.hold_radius:
                cover = self._best_cover_near(view, view.position)
                if cover is not None and view.distance_to(cover) > 0.8:
                    return Decision(DecisionKind.TAKE_COVER, "закрепление на точке", anchor=cover)
                if order.kind is OrderKind.SCREEN:
                    return Decision(DecisionKind.OBSERVE, "наблюдение за районом")
                return Decision(DecisionKind.HOLD_POSITION, "точка достигнута")
            return Decision(DecisionKind.ADVANCE, "выдвижение к точке приказа", anchor=anchor)

        return Decision(DecisionKind.HOLD_POSITION, "неизвестный приказ")

    def _apply_hysteresis(self, decision: Decision, view: SquadView) -> Decision:
        """Смена решения — только если новое устойчиво несколько интервалов."""
        if self._last_kind is None:
            self._last_kind = decision.kind
            return decision
        if decision.kind is self._last_kind:
            self._pending_kind = None
            self._pending_count = 0
            return decision

        # Экстренные решения не ждут гистерезиса.
        urgent = {
            DecisionKind.WITHDRAW,
            DecisionKind.ENGAGE,
            DecisionKind.REGROUP,
        }
        if decision.kind in urgent:
            self._last_kind = decision.kind
            self._pending_kind = None
            self._pending_count = 0
            return decision

        if decision.kind is self._pending_kind:
            self._pending_count += 1
        else:
            self._pending_kind = decision.kind
            self._pending_count = 1

        if self._pending_count >= HYSTERESIS_INTERVALS:
            self._last_kind = decision.kind
            self._pending_kind = None
            self._pending_count = 0
            return decision

        # Пока новое решение не подтверждено, продолжаем прошлое поведение.
        return Decision(
            self._last_kind,
            f"гистерезис: {decision.reason}",
            anchor=decision.anchor,
        )

    @property
    def current_decision(self) -> DecisionKind | None:
        return self._last_kind
