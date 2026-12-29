"""Неизменяемый снимок состояния для внешних потребителей (политика, наблюдения).

SquadView — единственный канал, через который внешний код узнаёт о мире.
Он не содержит ссылок на World, на чужие отделения и на изменяемые массивы:
все поля — примитивы, кортежи или замороженные копии. Благодаря этому
утечка скрытой информации о противнике физически невозможна.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from simulation.actions import Posture
from simulation.config import SimConfig
from simulation.orders import Order, OrderKind
from simulation.terrain import TerrainProperties, TerrainType
from simulation.units import Side, SquadState


@dataclass(frozen=True)
class ContactView:
    """Контакт глазами отделения: только то, что оно действительно знает."""

    squad_id: str
    position: tuple[float, float]
    last_seen_tick: int
    confidence: float
    strength_estimate: float
    age: int

    @property
    def is_fresh(self) -> bool:
        return self.age == 0

    def distance_to(self, point) -> float:
        return math.dist(self.position, (float(point[0]), float(point[1])))


@dataclass(frozen=True)
class OrderView:
    """Приказ в неизменяемом виде."""

    kind: OrderKind
    objective: tuple[float, float] | None
    hold_ticks: int
    issued_tick: int

    @classmethod
    def from_order(cls, order: Order | None) -> "OrderView | None":
        if order is None:
            return None
        return cls(
            kind=order.kind,
            objective=order.objective,
            hold_ticks=order.hold_ticks,
            issued_tick=order.issued_tick,
        )


@dataclass(frozen=True)
class SquadView:
    """Полный, но неизменяемый снимок своего отделения и его знаний."""

    tick: int
    squad_id: str
    side: Side
    name: str
    position: tuple[float, float]
    strength: int
    max_size: int
    wounded: int
    killed: int
    morale: float
    fatigue: float
    ammo: float
    ammo_ratio: float
    state: SquadState
    posture: Posture
    order: OrderView | None
    path: tuple[tuple[int, int], ...]
    contacts: tuple[ContactView, ...]
    objectives: tuple[tuple[float, float], ...]
    hold_progress: int
    hold_target: int
    map_size: int
    config: SimConfig
    grid: np.ndarray = field(repr=False, compare=False)
    spawn: tuple[float, float] = (0.0, 0.0)
    max_ticks: int = 300

    # --- местность ---------------------------------------------------------

    def terrain_at(self, pos) -> TerrainType:
        x = min(max(int(round(float(pos[0]))), 0), self.map_size - 1)
        y = min(max(int(round(float(pos[1]))), 0), self.map_size - 1)
        return TerrainType(int(self.grid[y, x]))

    def properties_at(self, pos) -> TerrainProperties:
        from simulation.terrain import properties

        return properties(self.terrain_at(pos))

    def is_passable(self, pos) -> bool:
        x, y = float(pos[0]), float(pos[1])
        if not (0.0 <= x < self.map_size and 0.0 <= y < self.map_size):
            return False
        return self.properties_at(pos).passable

    # --- знание о противнике ----------------------------------------------

    def visible_contacts(self) -> tuple[ContactView, ...]:
        """Неустаревшие контакты, ближайшие первыми."""
        fresh = [contact for contact in self.contacts if contact.age <= self.config.contact_memory]
        fresh.sort(key=lambda c: (c.distance_to(self.position), c.squad_id))
        return tuple(fresh)

    def nearest_contact(self) -> ContactView | None:
        visible = self.visible_contacts()
        return visible[0] if visible else None

    def contact_for(self, squad_id: str) -> ContactView | None:
        """Контакт по идентификатору — единственный законный способ целиться."""
        for contact in self.contacts:
            if contact.squad_id == squad_id and contact.age <= self.config.contact_memory:
                return contact
        return None

    def knows(self, squad_id: str) -> bool:
        return self.contact_for(squad_id) is not None

    # --- геометрия ---------------------------------------------------------

    def distance_to(self, point) -> float:
        return math.dist(self.position, (float(point[0]), float(point[1])))

    def objective(self) -> tuple[float, float] | None:
        if self.order is not None and self.order.objective is not None:
            return self.order.objective
        if self.objectives:
            return min(self.objectives, key=self.distance_to)
        return None

    def direction_to(self, point) -> tuple[float, float]:
        dx = float(point[0]) - self.position[0]
        dy = float(point[1]) - self.position[1]
        length = math.hypot(dx, dy)
        if length < 1e-9:
            return (0.0, 0.0)
        return (dx / length, dy / length)


def make_squad_view(
    *,
    tick: int,
    squad,
    config: SimConfig,
    grid: np.ndarray,
    objectives,
    hold_progress: int,
    spawn,
    max_ticks: int = 300,
) -> SquadView:
    """Собрать снимок. Все изменяемые структуры копируются в неизменяемые."""
    frozen_grid = np.array(grid, dtype=np.int8, copy=True)
    frozen_grid.flags.writeable = False

    contacts = tuple(
        ContactView(
            squad_id=contact.squad_id,
            position=(float(contact.position[0]), float(contact.position[1])),
            last_seen_tick=int(contact.last_seen_tick),
            confidence=float(contact.confidence),
            strength_estimate=float(contact.strength_estimate),
            age=int(tick - contact.last_seen_tick),
        )
        for contact in squad.contacts.values()
    )

    return SquadView(
        tick=int(tick),
        squad_id=squad.id,
        side=squad.side,
        name=squad.name,
        position=(float(squad.position[0]), float(squad.position[1])),
        strength=squad.strength,
        max_size=squad.max_size,
        wounded=squad.wounded_count,
        killed=squad.killed_count,
        morale=float(squad.morale),
        fatigue=float(squad.fatigue),
        ammo=float(squad.ammo),
        ammo_ratio=float(squad.ammo_ratio(config)),
        state=squad.state,
        posture=squad.posture,
        order=OrderView.from_order(squad.current_order),
        path=tuple((int(x), int(y)) for x, y in squad.path),
        contacts=contacts,
        objectives=tuple((float(x), float(y)) for x, y in objectives),
        hold_progress=int(hold_progress),
        hold_target=int(config.hold_ticks),
        map_size=int(config.map_size),
        config=config,
        grid=frozen_grid,
        spawn=(float(spawn[0]), float(spawn[1])),
        max_ticks=int(max_ticks),
    )
