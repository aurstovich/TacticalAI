"""Отделения и бойцы.

Управление — отделением как единым подразделением, но у каждого бойца есть
собственное состояние (ACTIVE / WOUNDED / KILLED) и своё место в строю.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

from simulation.actions import Posture
from simulation.config import SimConfig
from simulation.detection import Contact
from simulation.orders import Order


class Side(IntEnum):
    """Сторона конфликта."""

    FRIENDLY = 0
    ENEMY = 1

    @property
    def label(self) -> str:
        return "синие" if self is Side.FRIENDLY else "красные"


class SquadState(IntEnum):
    """Состояние отделения."""

    ACTIVE = 0
    SUPPRESSED = 1
    ROUTED = 2
    DESTROYED = 3


class SoldierStatus(IntEnum):
    """Состояние отдельного бойца."""

    ACTIVE = 0
    WOUNDED = 1
    KILLED = 2


def formation_offsets(count: int, spacing: float) -> list[np.ndarray]:
    """Смещения слотов строя вокруг центра отделения.

    Кольца квадратной сетки, отсортированные по углу — стабильный и
    предсказуемый порядок, не зависящий от числа бойцов.
    """
    offsets: list[np.ndarray] = []
    radius = 0
    while len(offsets) < count:
        ring: list[tuple[int, int]] = []
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if max(abs(dx), abs(dy)) != radius:
                    continue
                ring.append((dx, dy))
        ring.sort(key=lambda cell: (math.atan2(cell[1], cell[0]), cell[0], cell[1]))
        offsets.extend(
            np.array([dx * spacing, dy * spacing], dtype=float) for dx, dy in ring
        )
        radius += 1
        if radius > 12:  # защита от бесконечного цикла при огромных отделениях
            break
    return offsets[:count]


@dataclass
class Soldier:
    """Боец отделения."""

    id: int
    squad_id: str
    status: SoldierStatus = SoldierStatus.ACTIVE
    slot: int = 0
    offset: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=float))

    @property
    def is_active(self) -> bool:
        return self.status is SoldierStatus.ACTIVE

    def position(self, squad_position) -> np.ndarray:
        """Положение бойца на карте: центр отделения плюс слот строя."""
        return np.array(squad_position, dtype=float) + self.offset

    def copy(self) -> "Soldier":
        return Soldier(
            id=self.id,
            squad_id=self.squad_id,
            status=self.status,
            slot=self.slot,
            offset=self.offset.copy(),
        )


@dataclass
class Squad:
    """Отделение как единое подразделение с индивидуальными бойцами."""

    id: str
    side: Side
    name: str
    soldiers: list[Soldier] = field(default_factory=list)
    position: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=float))
    current_order: Order | None = None
    order_history: list[Order] = field(default_factory=list)
    state: SquadState = SquadState.ACTIVE
    posture: Posture = Posture.MOVING
    morale: float = 1.0
    fatigue: float = 0.0
    ammo: float = 0.0
    path: list[tuple[int, int]] = field(default_factory=list)
    contacts: dict[str, Contact] = field(default_factory=dict)
    firing_target: str | None = None
    last_losses: int = 0
    _next_soldier_id: int = 1

    # --- создание ----------------------------------------------------------

    @classmethod
    def create(
        cls,
        squad_id: str,
        side: Side,
        name: str,
        position,
        size: int,
        config: SimConfig,
        ammo: float | None = None,
    ) -> "Squad":
        squad = cls(
            id=squad_id,
            side=side,
            name=name,
            position=np.array(position, dtype=float),
            ammo=float(config.ammo_start if ammo is None else ammo),
        )
        squad.add_soldiers(size, config)
        return squad

    # --- численность -------------------------------------------------------

    @property
    def max_size(self) -> int:
        return len(self.soldiers)

    @property
    def strength(self) -> int:
        """Число боеспособных бойцов."""
        return sum(1 for soldier in self.soldiers if soldier.status is SoldierStatus.ACTIVE)

    @property
    def wounded_count(self) -> int:
        return sum(1 for soldier in self.soldiers if soldier.status is SoldierStatus.WOUNDED)

    @property
    def killed_count(self) -> int:
        return sum(1 for soldier in self.soldiers if soldier.status is SoldierStatus.KILLED)

    @property
    def casualty_count(self) -> int:
        """Все выведенные из строя: раненые и убитые."""
        return self.wounded_count + self.killed_count

    @property
    def combat_power(self) -> float:
        """Боевая сила в «эквивалентах бойцов»: раненый даёт четверть."""
        return float(self.strength) + 0.25 * float(self.wounded_count)

    @property
    def is_destroyed(self) -> bool:
        return self.strength == 0

    @property
    def is_combat_effective(self) -> bool:
        return (
            self.state is not SquadState.DESTROYED
            and self.strength > 0
            and self.morale > 0.0
        )

    def ammo_ratio(self, config: SimConfig) -> float:
        if config.ammo_start <= 0:
            return 0.0
        return max(0.0, min(1.0, self.ammo / config.ammo_start))

    def effective_strength(self, config: SimConfig) -> float:
        """Остаток боевой силы: люди с поправкой на мораль и усталость.

        Боеприпасы сюда намеренно не входят. Отделение без патронов всё ещё
        существует и сохраняет численность, но не может вести огонь — это
        учитывает firepower(). Если смешать оба фактора, победившее, но
        расстрелявшее БК отделение выглядело бы слабее разбитого противника,
        и исход сценария определялся бы неверно.
        """
        morale_factor = max(0.0, min(1.0, self.morale))
        fatigue_factor = 1.0 - 0.4 * max(0.0, min(1.0, self.fatigue))
        return self.combat_power * morale_factor * fatigue_factor

    def firepower(self, config: SimConfig) -> float:
        """Огневая мощь: остаток силы, умноженный на обеспеченность БК."""
        ammo_factor = min(1.0, self.ammo / max(config.ammo_per_burst * 4.0, 1.0))
        return self.effective_strength(config) * ammo_factor

    def add_soldiers(self, count: int, config: SimConfig) -> list[Soldier]:
        """Пополнить отделение. Численность может меняться в ходе симуляции."""
        if count <= 0:
            return []
        added: list[Soldier] = []
        for _ in range(int(count)):
            soldier = Soldier(
                id=self._next_soldier_id,
                squad_id=self.id,
                status=SoldierStatus.ACTIVE,
                slot=len(self.soldiers),
            )
            self._next_soldier_id += 1
            self.soldiers.append(soldier)
            added.append(soldier)
        self.rebuild_formation(config)
        return added

    def apply_casualties(self, count: int, config: SimConfig, rng: np.random.Generator) -> list[Soldier]:
        """Вывести из строя конкретных бойцов.

        Выбор адресный и детерминированный при заданном rng: сначала
        выбираются индексы бойцов, затем для каждого решается ранение/гибель.
        """
        active = [soldier for soldier in self.soldiers if soldier.status is SoldierStatus.ACTIVE]
        count = min(int(count), len(active))
        if count <= 0:
            self.last_losses = 0
            return []
        indices = rng.choice(len(active), size=count, replace=False)
        chosen = [active[int(index)] for index in sorted(int(i) for i in indices)]
        for soldier in chosen:
            if rng.random() < config.wounded_ratio:
                soldier.status = SoldierStatus.WOUNDED
            else:
                soldier.status = SoldierStatus.KILLED
        self.last_losses = count
        self.rebuild_formation(config)
        return chosen

    def rebuild_formation(self, config: SimConfig) -> None:
        """Пересчитать слоты строя после потерь или пополнения."""
        offsets = formation_offsets(len(self.soldiers), config.formation_spacing)
        for index, soldier in enumerate(self.soldiers):
            soldier.slot = index
            soldier.offset = offsets[index].copy()

    # --- приказы и путь ----------------------------------------------------

    def set_order(self, order: Order | None, tick: int = 0) -> None:
        self.current_order = order
        if order is not None:
            self.order_history.append(order)
        self.clear_path()

    def clear_path(self) -> None:
        self.path = []

    def distance_to(self, point) -> float:
        return math.dist(
            (float(self.position[0]), float(self.position[1])),
            (float(point[0]), float(point[1])),
        )

    def terrain_cover(self, game_map) -> float:
        return game_map.properties_at(self.position).cover

    def copy(self) -> "Squad":
        """Глубокая копия отделения (для reset и снимков)."""
        clone = Squad(
            id=self.id,
            side=self.side,
            name=self.name,
            soldiers=[soldier.copy() for soldier in self.soldiers],
            position=self.position.copy(),
            current_order=self.current_order,
            order_history=list(self.order_history),
            state=self.state,
            posture=self.posture,
            morale=self.morale,
            fatigue=self.fatigue,
            ammo=self.ammo,
            path=list(self.path),
            contacts={key: contact.copy() for key, contact in self.contacts.items()},
            firing_target=self.firing_target,
            last_losses=self.last_losses,
            _next_soldier_id=self._next_soldier_id,
        )
        return clone
