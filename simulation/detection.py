"""Обнаружение: линия обзора, дистанция видимости, контакты.

Два уровня знания:
  * истинное положение всех отделений живёт в World;
  * каждое отделение хранит только собственные контакты (Squad.contacts).

Линия обзора считается суперпокрывающим обходом клеток (Amanatides–Woo),
поэтому корректно обрабатываются диагональные лучи и линии, проходящие
ровно через угол клетки: в этом случае учитываются обе соседние клетки.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from simulation.actions import Posture
from simulation.config import SimConfig
from simulation.map import GameMap
from simulation.terrain import properties

_EPS = 1e-12


@dataclass
class Contact:
    """Знание отделения о конкретном противнике."""

    squad_id: str
    position: np.ndarray
    last_seen_tick: int
    confidence: float = 1.0
    strength_estimate: float = 0.0
    is_stale: bool = False

    def copy(self) -> "Contact":
        return Contact(
            squad_id=self.squad_id,
            position=self.position.copy(),
            last_seen_tick=self.last_seen_tick,
            confidence=self.confidence,
            strength_estimate=self.strength_estimate,
            is_stale=self.is_stale,
        )


def supercover_cells(a, b) -> list[tuple[int, int]]:
    """Клетки, которые пересекает отрезок a→b (включая обе крайние).

    Клетка (x, y) занимает квадрат [x-0.5, x+0.5) × [y-0.5, y+0.5).
    При проходе ровно через угол добавляются обе смежные клетки.
    """
    x0, y0 = float(a[0]) + 0.5, float(a[1]) + 0.5
    x1, y1 = float(b[0]) + 0.5, float(b[1]) + 0.5
    cx, cy = int(math.floor(x0)), int(math.floor(y0))
    ex, ey = int(math.floor(x1)), int(math.floor(y1))
    cells: list[tuple[int, int]] = [(cx, cy)]
    if (cx, cy) == (ex, ey):
        return cells

    dx, dy = x1 - x0, y1 - y0
    step_x = 1 if dx > 0 else (-1 if dx < 0 else 0)
    step_y = 1 if dy > 0 else (-1 if dy < 0 else 0)
    inf = float("inf")

    if step_x != 0:
        boundary_x = cx + (1 if step_x > 0 else 0)
        t_max_x = (boundary_x - x0) / dx
        t_delta_x = 1.0 / abs(dx)
    else:
        t_max_x, t_delta_x = inf, inf

    if step_y != 0:
        boundary_y = cy + (1 if step_y > 0 else 0)
        t_max_y = (boundary_y - y0) / dy
        t_delta_y = 1.0 / abs(dy)
    else:
        t_max_y, t_delta_y = inf, inf

    guard = 0
    max_steps = abs(ex - cx) + abs(ey - cy) + 4
    while (cx, cy) != (ex, ey) and guard < max_steps:
        guard += 1
        if abs(t_max_x - t_max_y) <= _EPS:
            # Луч проходит ровно через угол: обе смежные клетки влияют на обзор.
            if step_x != 0 and step_y != 0:
                cells.append((cx + step_x, cy))
                cells.append((cx, cy + step_y))
            cx += step_x
            cy += step_y
            t_max_x += t_delta_x
            t_max_y += t_delta_y
        elif t_max_x < t_max_y:
            cx += step_x
            t_max_x += t_delta_x
        else:
            cy += step_y
            t_max_y += t_delta_y
        cells.append((cx, cy))
    return cells


def los_obstruction(game_map: GameMap, a, b) -> float:
    """Суммарное затемнение промежуточных клеток на линии a→b.

    Стартовая и конечная клетки не учитываются: отделение видит из своей
    клетки и видит цель в её клетке.
    """
    cells = supercover_cells(a, b)
    if len(cells) <= 2:
        return 0.0
    total = 0.0
    for x, y in cells[1:-1]:
        if not game_map.in_bounds_cell((x, y)):
            continue
        total += properties(game_map.grid[y, x]).vision_block
    return total


def has_line_of_sight(game_map: GameMap, a, b, config: SimConfig) -> bool:
    """Есть ли прямая видимость с учётом препятствий и местности."""
    return los_obstruction(game_map, a, b) < config.los_block_threshold


def _posture_concealment(posture: Posture | None, config: SimConfig) -> float:
    """Скрытность цели от её изготовки (None и MOVING — без бонуса)."""
    if posture is Posture.DEFENSIVE:
        return config.posture_concealment_defensive
    if posture is Posture.PRONE:
        return config.posture_concealment_prone
    return 0.0


def detection_range(
    game_map: GameMap,
    observer_pos,
    target_pos,
    config: SimConfig,
    *,
    target_posture: Posture | None = None,
) -> float:
    """Дистанция, на которой наблюдатель может заметить цель.

    Цель в лесу/здании видна только вблизи (concealment), наблюдатель в лесу
    или здании видит хуже (observer_penalty). Изготовка цели (target_posture)
    дополнительно снижает дальность: лежащий заметен хуже, чем идущий.
    Без параметра поведение прежнее.
    """
    target_props = game_map.properties_at(target_pos)
    observer_props = game_map.properties_at(observer_pos)
    posture_concealment = _posture_concealment(target_posture, config)
    return (
        config.vision_range
        * (1.0 - target_props.concealment)
        * (1.0 - observer_props.observer_penalty)
        * (1.0 - posture_concealment)
    )


def can_detect(
    game_map: GameMap,
    observer_pos,
    target_pos,
    config: SimConfig,
    *,
    target_posture: Posture | None = None,
) -> bool:
    """Может ли наблюдатель обнаружить цель в данной точке."""
    distance = math.dist(
        (float(observer_pos[0]), float(observer_pos[1])),
        (float(target_pos[0]), float(target_pos[1])),
    )
    if distance > detection_range(
        game_map, observer_pos, target_pos, config, target_posture=target_posture
    ):
        return False
    return has_line_of_sight(game_map, observer_pos, target_pos, config)


def update_contacts(
    observer,
    targets,
    game_map: GameMap,
    config: SimConfig,
    tick: int,
    rng: np.random.Generator,
) -> list[str]:
    """Обновить контакты наблюдателя. Возвращает id впервые замеченных.

    observer и targets — объекты с полями id/side/position/state
    (и необязательным posture — изготовка цели).
    Функция не знает о классах отделений, чтобы не создавать цикл импортов.
    """
    seen_now: set[str] = set()
    first_seen: list[str] = []
    for target in targets:
        if target.id == observer.id:
            continue
        if target.side == observer.side:
            continue
        if getattr(target, "is_destroyed", False):
            continue
        if not can_detect(
            game_map,
            observer.position,
            target.position,
            config,
            target_posture=getattr(target, "posture", None),
        ):
            continue
        seen_now.add(target.id)
        noisy_strength = float(target.combat_power) * float(rng.normal(1.0, 0.12))
        noisy_strength = max(0.0, noisy_strength)
        existing = observer.contacts.get(target.id)
        if existing is None:
            observer.contacts[target.id] = Contact(
                squad_id=target.id,
                position=np.array(target.position, dtype=float),
                last_seen_tick=tick,
                confidence=1.0,
                strength_estimate=noisy_strength,
                is_stale=False,
            )
            first_seen.append(target.id)
        else:
            existing.position = np.array(target.position, dtype=float)
            existing.last_seen_tick = tick
            existing.confidence = 1.0
            existing.strength_estimate = noisy_strength
            existing.is_stale = False
    return first_seen


def age_contacts(observer, tick: int, config: SimConfig) -> None:
    """Устаревание контактов, которые не обновлялись в этом тике."""
    for contact in observer.contacts.values():
        age = tick - contact.last_seen_tick
        if age <= 0:
            contact.confidence = 1.0
            contact.is_stale = False
            continue
        contact.confidence = max(0.0, 1.0 - age / float(config.contact_memory))
        contact.is_stale = age > config.contact_memory


def active_contacts(squad) -> list[Contact]:
    """Неустаревшие контакты отделения, отсортированные по дистанции."""
    result = [
        contact
        for contact in squad.contacts.values()
        if not contact.is_stale
    ]
    result.sort(
        key=lambda c: (
            math.dist(
                (float(squad.position[0]), float(squad.position[1])),
                (float(c.position[0]), float(c.position[1])),
            ),
            c.squad_id,
        )
    )
    return result
