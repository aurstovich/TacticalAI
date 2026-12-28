"""Поиск пути A* по сетке. Модуль не знает о тактике, приказах и противнике.

Эвристика масштабируется минимальной стоимостью проходимой клетки, иначе
дорога (move_cost 0.6) делала бы обычную октальную оценку недопустимой.
"""

from __future__ import annotations

import heapq
import math

from simulation.map import GameMap
from simulation.terrain import min_passable_move_cost, properties

SQRT2 = math.sqrt(2.0)

# 8 направлений: 4 ортогональных и 4 диагональных.
NEIGHBOURS = (
    (1, 0, 1.0),
    (-1, 0, 1.0),
    (0, 1, 1.0),
    (0, -1, 1.0),
    (1, 1, SQRT2),
    (1, -1, SQRT2),
    (-1, 1, SQRT2),
    (-1, -1, SQRT2),
)


def octile(dx: float, dy: float) -> float:
    """Октальная дистанция на сетке с единичной стоимостью шага."""
    dx, dy = abs(dx), abs(dy)
    return max(dx, dy) + (SQRT2 - 1.0) * min(dx, dy)


def heuristic(a: tuple[int, int], b: tuple[int, int], scale: float | None = None) -> float:
    """Допустимая эвристика: минимальная стоимость шага × октальная дистанция.

    Любой реальный шаг стоит не меньше scale × его октальной длины, поэтому
    оценка никогда не завышает истинную стоимость (admissible) и согласована
    (consistent), то есть A* возвращает оптимальный маршрут.
    """
    if scale is None:
        scale = min_passable_move_cost()
    return scale * octile(b[0] - a[0], b[1] - a[1])


def nearest_passable(game_map: GameMap, pos, max_radius: int | None = None) -> tuple[int, int] | None:
    """Ближайшая проходимая клетка к pos (поиск по расширяющемуся кольцу)."""
    start = game_map.cell_of(pos)
    if game_map.is_passable(start):
        return start
    limit = max_radius if max_radius is not None else game_map.size
    for radius in range(1, limit + 1):
        best: tuple[int, int] | None = None
        best_distance = None
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if max(abs(dx), abs(dy)) != radius:
                    continue
                cell = (start[0] + dx, start[1] + dy)
                if not game_map.in_bounds_cell(cell):
                    continue
                if not game_map.is_passable(cell):
                    continue
                distance = dx * dx + dy * dy
                if best_distance is None or distance < best_distance:
                    best_distance = distance
                    best = cell
        if best is not None:
            return best
    return None


def find_path(
    game_map: GameMap,
    start,
    goal,
    allow_nearest: bool = True,
) -> list[tuple[int, int]] | None:
    """Маршрут из start в goal как список клеток (включая обе), либо None.

    None означает, что пути нет. Вызывающий код обязан это обработать.
    """
    start_cell = game_map.cell_of(start)
    goal_cell = game_map.cell_of(goal)

    if not game_map.is_passable(start_cell):
        fallback = nearest_passable(game_map, start_cell)
        if fallback is None:
            return None
        start_cell = fallback
    if not game_map.is_passable(goal_cell):
        if not allow_nearest:
            return None
        fallback = nearest_passable(game_map, goal_cell)
        if fallback is None:
            return None
        goal_cell = fallback

    if start_cell == goal_cell:
        return [start_cell]

    scale = min_passable_move_cost()
    # Очередь: (f, h, x, y) — детерминированный порядок при равных f.
    open_heap: list[tuple[float, float, int, int]] = [
        (heuristic(start_cell, goal_cell, scale), 0.0, start_cell[0], start_cell[1])
    ]
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    cost_so_far: dict[tuple[int, int], float] = {start_cell: 0.0}
    closed: set[tuple[int, int]] = set()

    while open_heap:
        _, _, cx, cy = heapq.heappop(open_heap)
        current = (cx, cy)
        if current in closed:
            continue
        closed.add(current)
        if current == goal_cell:
            break
        current_cost = cost_so_far[current]

        for dx, dy, length in NEIGHBOURS:
            nx, ny = cx + dx, cy + dy
            neighbour = (nx, ny)
            if not game_map.in_bounds_cell(neighbour):
                continue
            if neighbour in closed:
                continue
            props = properties(game_map.grid[ny, nx])
            if not props.passable:
                continue
            # Диагональ нельзя проводить «сквозь» угол непроходимой клетки.
            if dx != 0 and dy != 0:
                if not game_map.is_passable((cx + dx, cy)) or not game_map.is_passable((cx, cy + dy)):
                    continue
            step_cost = props.move_cost * length
            new_cost = current_cost + step_cost
            if neighbour in cost_so_far and new_cost >= cost_so_far[neighbour] - 1e-12:
                continue
            cost_so_far[neighbour] = new_cost
            came_from[neighbour] = current
            estimate = heuristic(neighbour, goal_cell, scale)
            heapq.heappush(
                open_heap,
                (new_cost + estimate, estimate, neighbour[0], neighbour[1]),
            )

    if goal_cell not in cost_so_far:
        return None

    path: list[tuple[int, int]] = [goal_cell]
    while path[-1] != start_cell:
        path.append(came_from[path[-1]])
    path.reverse()
    return path


def path_cost(game_map: GameMap, path: list[tuple[int, int]]) -> float:
    """Стоимость маршрута с учётом местности (для тестов и отчётов)."""
    total = 0.0
    for index in range(1, len(path)):
        x0, y0 = path[index - 1]
        x1, y1 = path[index]
        dx, dy = x1 - x0, y1 - y0
        length = SQRT2 if dx != 0 and dy != 0 else 1.0
        total += properties(game_map.grid[y1, x1]).move_cost * length
    return total
