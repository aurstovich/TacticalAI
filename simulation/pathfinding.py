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
    mask = game_map.passable_mask()
    size = game_map.size
    sx, sy = start
    if bool(mask[sy, sx]):
        return start
    limit = max_radius if max_radius is not None else size
    for radius in range(1, limit + 1):
        best: tuple[int, int] | None = None
        best_distance = None
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if max(abs(dx), abs(dy)) != radius:
                    continue
                nx, ny = sx + dx, sy + dy
                if not (0 <= nx < size and 0 <= ny < size):
                    continue
                if not bool(mask[ny, nx]):
                    continue
                distance = dx * dx + dy * dy
                if best_distance is None or distance < best_distance:
                    best_distance = distance
                    best = (nx, ny)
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

    CP7: горячий путь оптимизирован без изменения результата — проходимость и
    стоимость шага читаются из кэшей карты (`passable_mask`, `move_cost_mask`),
    узлы хранятся целочисленными id, эвристика вычисляется на месте.
    Очередь `(f, h, x, y)` и порядок соседей сохранены, поэтому маршрут
    побитово совпадает с прежней реализацией.
    """
    start_cell = game_map.cell_of(start)
    goal_cell = game_map.cell_of(goal)
    size = game_map.size
    passable = game_map.passable_mask()

    if not bool(passable[start_cell[1], start_cell[0]]):
        fallback = nearest_passable(game_map, start_cell)
        if fallback is None:
            return None
        start_cell = fallback
    if not bool(passable[goal_cell[1], goal_cell[0]]):
        if not allow_nearest:
            return None
        fallback = nearest_passable(game_map, goal_cell)
        if fallback is None:
            return None
        goal_cell = fallback

    if start_cell == goal_cell:
        return [start_cell]

    move_cost = game_map.move_cost_mask()
    scale = min_passable_move_cost()
    sqrt2_minus_1 = SQRT2 - 1.0
    gx, gy = goal_cell
    sx, sy = start_cell
    start_id = sy * size + sx
    goal_id = gy * size + gx

    adx = sx - gx
    if adx < 0:
        adx = -adx
    ady = sy - gy
    if ady < 0:
        ady = -ady
    if adx >= ady:
        start_h = scale * (adx + sqrt2_minus_1 * ady)
    else:
        start_h = scale * (ady + sqrt2_minus_1 * adx)
    # Очередь: (f, h, x, y) — детерминированный порядок при равных f.
    open_heap: list[tuple[float, float, int, int]] = [
        (start_h, start_h, sx, sy)
    ]
    total = size * size
    infinity = float("inf")
    cost_so_far: list[float] = [infinity] * total
    came_from: list[int] = [-1] * total
    closed = bytearray(total)
    cost_so_far[start_id] = 0.0

    while open_heap:
        _, _, cx, cy = heapq.heappop(open_heap)
        current_id = cy * size + cx
        if closed[current_id]:
            continue
        closed[current_id] = 1
        if current_id == goal_id:
            break
        current_cost = cost_so_far[current_id]

        for dx, dy, length in NEIGHBOURS:
            nx = cx + dx
            ny = cy + dy
            if not (0 <= nx < size and 0 <= ny < size):
                continue
            neighbour_id = ny * size + nx
            if closed[neighbour_id]:
                continue
            if not passable[ny, nx]:
                continue
            # Диагональ нельзя проводить «сквозь» угол непроходимой клетки.
            if dx != 0 and dy != 0:
                if not passable[cy, nx] or not passable[ny, cx]:
                    continue
            new_cost = current_cost + move_cost[ny, nx] * length
            if new_cost >= cost_so_far[neighbour_id] - 1e-12:
                continue
            cost_so_far[neighbour_id] = new_cost
            came_from[neighbour_id] = current_id
            hadx = nx - gx
            if hadx < 0:
                hadx = -hadx
            hady = ny - gy
            if hady < 0:
                hady = -hady
            if hadx >= hady:
                h = scale * (hadx + sqrt2_minus_1 * hady)
            else:
                h = scale * (hady + sqrt2_minus_1 * hadx)
            heapq.heappush(open_heap, (new_cost + h, h, nx, ny))

    if cost_so_far[goal_id] == infinity:
        return None

    path_ids: list[int] = [goal_id]
    while path_ids[-1] != start_id:
        path_ids.append(came_from[path_ids[-1]])
    path_ids.reverse()
    return [(cell_id % size, cell_id // size) for cell_id in path_ids]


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
