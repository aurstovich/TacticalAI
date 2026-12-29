"""Карта боя: сетка местности, процедурная генерация по seed, запросы.

Координаты в публичном API — (x, y). Внутри сетка хранится как grid[y, x].
"""

from __future__ import annotations

from collections import deque

import numpy as np

from simulation.terrain import (
    TERRAIN_REGISTRY,
    TerrainProperties,
    TerrainType,
    properties,
)

_NEIGHBOR_STEPS = (
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
)

ASCII_BY_TERRAIN = {
    TerrainType.OPEN: ".",
    TerrainType.FOREST: "F",
    TerrainType.BUILDING: "B",
    TerrainType.ROAD: "=",
    TerrainType.OBSTACLE: "#",
    TerrainType.COVER: "c",
}
TERRAIN_BY_ASCII = {symbol: terrain for terrain, symbol in ASCII_BY_TERRAIN.items()}


class GameMap:
    """Сетка местности фиксированного размера."""

    def __init__(self, grid: np.ndarray) -> None:
        array = np.asarray(grid, dtype=np.int8)
        if array.ndim != 2 or array.shape[0] != array.shape[1]:
            raise ValueError(f"ожидалась квадратная сетка, получено {array.shape}")
        known = {int(t) for t in TerrainType}
        unknown = set(np.unique(array).tolist()) - known
        if unknown:
            raise ValueError(f"неизвестные значения местности: {sorted(unknown)}")
        self.grid = array
        self.size = int(array.shape[0])
        self._passable_cache: np.ndarray | None = None
        self._move_cost_cache: np.ndarray | None = None

    # --- размеры и границы -------------------------------------------------

    def in_bounds(self, pos) -> bool:
        x, y = float(pos[0]), float(pos[1])
        return 0.0 <= x < self.size and 0.0 <= y < self.size

    def in_bounds_cell(self, cell: tuple[int, int]) -> bool:
        x, y = int(cell[0]), int(cell[1])
        return 0 <= x < self.size and 0 <= y < self.size

    # --- доступ к местности ------------------------------------------------

    def terrain_at(self, pos) -> TerrainType:
        cell = self.cell_of(pos)
        return TerrainType(int(self.grid[cell[1], cell[0]]))

    def properties_at(self, pos) -> TerrainProperties:
        return properties(self.terrain_at(pos))

    def is_passable(self, pos) -> bool:
        if not self.in_bounds(pos):
            return False
        x, y = self.cell_of(pos)
        return bool(self.passable_mask()[y, x])

    def move_cost(self, pos) -> float:
        return self.properties_at(pos).move_cost

    def cell_of(self, pos) -> tuple[int, int]:
        """Клетка, в которой находится точка (округление к ближайшему центру)."""
        x = int(round(float(pos[0])))
        y = int(round(float(pos[1])))
        return (
            min(max(x, 0), self.size - 1),
            min(max(y, 0), self.size - 1),
        )

    def passable_mask(self) -> np.ndarray:
        """Булев массив проходимых клеток (кэшируется)."""
        if self._passable_cache is None:
            mask = np.zeros_like(self.grid, dtype=bool)
            for terrain, props in TERRAIN_REGISTRY.items():
                if props.passable:
                    mask |= self.grid == int(terrain)
            self._passable_cache = mask
        return self._passable_cache

    def move_cost_mask(self) -> np.ndarray:
        """Массив стоимости шага по клеткам (кэшируется; CP7)."""
        if self._move_cost_cache is None:
            costs = np.zeros(self.grid.shape, dtype=np.float64)
            for terrain, props in TERRAIN_REGISTRY.items():
                costs[self.grid == int(terrain)] = props.move_cost
            self._move_cost_cache = costs
        return self._move_cost_cache

    def invalidate_cache(self) -> None:
        self._passable_cache = None
        self._move_cost_cache = None

    # --- изменение карты ---------------------------------------------------

    def set_terrain(self, pos, terrain: TerrainType) -> None:
        x, y = self.cell_of(pos)
        self.grid[y, x] = int(terrain)
        self.invalidate_cache()

    def clear_area(self, center, radius: float, terrain: TerrainType = TerrainType.OPEN) -> None:
        """Сделать круглую зону однородной (например, стартовые площадки)."""
        cx, cy = float(center[0]), float(center[1])
        for y in range(self.size):
            for x in range(self.size):
                if (x - cx) ** 2 + (y - cy) ** 2 <= radius * radius:
                    self.grid[y, x] = int(terrain)
        self.invalidate_cache()

    # --- связность ---------------------------------------------------------

    def reachable_cells(self, start) -> set[tuple[int, int]]:
        """Множество проходимых клеток, достижимых из start.

        Используются 8 направлений — та же связность, что и у движения.
        Для скорости обход идёт по кэшу passable_mask() (CP7): результат
        побитово совпадает с проверкой is_passable для каждой клетки.
        """
        start_cell = self.cell_of(start)
        mask = self.passable_mask()
        sx, sy = start_cell
        if not bool(mask[sy, sx]):
            return set()
        size = self.size
        seen = {start_cell}
        queue = deque([start_cell])
        while queue:
            x, y = queue.popleft()
            for nx, ny in (
                (x + 1, y),
                (x - 1, y),
                (x, y + 1),
                (x, y - 1),
                (x + 1, y + 1),
                (x + 1, y - 1),
                (x - 1, y + 1),
                (x - 1, y - 1),
            ):
                if not (0 <= nx < size and 0 <= ny < size):
                    continue
                if (nx, ny) in seen or not bool(mask[ny, nx]):
                    continue
                # Диагональ не должна проходить сквозь угол непроходимой клетки.
                if nx != x and ny != y:
                    if not bool(mask[y, nx]) or not bool(mask[ny, x]):
                        continue
                seen.add((nx, ny))
                queue.append((nx, ny))
        return seen

    def is_connected(self, a, b) -> bool:
        """Есть ли путь a→b (8 направлений, диагональ без среза угла).

        CP7: ранний выход при достижении цели и обход по кэшу passable_mask();
        результат совпадает с проверкой `cell_of(b) in reachable_cells(a)`.
        """
        start = self.cell_of(a)
        target = self.cell_of(b)
        size = self.size
        mask = self.passable_mask()
        sx, sy = start
        if not bool(mask[sy, sx]):
            return False
        goal_id = target[1] * size + target[0]
        start_id = sy * size + sx
        if start_id == goal_id:
            return True
        visited = bytearray(size * size)
        visited[start_id] = 1
        queue = deque([start_id])
        while queue:
            cell_id = queue.popleft()
            x = cell_id % size
            y = cell_id // size
            for dx, dy in _NEIGHBOR_STEPS:
                nx = x + dx
                ny = y + dy
                if not (0 <= nx < size and 0 <= ny < size):
                    continue
                nid = ny * size + nx
                if visited[nid] or not mask[ny, nx]:
                    continue
                if dx != 0 and dy != 0:
                    if not mask[y, nx] or not mask[ny, x]:
                        continue
                if nid == goal_id:
                    return True
                visited[nid] = 1
                queue.append(nid)
        return False

    def ensure_connected(self, a, b, terrain: TerrainType = TerrainType.OPEN) -> bool:
        """Гарантировать путь a→b, при необходимости прорубив коридор.

        Возвращает True, если карта была изменена.
        """
        if self.is_connected(a, b):
            return False
        for x, y in _line_cells(self.cell_of(a), self.cell_of(b)):
            if not self.is_passable((x, y)):
                self.grid[y, x] = int(terrain)
        self.invalidate_cache()
        return True

    # --- построение --------------------------------------------------------

    @classmethod
    def filled(cls, size: int, terrain: TerrainType = TerrainType.OPEN) -> "GameMap":
        return cls(np.full((size, size), int(terrain), dtype=np.int8))

    @classmethod
    def from_rows(cls, rows: list[str]) -> "GameMap":
        """Построить карту из ASCII-строк (для фиксированных сценариев и тестов)."""
        if not rows:
            raise ValueError("пустой список строк карты")
        width = len(rows[0])
        for index, row in enumerate(rows):
            if len(row) != width:
                raise ValueError(f"строка {index} длиной {len(row)}, ожидалось {width}")
        grid = np.zeros((len(rows), width), dtype=np.int8)
        for y, row in enumerate(rows):
            for x, symbol in enumerate(row):
                if symbol not in TERRAIN_BY_ASCII:
                    raise ValueError(f"неизвестный символ местности '{symbol}' в ({x}, {y})")
                grid[y, x] = int(TERRAIN_BY_ASCII[symbol])
        return cls(grid)

    def to_ascii(self) -> str:
        return "\n".join(
            "".join(ASCII_BY_TERRAIN[TerrainType(int(value))] for value in row)
            for row in self.grid
        )

    def readonly_grid(self) -> np.ndarray:
        """Копия сетки только для чтения — для неизменяемых снимков."""
        copy = self.grid.copy()
        copy.flags.writeable = False
        return copy

    @classmethod
    def random(
        cls,
        seed: int | None = None,
        size: int = 50,
        density: float = 1.0,
        rng: np.random.Generator | None = None,
    ) -> "GameMap":
        """Процедурная карта. Один и тот же seed даёт побитово ту же карту."""
        generator = rng if rng is not None else np.random.default_rng(seed)
        if size < 10:
            raise ValueError("size должен быть >= 10")
        grid = np.full((size, size), int(TerrainType.OPEN), dtype=np.int8)

        def paint(x: int, y: int, terrain: TerrainType, allow_road: bool = False) -> None:
            if not (0 <= x < size and 0 <= y < size):
                return
            if not allow_road and grid[y, x] == int(TerrainType.ROAD):
                return
            grid[y, x] = int(terrain)

        # 1. Дороги: горизонтальная и вертикальная с изломом. Дороги не
        #    перекрываются другими типами, поэтому служат каркасом связности.
        road_y = int(generator.integers(size // 4, 3 * size // 4))
        for x in range(size):
            paint(x, road_y, TerrainType.ROAD, allow_road=True)
            if generator.random() < 0.22 * density:
                road_y = int(np.clip(road_y + generator.integers(-1, 2), 2, size - 3))
                paint(x, road_y, TerrainType.ROAD, allow_road=True)

        road_x = int(generator.integers(size // 4, 3 * size // 4))
        for y in range(size):
            paint(road_x, y, TerrainType.ROAD, allow_road=True)
            if generator.random() < 0.22 * density:
                road_x = int(np.clip(road_x + generator.integers(-1, 2), 2, size - 3))
                paint(road_x, y, TerrainType.ROAD, allow_road=True)

        # 2. Лес: блуждающие пятна.
        for _ in range(int(generator.integers(3, 6))):
            x = int(generator.integers(1, size - 1))
            y = int(generator.integers(1, size - 1))
            for _ in range(int(generator.integers(18, 45) * density)):
                paint(x, y, TerrainType.FOREST)
                x = int(np.clip(x + generator.integers(-1, 2), 1, size - 2))
                y = int(np.clip(y + generator.integers(-1, 2), 1, size - 2))

        # 3. Здания: прямоугольные блоки.
        for _ in range(int(generator.integers(2, 5))):
            width = int(generator.integers(2, 6))
            height = int(generator.integers(2, 6))
            x = int(generator.integers(1, max(2, size - width - 1)))
            y = int(generator.integers(1, max(2, size - height - 1)))
            for by in range(y, min(y + height, size - 1)):
                for bx in range(x, min(x + width, size - 1)):
                    paint(bx, by, TerrainType.BUILDING)

        # 4. Непроходимые препятствия: мелкие кластеры.
        for _ in range(int(generator.integers(4, 9))):
            x = int(generator.integers(1, size - 1))
            y = int(generator.integers(1, size - 1))
            for _ in range(int(generator.integers(2, 5))):
                paint(x, y, TerrainType.OBSTACLE)
                x = int(np.clip(x + generator.integers(-1, 2), 1, size - 2))
                y = int(np.clip(y + generator.integers(-1, 2), 1, size - 2))

        # 5. Укрытия: одиночные клетки и пары.
        for _ in range(int(generator.integers(10, 20))):
            x = int(generator.integers(1, size - 1))
            y = int(generator.integers(1, size - 1))
            paint(x, y, TerrainType.COVER)
            if generator.random() < 0.5:
                paint(int(np.clip(x + generator.integers(-1, 2), 1, size - 2)), y, TerrainType.COVER)

        return cls(grid)


def _line_cells(start: tuple[int, int], end: tuple[int, int]) -> list[tuple[int, int]]:
    """Клетки отрезка между двумя центрами (целочисленный Брезенхем)."""
    x0, y0 = start
    x1, y1 = end
    cells: list[tuple[int, int]] = []
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    while True:
        cells.append((x0, y0))
        if x0 == x1 and y0 == y1:
            break
        double_err = 2 * err
        if double_err > -dy:
            err -= dy
            x0 += sx
        if double_err < dx:
            err += dx
            y0 += sy
    return cells
