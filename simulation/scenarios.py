"""Сценарии боя: сборка мира из карты, отделений, приказов и правила победы."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from simulation.config import SimConfig
from simulation.map import GameMap
from simulation.orders import Order, OrderKind
from simulation.terrain import TerrainType
from simulation.units import Side, Squad
from simulation.world import VictoryRule, World

def _center(size: int) -> float:
    """Геометрический центр сетки.

    Для карты 50×50 это 24.5, а не 25.0: сетка занимает координаты 0..49,
    поэтому ось симметрии проходит между клетками 24 и 25. Если поставить
    цель в 25.0, одна сторона оказывается на клетку ближе к ней — это даёт
    структурную асимметрию, а не баланс.
    """
    return (size - 1) / 2.0


@dataclass(frozen=True)
class ScenarioInfo:
    """Описание сценария для CLI и интерфейса."""

    id: str
    title: str
    description: str
    victory_mode: str
    max_ticks: int = 300


SCENARIO_INFO: dict[str, ScenarioInfo] = {
    "A": ScenarioInfo(
        id="A",
        title="Открытая местность",
        description="Два отделения на открытой местности, почти без укрытий.",
        victory_mode="attrition",
    ),
    "B": ScenarioInfo(
        id="B",
        title="Укрытия",
        description="Здания, лес и укрытия; удержание центральной точки.",
        victory_mode="objective",
    ),
    "C": ScenarioInfo(
        id="C",
        title="Смешанная местность",
        description="Процедурная карта со всеми типами местности.",
        victory_mode="objective",
    ),
    "symmetric": ScenarioInfo(
        id="symmetric",
        title="Симметричная карта (для зеркальных прогонов)",
        description="Открытая симметричная карта, чистое сравнение сторон.",
        victory_mode="attrition",
    ),
}


def _open_map(config: SimConfig, sparse_cover: bool) -> GameMap:
    game_map = GameMap.filled(config.map_size, TerrainType.OPEN)
    if not sparse_cover:
        return game_map
    size = config.map_size
    # Координаты подобраны так, чтобы отражение x → size-1-x давало ту же
    # картину: иначе одна сторона получает укрытие, а другая нет.
    cover_cells = [
        (12, 12), (37, 12), (12, 37), (37, 37),
        (24, 10), (24, 39), (10, 24), (39, 24),
    ]
    for x, y in cover_cells:
        game_map.set_terrain((x, y), TerrainType.COVER)
    return game_map


def _cover_map(config: SimConfig) -> GameMap:
    """Симметричная карта с зданиями, лесом и укрытиями."""
    game_map = GameMap.filled(config.map_size, TerrainType.OPEN)
    size = config.map_size

    def paint_symmetric(x: int, y: int, terrain: TerrainType) -> None:
        for px, py in ((x, y), (size - 1 - x, y), (x, size - 1 - y), (size - 1 - x, size - 1 - y)):
            game_map.set_terrain((px, py), terrain)

    # Кварталы зданий в четырёх углах.
    for ox, oy in ((8, 8), (8, 34), (34, 8), (34, 34)):
        for dy in range(4):
            for dx in range(5):
                paint_symmetric(ox + dx, oy + dy, TerrainType.BUILDING)

    # Лесные массивы по флангам.
    forest_centers = [(16, 16), (16, 34), (34, 16), (34, 34), (25, 14), (25, 36)]
    for fx, fy in forest_centers:
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                if abs(dx) + abs(dy) <= 3:
                    paint_symmetric(fx + dx, fy + dy, TerrainType.FOREST)

    # Укрытия вокруг центра.
    center = _center(size)
    for angle in range(0, 360, 45):
        rad = np.deg2rad(angle)
        x = int(round(center + 5 * np.cos(rad)))
        y = int(round(center + 5 * np.sin(rad)))
        paint_symmetric(x, y, TerrainType.COVER)

    # Небольшие препятствия, чтобы обзор местами перекрывался.
    for ox, oy in ((20, 25), (25, 20), (30, 25), (25, 30)):
        paint_symmetric(ox, oy, TerrainType.OBSTACLE)

    # Стартовые площадки должны быть свободны.
    game_map.clear_area((6.0, center), 3.0, TerrainType.OPEN)
    game_map.clear_area((size - 7.0, center), 3.0, TerrainType.OPEN)
    return game_map


def _build_map(
    key: str,
    config: SimConfig,
    seed: int | None,
    friendly_pos,
    enemy_pos,
) -> GameMap:
    """Собрать карту сценария для данного seed (CP5: вызывается и в reset)."""
    size = config.map_size
    if key == "A":
        return _open_map(config, sparse_cover=True)
    if key == "B":
        return _cover_map(config)
    if key == "C":
        game_map = GameMap.random(seed=seed, size=size)
        game_map.clear_area(friendly_pos, 3.0, TerrainType.OPEN)
        game_map.clear_area(enemy_pos, 3.0, TerrainType.OPEN)
        game_map.ensure_connected(friendly_pos, enemy_pos)
        return game_map
    return GameMap.filled(size, TerrainType.OPEN)  # symmetric


def _make_squads(
    config: SimConfig,
    friendly_pos,
    enemy_pos,
    friendly_size: int | None = None,
    enemy_size: int | None = None,
    swap_sides: bool = False,
) -> list[Squad]:
    size = config.squad_size
    friendly_size = size if friendly_size is None else friendly_size
    enemy_size = size if enemy_size is None else enemy_size

    blue = Squad.create("blue-1", Side.FRIENDLY, "1-е отделение", friendly_pos, friendly_size, config)
    red = Squad.create("red-1", Side.ENEMY, "Отделение противника", enemy_pos, enemy_size, config)

    if swap_sides:
        # Перестановка сторон: тот же расклад, но роли противоположны.
        blue.side = Side.ENEMY
        red.side = Side.FRIENDLY
    return [blue, red]


def build_scenario(
    scenario_id: str,
    seed: int | None = None,
    config: SimConfig | None = None,
    friendly_size: int | None = None,
    enemy_size: int | None = None,
    max_ticks: int | None = None,
    swap_sides: bool = False,
) -> World:
    """Собрать мир по идентификатору сценария."""
    config = config or SimConfig.load()
    key = str(scenario_id).upper() if str(scenario_id).upper() in ("A", "B", "C") else str(scenario_id)
    if key not in SCENARIO_INFO:
        raise ValueError(f"неизвестный сценарий {scenario_id!r}")

    info = SCENARIO_INFO[key]
    size = config.map_size
    center = _center(size)
    friendly_pos = (6.0, center)
    enemy_pos = (float(size - 7), center)

    if key == "A":
        victory = VictoryRule(mode="attrition")
        objectives: list[tuple[float, float]] = []
    elif key in ("B", "C"):
        victory = VictoryRule(
            mode="objective",
            hold_ticks=config.hold_ticks,
            objective_radius=config.hold_radius,
        )
        objectives = [(center, center)]
    else:  # symmetric
        victory = VictoryRule(mode="attrition")
        objectives = []

    def map_factory(map_seed: int | None) -> GameMap:
        return _build_map(key, config, map_seed, friendly_pos, enemy_pos)

    game_map = map_factory(seed)

    squads = _make_squads(
        config,
        friendly_pos,
        enemy_pos,
        friendly_size=friendly_size,
        enemy_size=enemy_size,
        swap_sides=swap_sides,
    )

    # Начальные приказы выдаёт сценарий (уровень 1), а не политика.
    # У каждого отделения свой приказ: нельзя выдавать обеим сторонам одну и
    # ту же точку, иначе одна сторона «обороняет» собственную позицию.
    for squad in squads:
        if objectives:
            order = Order(OrderKind.SEIZE, objective=objectives[0], issued_tick=0)
        else:
            # Цель — противоположная стартовая позиция.
            target = (
                enemy_pos
                if squad.distance_to(friendly_pos) < squad.distance_to(enemy_pos)
                else friendly_pos
            )
            order = Order(OrderKind.SEIZE, objective=target, issued_tick=0)
        squad.set_order(order, tick=0)

    world = World(
        game_map=game_map,
        squads=squads,
        config=config,
        seed=seed,
        objectives=objectives,
        victory=victory,
        max_ticks=max_ticks if max_ticks is not None else info.max_ticks,
    )
    world.scenario_id = key
    world.scenario_title = info.title
    world.set_map_factory(map_factory)
    return world


def list_scenarios() -> list[ScenarioInfo]:
    return [SCENARIO_INFO[key] for key in ("A", "B", "C")]
