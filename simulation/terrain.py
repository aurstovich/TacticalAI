"""Типы местности и их характеристики.

Расширение: добавить элемент в TerrainType и строку в TERRAIN_REGISTRY.
Остальной код обращается к свойствам только через properties().
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

Color = tuple[int, int, int]


class TerrainType(IntEnum):
    """Типы местности карты."""

    OPEN = 0
    FOREST = 1
    BUILDING = 2
    ROAD = 3
    OBSTACLE = 4
    COVER = 5


@dataclass(frozen=True)
class TerrainProperties:
    """Характеристики типа местности (ТЗ §4).

    passable         — можно ли войти в клетку;
    move_cost        — множитель стоимости шага (1.0 = базовый);
    cover            — снижение потерь от огня, 0..1;
    concealment      — насколько клетка скрывает находящегося в ней, 0..1;
    vision_block     — насколько клетка гасит линию обзора, 0..1;
    observer_penalty — насколько хуже видит наблюдатель ИЗ этой клетки, 0..1;
    color            — цвет для отрисовки.
    """

    name: str
    passable: bool
    move_cost: float
    cover: float
    concealment: float
    vision_block: float
    observer_penalty: float
    color: Color


TERRAIN_REGISTRY: dict[TerrainType, TerrainProperties] = {
    TerrainType.OPEN: TerrainProperties(
        name="open",
        passable=True,
        move_cost=1.0,
        cover=0.00,
        concealment=0.00,
        vision_block=0.00,
        observer_penalty=0.00,
        color=(198, 193, 168),
    ),
    TerrainType.FOREST: TerrainProperties(
        name="forest",
        passable=True,
        move_cost=1.8,
        cover=0.25,
        concealment=0.45,
        # Один лесной массив обзор не закрывает, два подряд (0.70) — закрывают.
        vision_block=0.35,
        observer_penalty=0.25,
        color=(86, 120, 78),
    ),
    TerrainType.BUILDING: TerrainProperties(
        name="building",
        passable=True,
        move_cost=1.3,
        cover=0.55,
        concealment=0.50,
        # Одно здание на линии (0.65 >= порога 0.6) закрывает обзор.
        vision_block=0.65,
        observer_penalty=0.40,
        color=(150, 148, 145),
    ),
    TerrainType.ROAD: TerrainProperties(
        name="road",
        passable=True,
        move_cost=0.6,
        cover=0.00,
        concealment=0.00,
        vision_block=0.00,
        observer_penalty=0.00,
        color=(122, 118, 110),
    ),
    TerrainType.OBSTACLE: TerrainProperties(
        name="obstacle",
        passable=False,
        move_cost=float("inf"),
        cover=0.00,
        concealment=0.00,
        # Препятствие закрывает обзор полностью.
        vision_block=1.00,
        observer_penalty=0.00,
        color=(64, 60, 56),
    ),
    TerrainType.COVER: TerrainProperties(
        name="cover",
        passable=True,
        move_cost=1.2,
        cover=0.40,
        concealment=0.30,
        vision_block=0.20,
        observer_penalty=0.00,
        color=(170, 152, 112),
    ),
}


def properties(terrain: TerrainType | int) -> TerrainProperties:
    """Свойства типа местности по значению или члену перечисления."""
    return TERRAIN_REGISTRY[TerrainType(int(terrain))]


def min_passable_move_cost() -> float:
    """Минимальная стоимость шага среди проходимых клеток.

    Нужна для допустимой эвристики A*: дорога (0.6) дешевле открытой местности,
    поэтому обычная октальная дистанция завышала бы оценку и ломала поиск.
    """
    return min(p.move_cost for p in TERRAIN_REGISTRY.values() if p.passable)


def _validate_registry() -> None:
    for terrain in TerrainType:
        if terrain not in TERRAIN_REGISTRY:
            raise RuntimeError(f"нет характеристик для типа местности {terrain.name}")
        props = TERRAIN_REGISTRY[terrain]
        for field_name in ("cover", "concealment", "vision_block", "observer_penalty"):
            value = getattr(props, field_name)
            if not 0.0 <= value <= 1.0:
                raise RuntimeError(
                    f"{terrain.name}.{field_name}={value} вне диапазона 0..1"
                )
        if props.passable and props.move_cost <= 0:
            raise RuntimeError(f"{terrain.name}: move_cost должен быть > 0")


_validate_registry()
