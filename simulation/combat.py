"""Условная боевая система: обмен огнём, потери, мораль, боеприпасы.

Модель намеренно абстрактная: нет баллистики и отдельных видов оружия.
Обмен огнём одновременный — обе стороны считают результат по состоянию
на начало тика, поэтому порядок обработки не даёт преимущества.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from simulation.actions import Posture
from simulation.config import SimConfig
from simulation.map import GameMap
from simulation.units import Squad, SquadState


@dataclass(frozen=True)
class FireResult:
    """Результат одного выстрела отделения по отделению."""

    attacker_id: str
    defender_id: str
    expected: float
    losses: int


def distance_between(a, b) -> float:
    return math.dist(
        (float(a[0]), float(a[1])),
        (float(b[0]), float(b[1])),
    )


def distance_factor(distance: float, config: SimConfig) -> float:
    """Чем дальше цель, тем ниже эффективность огня."""
    if distance > config.engage_range:
        return 0.0
    ratio = distance / config.engage_range
    return max(0.2, 1.0 - 0.8 * ratio)


def defense_bonus(defender: Squad) -> float:
    """Бонус изготовки: обороняющееся отделение получает меньше потерь."""
    if defender.posture is Posture.DEFENSIVE:
        return 1.0
    if defender.posture is Posture.PRONE:
        return 0.7
    return 0.0


def expected_losses(
    attacker: Squad,
    defender: Squad,
    game_map: GameMap,
    config: SimConfig,
) -> float:
    """Ожидаемые потери защитника за один тик огня."""
    if attacker.ammo <= 0 or attacker.strength <= 0 or defender.strength <= 0:
        return 0.0
    distance = distance_between(attacker.position, defender.position)
    factor = distance_factor(distance, config)
    if factor <= 0.0:
        return 0.0
    target_cover = game_map.properties_at(defender.position).cover
    cover_factor = 1.0 - target_cover
    posture_factor = 1.0 - config.defend_bonus * defense_bonus(defender)
    return (
        attacker.firepower(config)
        * config.lethality
        * factor
        * cover_factor
        * posture_factor
    )


def resolve_exchange(
    pairs: list[tuple[Squad, Squad]],
    game_map: GameMap,
    config: SimConfig,
    rng: np.random.Generator,
) -> list[FireResult]:
    """Одновременный обмен огнём.

    Все ожидания считаются по состоянию на начало тика, затем бросаются
    потери. Применение потерь — отдельный шаг (apply_results).
    """
    staged: list[FireResult] = []
    for attacker, defender in pairs:
        expectation = expected_losses(attacker, defender, game_map, config)
        if expectation <= 0.0:
            staged.append(FireResult(attacker.id, defender.id, 0.0, 0))
            continue
        losses = int(rng.poisson(expectation))
        staged.append(FireResult(attacker.id, defender.id, expectation, losses))
    return staged


def apply_results(
    results: list[FireResult],
    squads: dict[str, Squad],
    config: SimConfig,
    rng: np.random.Generator,
) -> list[str]:
    """Применить потери, расход боеприпасов, падение морали. Вернуть события."""
    events: list[str] = []
    fired: set[str] = set()
    under_fire: set[str] = set()

    for result in results:
        if result.expected <= 0.0:
            continue
        fired.add(result.attacker_id)
        under_fire.add(result.defender_id)
        defender = squads.get(result.defender_id)
        if defender is None:
            continue
        if result.losses > 0:
            removed = defender.apply_casualties(result.losses, config, rng)
            if removed:
                defender.morale = max(
                    0.0, defender.morale - config.morale_loss_per_casualty * len(removed)
                )
                events.append(
                    f"{defender.side.label} {defender.name}: потери {len(removed)}"
                )

    # Расход боеприпасов у стрелявших.
    for squad_id in sorted(fired):
        squad = squads.get(squad_id)
        if squad is None:
            continue
        squad.ammo = max(0.0, squad.ammo - config.ammo_per_burst)

    # Подавление: мораль падает даже при нулевых потерях.
    for squad_id in sorted(under_fire):
        squad = squads.get(squad_id)
        if squad is None:
            continue
        squad.morale = max(0.0, squad.morale - config.suppression_morale_drop)
    return events


def update_squad_status(squads: dict[str, Squad], config: SimConfig) -> list[str]:
    """Пересчитать состояние отделений по итогам тика."""
    events: list[str] = []
    for squad in squads.values():
        previous = squad.state
        if squad.strength <= 0:
            squad.state = SquadState.DESTROYED
        elif squad.morale <= config.rout_morale_threshold:
            squad.state = SquadState.ROUTED
        elif squad.morale < 0.55:
            squad.state = SquadState.SUPPRESSED
        else:
            squad.state = SquadState.ACTIVE

        if squad.state is not previous:
            if squad.state is SquadState.ROUTED:
                events.append(f"{squad.side.label} {squad.name}: отступление")
            elif squad.state is SquadState.DESTROYED:
                events.append(f"{squad.side.label} {squad.name}: уничтожено")
    return events


def update_fatigue(squads: dict[str, Squad], config: SimConfig, moving_ids: set[str]) -> None:
    """Усталость растёт в движении и медленно восстанавливается в покое."""
    for squad in squads.values():
        if squad.id in moving_ids:
            squad.fatigue = min(1.0, squad.fatigue + config.fatigue_gain)
        else:
            squad.fatigue = max(0.0, squad.fatigue - config.fatigue_recovery)
