"""Конфигурация симуляции: все числовые константы вынесены из кода."""

from __future__ import annotations

import json
from dataclasses import dataclass, fields, replace
from pathlib import Path

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "default.json"


@dataclass(frozen=True, slots=True)
class SimConfig:
    """Неизменяемый набор параметров симуляции и баланса.

    slots=True убирает __dict__: конфигурацию нельзя изменить даже через
    vars(config)[...]. Обычная запись атрибута блокируется frozen=True.
    """

    map_size: int = 50
    dt: float = 1.0
    squad_size: int = 10
    squad_speed: float = 1.2
    formation_spacing: float = 0.55
    vision_range: float = 16.0
    los_block_threshold: float = 0.6
    engage_range: float = 12.0
    ammo_start: float = 400.0
    ammo_per_burst: float = 12.0
    max_ticks: int = 300
    contact_memory: int = 20
    decision_interval: int = 5
    wounded_ratio: float = 0.30
    lethality: float = 0.085
    defend_bonus: float = 0.30
    morale_loss_per_casualty: float = 0.09
    suppression_morale_drop: float = 0.04
    fatigue_gain: float = 0.010
    fatigue_recovery: float = 0.004
    rout_morale_threshold: float = 0.20
    low_ammo_ratio: float = 0.15
    hold_radius: float = 2.5
    hold_ticks: int = 8
    share_contacts: bool = False
    posture_speed_moving: float = 1.0
    posture_speed_defensive: float = 0.7
    posture_speed_prone: float = 0.25
    posture_concealment_defensive: float = 0.0
    posture_concealment_prone: float = 0.3

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        if self.map_size < 10:
            raise ValueError("map_size должен быть >= 10")
        if not 1 <= self.squad_size <= 40:
            raise ValueError("squad_size должен быть в пределах 1..40")
        if self.squad_speed <= 0:
            raise ValueError("squad_speed должен быть > 0")
        if self.vision_range <= 0 or self.engage_range <= 0:
            raise ValueError("vision_range и engage_range должны быть > 0")
        if not 0.0 < self.los_block_threshold <= 1.0:
            raise ValueError("los_block_threshold должен быть в (0, 1]")
        if self.max_ticks < 1:
            raise ValueError("max_ticks должен быть >= 1")
        if self.decision_interval < 1:
            raise ValueError("decision_interval должен быть >= 1")
        for name in (
            "wounded_ratio",
            "defend_bonus",
            "morale_loss_per_casualty",
            "suppression_morale_drop",
            "fatigue_gain",
            "fatigue_recovery",
            "rout_morale_threshold",
            "low_ammo_ratio",
        ):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name}={value} должен быть в диапазоне 0..1")
        for name in (
            "posture_speed_moving",
            "posture_speed_defensive",
            "posture_speed_prone",
        ):
            value = getattr(self, name)
            if not 0.05 <= value <= 1.0:
                raise ValueError(f"{name}={value} должен быть в диапазоне 0.05..1.0")
        for name in ("posture_concealment_defensive", "posture_concealment_prone"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name}={value} должен быть в диапазоне 0..1")
        if self.ammo_start <= 0 or self.ammo_per_burst < 0:
            raise ValueError("ammo_start должен быть > 0, ammo_per_burst >= 0")
        if self.hold_radius <= 0 or self.hold_ticks < 1:
            raise ValueError("hold_radius > 0 и hold_ticks >= 1")

    @classmethod
    def from_dict(cls, data: dict) -> "SimConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"неизвестные ключи конфигурации: {sorted(unknown)}")
        return cls(**data)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "SimConfig":
        config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
        with open(config_path, encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))

    def with_overrides(self, **overrides) -> "SimConfig":
        """Вернуть копию конфигурации с изменёнными полями."""
        return replace(self, **overrides)
