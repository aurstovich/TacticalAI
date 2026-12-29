"""Обёртка среды с воспроизводимым потоком seed для обучения (CP7).

`TacticalEnv.reset(None)` (и `World.reset(None)`) сохраняет текущий seed —
это семантика CP5, нужная для детерминированного повторного запуска.
Автоматические сбросы SB3 вызывают `env.reset()` без seed, поэтому без
обёртки обучение на сценарии C бесконечно повторяло бы одну карту.

`SeedStreamWrapper` решает это отдельным механизмом, не меняя CP5:

* каждый `reset(...)` в тренировочном режиме (по умолчанию
  `honor_explicit_seed=False`) берёт следующий seed из детерминированного
  потока `numpy.random.default_rng(stream_seed)` в диапазоне
  `[TRAINING_SEED_MIN, TRAINING_SEED_MAX]` (1_000_000 .. 2**31−1);
  seed, переданный SB3 при первом reset (например, 42), игнорируется — иначе
  первый эпизод получил бы seed обучения и мог пересечься с seed оценки;
* при `honor_explicit_seed=True` явный `reset(seed=X)` использует X и не
  сдвигает поток (для ручных экспериментов; в train.py не используется);
* диапазон seed обучения не пересекается с типичными seed оценки (1..N,
  меньше 1_000_000);
* `info["episode_seed"]` содержит seed эпизода, `seed_history` — все seed,
  использованные обёрткой.

Модуль не импортирует `stable_baselines3`/`torch` — только `gymnasium` и numpy.
"""

from __future__ import annotations

import numpy as np
import gymnasium as gym

TRAINING_SEED_MIN = 1_000_000
TRAINING_SEED_MAX = 2**31 - 1


class SeedStreamWrapper(gym.Wrapper):
    """Gymnasium-обёртка: reset() → следующий seed обучения из потока."""

    def __init__(
        self,
        env: gym.Env,
        seed: int,
        *,
        honor_explicit_seed: bool = False,
    ) -> None:
        super().__init__(env)
        self.stream_seed = int(seed)
        self.honor_explicit_seed = bool(honor_explicit_seed)
        self._rng = np.random.default_rng(self.stream_seed)
        self.episode_index = 0
        self.last_seed: int | None = None
        self.seed_history: list[int] = []

    def next_seed(self) -> int:
        """Следующий seed обучения из детерминированного потока."""
        return int(self._rng.integers(TRAINING_SEED_MIN, TRAINING_SEED_MAX + 1))

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None and self.honor_explicit_seed:
            used_seed = int(seed)
        else:
            used_seed = self.next_seed()
        observation, info = self.env.reset(seed=used_seed, options=options)
        self.last_seed = used_seed
        self.episode_index += 1
        self.seed_history.append(used_seed)
        result_info = dict(info)
        result_info["episode_seed"] = used_seed
        return observation, result_info

    def action_masks(self):
        """Прокси к action_masks() обёрнутой среды (контракт MaskablePPO)."""
        return self.env.action_masks()
