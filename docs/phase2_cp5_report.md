# CP5 — итоговый отчёт: пересоздание процедурной карты в `World.reset`

Дата: 2026-12-29. Проект: `E:\dev\TacticalAI`.

Основание: `docs/phase2_decisions.md`, отложенная задача **L-09**
(«Пересоздание процедурной карты в `World.reset`», CP5).

## 1. Итог

- `World.reset(seed)` теперь пересоздаёт карту по текущему seed, если у мира
  задана фабрика карты (`World.set_map_factory`).
- `build_scenario` задаёт фабрику для всех сценариев:
  - **C** — новая процедурная карта на каждый seed: `GameMap.random(seed)` +
    очистка стартовых площадок (`clear_area(..., 3.0, OPEN)`) +
    `ensure_connected(friendly_pos, enemy_pos)`;
  - **A / B / symmetric** — прежние детерминированные раскладки (от seed не
    зависят; reset возвращает карту к исходной, отменяя изменения местности).
- `TacticalEnv.reset(seed)` автоматически получает новую карту для C и
  пересчитывает кэш проходимости/маску; `observation` и `action_masks()`
  строятся по новой карте.
- `World.__init__` и другие публичные сигнатуры не менялись; `World`,
  созданный вручную без фабрики, сохраняет прежнее поведение (карта не
  пересоздаётся).
- Новый `tests/test_map_reset.py` — **10 тестов**.

Проверки: **327 быстрых** (317 + 10 CP5) и **7 медленных** тестов зелёные,
`compileall` OK; зеркальный баланс 50 seed не изменился: A 19/26/5 (31.1),
B 27/22/1 (23.4), C 25/24/1 (28.6), 150 прогонов, 0 ошибок, 0 расхождений.

## 2. Реализация

### `simulation/world.py`

- В `World.__init__` добавлен атрибут `self._map_factory = None` (сигнатура
  конструктора не изменена).
- Новый метод:
  ```python
  world.set_map_factory(factory)  # factory(seed) -> GameMap
  ```
- `World.reset(seed=None)`:
  1. если `seed` передан — `self.seed = seed`; `reset(None)` сохраняет
     текущий seed;
  2. если фабрика задана — `self.map = self._map_factory(self.seed)`;
  3. затем как раньше сбрасываются `squads` из `_initial`, `rng`,
     `tick`, `outcome`, `truncated`, `hold_progress`, `events`,
     `rejected_actions`.

Карта пересоздаётся при каждом `reset` (включая `reset(None)`): для C это
детерминированно та же карта при том же seed (и новая при другом seed), для
A/B/symmetric — та же раскладка; изменения местности, сделанные во время
эпизода, откатываются.

### `simulation/scenarios.py`

- Новая функция `_build_map(key, config, seed, friendly_pos, enemy_pos)` —
  единая точка сборки карты для сценариев:
  - `A` → `_open_map(config, sparse_cover=True)`;
  - `B` → `_cover_map(config)`;
  - `C` → `GameMap.random(seed=seed, size=size)` + `clear_area` стартовых
    площадок + `ensure_connected`;
  - иначе (`symmetric`, `C`) → `GameMap.filled(size, OPEN)`.
- `build_scenario` создаёт `map_factory = lambda map_seed: _build_map(...)`,
  строит начальную карту `map_factory(seed)` и передаёт фабрику миру через
  `world.set_map_factory(map_factory)`.

### `environment/gym_env.py`, `environment/evaluation.py`

- Код `TacticalEnv.reset(seed)` не потребовал изменений: он уже вызывает
  `world.reset(seed)` и затем заново вычисляет `passable_cells(view)` для
  кэша и `observe(view)`. После CP5 этого достаточно, чтобы маска/наблюдение
  соответствовали новой карте.
- Обновлён docstring `evaluate_policy`: на C разные seed теперь дают разные
  карты (а не одну карту, зафиксированную при создании среды).

## 3. Тесты CP5 (`tests/test_map_reset.py`, 10)

- `test_random_scenario_reset_with_new_seed_regenerates_map` — C: `reset(2)`
  даёт карту, побитово равную `build_scenario("C", seed=2)`, и сбрасывает
  позиции/тик.
- `test_random_scenario_reset_same_seed_is_reproducible` — повторный `reset`
  с тем же seed даёт ту же карту; `reset(None)` держит текущий seed.
- `test_fixed_scenarios_ignore_seed_on_reset` (A/B/symmetric, параметризовано) —
  раскладка не зависит от seed, но `world.seed` обновляется.
- `test_reset_restores_modified_map` — изменение местности во время эпизода
  откатывается в `reset`.
- `test_generated_maps_keep_spawns_passable_and_connected` — для C seeds 1..10:
  стартовые площадки проходимы, спавны соединены, размер карты сохраняется.
- `test_world_without_map_factory_keeps_map` — `World`, созданный напрямую без
  фабрики, сохраняет прежнюю карту (обратная совместимость).
- `test_env_reset_seed_regenerates_map_and_updates_mask` — `TacticalEnv("C")`:
  `reset(2)` меняет карту; `action_masks()`/`passable_cells` соответствуют
  новой карте (кэш не устарел); `reset(1)` возвращает прежние карту,
  наблюдение и маску.
- `test_env_reset_reproduces_episode_on_new_map` — эпизод на C воспроизводим
  при возврате к тому же seed, при этом карты seed=3 и seed=4 различаются.

## 4. Влияние на метрики CP3-харнесса (сценарий C)

A и B не изменились (детерминированные карты). Для C в CP3 карта
фиксировалась при создании среды, поэтому все seed шли на одной карте; после
CP5 каждый seed C получает свою карту. Контрольный прогон `evaluate.py
--seeds 10` (скриптовый противник, `frame_skip=5`):

| Политика | Сценарий | W/D/L | truncated | mean reward | mean ticks | own losses | enemy ammo | contact rate | early break |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `hold` | A | 0/0/10 | 0 | −1.165 | 38.6 | 3.3 | 163.2 | 100 % | done=10, new_contact=10 |
| `hold` | B | 0/0/10 | 0 | −1.130 | 48.7 | 2.6 | 176.4 | 100 % | done=10, new_contact=10 |
| `hold` | C | 5/0/5 | 5 | 0.000 | 173.0 | 0.0 | 0.0 | 0 % | done=5, truncated=5 |
| `random` | A | 0/0/10 | 0 | −1.270 | 29.3 | 5.4 | 118.8 | 100 % | done=10, new_contact=10, rejected_action=1 |
| `random` | B | 0/0/10 | 0 | −1.190 | 32.6 | 3.8 | 97.2 | 100 % | done=10, new_contact=10, rejected_action=2 |
| `random` | C | 0/0/10 | 0 | −1.195 | 29.6 | 3.9 | 92.4 | 80 % | done=10, new_contact=8, rejected_action=2 |

Пояснение к C/`hold`: на части случайных карт скриптовый противник не
успевает/не может завершить взятие точки за 300 тиков, исход определяется
`_compare_forces()` (5 побед и 5 поражений, часть — с `truncated`); это
свойство случайных карт и скриптового бота, а не оценка баланса. Таблица
CP3-отчёта для C — исторический срез до CP5.

## 5. Ограничения

- `World.newly_seen` (L-03) не исправлялся: `TacticalEnv` его не использует,
  дефект остаётся отдельной задачей.
- Цели (objective), спавны и правила победы не зависят от карты и не
  пересчитываются; меняется только местность (и её кэш проходимости).
- A/B/symmetric — детерминированные карты по замыслу; разнообразие карт
  обучения даёт только C (плюс будущие процедурные сценарии).
- Стоимость `reset` для C включает генерацию карты (единицы миллисекунд).
- Обмен контактами (`share_contacts`) и шум обнаружения в CP5 не входили:
  в исходных документах они не отнесены к CP5 (остаются отдельными задачами
  из списка ограничений Phase 1).

## 6. Файлы

**Новые:** `tests/test_map_reset.py`, `docs/phase2_cp5_report.md`.

**Изменённые:** `simulation/world.py` (фабрика карты, `reset`),
`simulation/scenarios.py` (`_build_map`, фабрика в `build_scenario`),
`environment/evaluation.py` (docstring), `README.md`,
`docs/phase2_decisions.md`, `docs/phase2_baseline.md`,
`docs/phase2_cp2_report.md`, `docs/phase2_cp3_report.md`.

**Не менялись:** `simulation/actions.py`, `simulation/combat.py`,
`simulation/detection.py`, `simulation/map.py`, `simulation/pathfinding.py`,
`simulation/units.py`, `simulation/view.py`, `ai/*`,
`environment/gym_env.py`, `environment/action_space.py`,
`environment/observations.py`, `environment/rewards.py`, `evaluate.py`.

## 7. Воспроизведение

```powershell
.\.venv\Scripts\python.exe -m pytest -q                 # 327 passed
.\.venv\Scripts\python.exe -m pytest -q -m slow         # 7 passed
.\.venv\Scripts\python.exe main.py --mirror --seeds 50  # A 19/26/5, B 27/22/1, C 25/24/1
.\.venv\Scripts\python.exe evaluate.py --policy hold --seeds 10
.\.venv\Scripts\python.exe -m compileall -q ai environment simulation visualization tests main.py runner.py evaluate.py
```
