# Phase 2 — baseline Phase 1 (CP0)

Дата фиксации: 2026-12-10 (до изменений CP1).
Проект: `E:\dev\TacticalAI`.

## Окружение

| Компонент | Версия |
|---|---|
| Python | 3.13.1 |
| numpy | 2.5.5 |
| pygame | 2.6.1 |
| pytest | 9.2.0 |
| ОС | Windows (win32) |
| Виртуальное окружение | `E:\dev\TacticalAI\.venv` |

Команда запуска: `E:\dev\TacticalAI\.venv\Scripts\python.exe -X utf8` из
`E:\dev\TacticalAI`, с `PYTHONIOENCODING=utf-8`.

## Структура проекта

```
ai/                     политики и Director
  base.py               CommanderPolicy, Decision, DecisionKind
  director.py           связка политик с World, расписание решений
  scripted.py           скриптовый командир (baseline)
configs/default.json    параметры SimConfig
docs/                   отчёты Phase 2
environment/            адаптация мира для внешнего потребителя
  actions.py            дискретное кодирование действий
  observations.py       observation (57 признаков)
main.py                 CLI: GUI, headless, mirror, list, config
pytest.ini              конфигурация тестов
README.md               описание Phase 1
requirements.txt        зависимости Phase 1
runner.py               единая точка headless-прогона сценария
simulation/             механика мира (не импортирует ai/environment/visualization)
  actions.py            Action, ActionType, Posture
  combat.py             огневой обмен, потери, мораль
  config.py             SimConfig (frozen)
  detection.py          обнаружение и контакты
  map.py                карта, генерация, проходимость
  orders.py             приказы (уровень 1)
  pathfinding.py        A*
  scenarios.py          сценарии A/B/C/symmetric
  terrain.py            свойства местности
  units.py              Soldier, Squad, Side, SquadState
  view.py               SquadView, ContactView, OrderView
  world.py              World, StepResult, Outcome
tests/                  168 быстрых + 7 медленных тестов
visualization/          pygame-интерфейс и рендер
```

## CP0: исходные проверки

| Проверка | Результат |
|---|---|
| Быстрые тесты `pytest -q` | **168 passed** (58.79 с) |
| Медленные `pytest -q -m slow` | **7 passed**, 161 deselected (52.70 с) |
| `compileall ai environment simulation visualization tests main.py runner.py` | **OK** |
| Неиспользуемые импорты в production-коде | **нет** (флаги только на `from __future__ import annotations`) |

## CP0: зеркальный баланс (50 seed, `main.py --mirror --seeds 50`)

| Сценарий | Синие | Красные | Ничьи | Средний тик | Симметрия |
|---|---:|---:|---:|---:|---|
| A (открытая местность) | 19 (38 %) | 26 (52 %) | 5 (10 %) | 30.8 | симметрично |
| B (укрытия, точка) | 27 (54 %) | 22 (44 %) | 1 (2 %) | 23.4 | симметрично |
| C (смешанная, точка) | 24 (48 %) | 25 (50 %) | 1 (2 %) | 28.7 | симметрично |

Всего 150 прогонов, 0 ошибок, 0 расхождений при перестановке сторон.

## Ключевые характеристики Phase 1

| Параметр | Значение |
|---|---|
| Размер карты | 50 × 50 |
| Отделений в сценарии | 2 (синие/красные) |
| Размер отделения | 10 (8..12 в тестах) |
| `max_ticks` | 300 (A/B/C) |
| `decision_interval` | 5 |
| `hold_radius` | 2.5 |
| `hold_ticks` | 8 |
| `engage_range` | 12.0 |
| `vision_range` | 16.0 |
| Наблюдение | 57 признаков, `float32`, `[-1, 1]` |
| Дискретное действие | 10 004 индекса (`4·50² + 4`) |
| Слоты контактов | 4 |

## Сравнение после CP1

| Показатель | До CP1 | После CP1 |
|---|---|---|
| Быстрые тесты | 168 passed | **199 passed** (≈59 с) |
| Медленные тесты | 7 passed | **7 passed** (52.78 с) |
| `compileall` | OK | OK |
| Баланс A (син/крас/ничья) | 19/26/5 | 19/26/5 |
| Баланс B | 27/22/1 | 27/22/1 |
| Баланс C | 24/25/1 | 24/25/1 |
| Расхождения при перестановке сторон | 0 | 0 |
| Director после `reset` | хранил состояние прошлого эпизода | полностью сбрасывается |
| `StepResult` | только `done` | `terminated` + `truncated` + `done` |
| Рост `Director.history` | неограничен | `None` / `0` / `N` |

Баланс не изменялся: правки CP1 не касаются боевой механики.

## Сравнение после CP4

Дата: 2026-12-28. Реализованы кодек `environment/action_space.py` и механика
изготовок (CP4.0–CP4.7). Подробности и качественный анализ —
`docs/phase2_cp4_report.md`.

| Показатель | После CP1 | После CP4 |
|---|---|---|
| Быстрые тесты | 199 passed | **248 passed** (199 базовых + 49 новых CP4) |
| Медленные тесты | 7 passed | **7 passed** |
| `compileall` | OK | OK |
| Баланс A (син/крас/ничья) | 19/26/5 (тик 30.8) | 19/26/5 (31.1) |
| Баланс B | 27/22/1 (23.4) | 27/22/1 (23.4) |
| Баланс C | 24/25/1 (28.7) | 25/24/1 (28.6) |
| Расхождения при перестановке сторон | 0 | 0 |
| Дискретное действие | 10 004 (легаси) | + `Discrete(5008)` в `environment/action_space.py`; легаси не изменён |
| Изготовки: скорость | — | `MOVING 1.00`, `DEFENSIVE 0.70`, `PRONE 0.25` |
| Изготовки: скрытность | — | `DEFENSIVE 0.00`, `PRONE 0.30` |
| `defense_bonus` | `DEF 1.0`, `PRONE 0.7`, `MOVING 0.0` | без изменений |
| Наблюдение | 57 признаков, `float32` | без изменений (57 признаков) |
| Маска действий | нет | 5 008 (HOLD + 3 изготовки всегда валидны) |

Коэффициенты изготовок — **рабочие предварительные (экспериментальные)**:
шлюз CP4.6 пройден (отклонение win-rate ≤ 2 п.п., средний тик +1.0 % макс.,
0 ошибок и 0 расхождений). Финальное принятие баланса — после CP2 и
обучения/дополнительных прогонов. При нейтральных коэффициентах
(`1.0/1.0/1.0`, скрытность `0/0`) зеркальный баланс совпадал с CP1
побитово по цифрам (CP4.4).

Новые файлы CP4: `environment/action_space.py`,
`tests/test_action_space.py`, `tests/test_posture.py`,
`docs/phase2_cp4_report.md`. Изменены: `simulation/config.py`,
`simulation/world.py`, `simulation/detection.py`, `configs/default.json`,
`tests/test_movement.py`, `tests/test_detection.py`, документация и README.

## Сравнение после CP2

Дата: 2026-12-29. Реализованы Gymnasium-среда `environment/gym_env.py`
(`TacticalEnv`), `environment/action_source.py` (`ActionSource`,
`ScriptedActionSource`, `ModelActionSource`), frame-skip и early break;
добавлен `gymnasium==1.4.0`. Подробности — `docs/phase2_cp2_report.md`.

| Показатель | После CP4 | После CP2 |
|---|---|---|
| Быстрые тесты | 248 passed | **286 passed** (248 + 38 CP2) |
| Медленные тесты | 7 passed | **7 passed** |
| `compileall` | OK | OK |
| Баланс A (син/крас/ничья) | 19/26/5 (31.1) | 19/26/5 (31.1) |
| Баланс B | 27/22/1 (23.4) | 27/22/1 (23.4) |
| Баланс C | 25/24/1 (28.6) | 25/24/1 (28.6) |
| Расхождения при перестановке сторон | 0 | 0 |
| Пространство действий | `Discrete(5008)` | без изменений (`action_space`) |
| Наблюдение | 57 признаков, `float32` | без изменений (57 признаков) |
| Среда | нет | `TacticalEnv(gym.Env)`: `reset`, `step`, `action_masks` |
| Frame-skip | нет | до `config.decision_interval` (5) тиков на шаг; `frame_skip` переопределяется |
| Ранний разрыв кадра | нет | `new_contact`, `target_lost`, `rejected_action`, `done`, `truncated` |
| Противник по умолчанию | — | `ScriptedActionSource` |
| Зависимости | numpy, pygame, pytest | + `gymnasium==1.4.0` (SB3/PyTorch не ставились) |

Симуляция, ИИ и легаси-кодек не изменялись: CP2 аддитивен, зеркальный
баланс совпадает с CP4 по цифрам. Новые файлы CP2:
`environment/action_source.py`, `environment/gym_env.py`,
`tests/test_action_source.py`, `tests/test_gym_env.py`,
`docs/phase2_cp2_report.md`. Изменены: `requirements.txt`,
`tests/test_action_space.py` (граница импорта gymnasium), документация и README.

## Сравнение после CP3

Дата: 2026-12-29. CP3 введён как этап «система наград, метрики и оценочный
харнесс для `TacticalEnv`» (без SB3/PyTorch): `environment/rewards.py`
(`RewardConfig`, `RewardModel`, `RewardBreakdown`), `environment/evaluation.py`
(`EpisodeMetrics`, `EvaluationReport`, `evaluate_episode`, `evaluate_policy`,
`hold_policy`, `make_random_policy`), `evaluate.py` (CLI). Подробности,
метрики и ограничения — `docs/phase2_cp3_report.md`.

| Показатель | После CP2 | После CP3 |
|---|---|---|
| Быстрые тесты | 286 passed | **317 passed** (286 + 31 CP3) |
| Медленные тесты | 7 passed | **7 passed** |
| `compileall` (вкл. `evaluate.py`) | OK | OK |
| Баланс A (син/крас/ничья) | 19/26/5 (31.1) | 19/26/5 (31.1) |
| Баланс B | 27/22/1 (23.4) | 27/22/1 (23.4) |
| Баланс C | 25/24/1 (28.6) | 25/24/1 (28.6) |
| Расхождения при перестановке сторон | 0 | 0 |
| Награда по умолчанию | формула CP2 | без изменений (`RewardConfig()` = формула CP2) |
| `info` среды | 6 ключей | + `reward_breakdown` (компоненты награды) |
| Система наград | в `gym_env.py` | `RewardConfig` + `RewardModel` (`environment/rewards.py`) |
| Метрики и харнесс | нет | `evaluate_episode` / `evaluate_policy` / `evaluate.py` |
| Зависимости | numpy, pygame, pytest, gymnasium | без изменений (SB3/PyTorch не ставились) |

Пример метрик харнесса (A/B/C, 10 seed, скриптовый противник, `frame_skip=5`):

| Политика | Сценарий | W/D/L | mean reward | mean ticks | own losses | enemy ammo | contact rate |
|---|---|---|---:|---:|---:|---:|---:|
| `hold` | A | 0/0/10 | −1.165 | 38.6 | 3.3 | 163.2 | 100 % |
| `hold` | B | 0/0/10 | −1.130 | 48.7 | 2.6 | 176.4 | 100 % |
| `hold` | C | 0/0/10 | −1.000 | 24.0 | 0.0 | 0.0 | 0 % |
| `random` | A | 0/0/10 | −1.270 | 29.3 | 5.4 | 118.8 | 100 % |
| `random` | B | 0/0/10 | −1.190 | 32.6 | 3.8 | 97.2 | 100 % |
| `random` | C | 0/0/10 | −1.115 | 25.4 | 2.3 | 68.4 | 60 % |

Политики `hold`/`random` — референс для проверки харнесса, не RL-базлайн;
скриптовый противник закономерно побеждает. Новые файлы CP3:
`environment/rewards.py`, `environment/evaluation.py`, `evaluate.py`,
`tests/test_rewards.py`, `tests/test_evaluation.py`,
`docs/phase2_cp3_report.md`. Изменены: `environment/gym_env.py`, README и
документация. Симуляция и ИИ не менялись.

## Сравнение после CP5

Дата: 2026-12-29. Реализована задача L-09: `World.reset(seed)` пересоздаёт
карту через фабрику (`World.set_map_factory`, `_build_map` в
`simulation/scenarios.py`). Для C каждый seed даёт новую процедурную карту
(стартовые площадки очищаются, спавны соединены); A/B/symmetric —
детерминированные раскладки. Подробности — `docs/phase2_cp5_report.md`.

| Показатель | После CP3 | После CP5 |
|---|---|---|
| Быстрые тесты | 317 passed | **327 passed** (317 + 10 CP5) |
| Медленные тесты | 7 passed | **7 passed** |
| `compileall` | OK | OK |
| Баланс A (син/крас/ничья) | 19/26/5 (31.1) | 19/26/5 (31.1) |
| Баланс B | 27/22/1 (23.4) | 27/22/1 (23.4) |
| Баланс C | 25/24/1 (28.6) | 25/24/1 (28.6) |
| Расхождения при перестановке сторон | 0 | 0 |
| Карта в `reset(seed)` | фиксировалась при создании среды | C — новая процедурная по seed; A/B/symmetric — та же детерминированная; изменения местности откатываются |
| `World` без фабрики карты | карта сохранялась | без изменений (обратная совместимость) |
| `World.__init__` / `Action` / прочие сигнатуры | — | без изменений |
| Зависимости | без изменений | без изменений |

Влияние на CP3-харнесс: A/B без изменений; для C разные seed теперь дают
разные карты. `evaluate.py --policy hold --seeds 10`: C — 5/0/5
(5 truncated), средняя награда 0.000, средний тик 173.0; `random`: C — 0/0/10,
−1.195, 29.6 тика, contact rate 80 %. Подробности — `docs/phase2_cp5_report.md`.
Новый файл CP5: `tests/test_map_reset.py`, `docs/phase2_cp5_report.md`;
изменены `simulation/world.py`, `simulation/scenarios.py`,
`environment/evaluation.py` (docstring), документация и README.

## Сравнение после CP6

Дата: 2026-12-29. Реализованы L-04 и L-05 по решениям пользователя:
Observation v2 (352 = 57 + 7×7×6 + 1) с версионированием и
`ContactSlotTable` (стабильные слоты контактов 0..3 на эпизод). Подробности —
`docs/phase2_cp6_report.md`.

| Показатель | После CP5 | После CP6 |
|---|---|---|
| Быстрые тесты | 327 passed | **350 passed** (327 + 23 CP6) |
| Медленные тесты | 7 passed | **7 passed** |
| `compileall` | OK | OK |
| Баланс A (син/крас/ничья) | 19/26/5 (31.1) | 19/26/5 (31.1) |
| Баланс B | 27/22/1 (23.4) | 27/22/1 (23.4) |
| Баланс C | 25/24/1 (28.6) | 25/24/1 (28.6) |
| Расхождения при перестановке сторон | 0 | 0 |
| Наблюдение v1 | 57 признаков | без изменений; `observe(view)` и `observation_size()` по умолчанию v1 |
| Наблюдение v2 | нет | 352 = 57 + окно 7×7×6 + дедлайн; по умолчанию в `TacticalEnv` |
| `observation_space` среды | `Box(-1,1,(57,), float32)` | `Box(-1,1,(352,), float32)` (v2); v1 доступен через `observation_version=1` |
| `max_ticks` в наблюдении | не было | `SquadView.max_ticks` = фактический `World.max_ticks` (учитывает override) |
| Слоты контактов | по дистанции (`visible_contacts()[:4]`) | `ContactSlotTable`: стабильные 0..3, освобождение при `age > contact_memory`, FIFO-ожидание |
| Gymnasium `check_env` | OK | OK для v1 и v2 |
| Зависимости | без изменений | без изменений |

Новые файлы CP6: `environment/contact_slots.py`,
`tests/test_observation_v2.py`, `tests/test_contact_slots.py`,
`docs/phase2_cp6_report.md`. Изменены: `environment/observations.py`,
`environment/action_space.py`, `environment/gym_env.py`,
`simulation/view.py`, `simulation/world.py` (передача `max_ticks`),
`tests/test_gym_env.py`, `tests/test_no_leakage.py`,
`tests/test_map_reset.py`, `tests/test_action_space.py`, документация и README.
Боевая механика не менялась; метрики `evaluate.py` для `hold`/`random` и
зеркальный баланс не затронуты (награды и маски не изменились).

## Сравнение после CP7

Дата: 2026-12-29. Реализованы `requirements-rl.txt` (CPU-only PyTorch 2.16.0,
SB3 2.9.2, sb3-contrib 2.9.2), `environment/training_env.py`
(`SeedStreamWrapper`), `train.py` (`MaskablePPO`), `evaluate_ppo.py`
(сравнение со `ScriptedActionSource` для `blue-1`/`red-1`), а также
оптимизация `simulation/map.py`/`pathfinding.py` без изменения результатов.
Подробности — `docs/phase2_cp7_report.md`.

| Показатель | После CP6 | После CP7 |
|---|---|---|
| Тесты (всего) | 350 (343 быстрых + 7 медленных) | **366 (359 быстрых + 7 медленных)** |
| `compileall` | OK | OK |
| Баланс A (син/крас/ничья) | 19/26/5 (31.1) | 19/26/5 (31.1) |
| Баланс B | 27/22/1 (23.4) | 27/22/1 (23.4) |
| Баланс C | 25/24/1 (28.6) | 25/24/1 (28.6) |
| Расхождения при перестановке сторон | 0 | 0 |
| RL-зависимости | нет | `requirements-rl.txt`: torch 2.16.0+cpu, SB3 2.9.2, sb3-contrib 2.9.2 |
| Пространство действий | `Discrete(5008)` | без изменений |
| Боевая механика | — | без изменений |
| `find_path` / сброс карты C | базовые | кэши `passable_mask`/`move_cost_mask`, целочисленный A*, ранний выход BFS; `find_path` ×50: 0.328 → 0.116 с; эквивалентность — 18 498 проверок `tester`, 0 расхождений |
| Seed-поток обучения | — | `SeedStreamWrapper`: seed из `[1_000_000, 2**31−1]`, C — новая карта каждый эпизод; CP5 не изменён |
| Smoke 50k (C, seed 42) | — | 50 176 шагов, 5 140 эпизодов, 293 с, 170.6 шаг/с; вырожденная политика (`MOVE_TO` 100 %, огонь 0 %) |
| Main 200k (C, seed 42) | — | 200 192 шага, 12 034 эпизода, 964.6 с, 207.3 шаг/с, 20 чекпоинтов; 0 % побед на A/B/C, `FIRE_AT` 0 %, потери противника 0 |

> Примечание к счёту тестов: `pytest -q` по умолчанию включает 7 медленных
> тестов; в таблицах CP2–CP6 рубрика «быстрые» фактически содержала полный
> прогон (`350` на CP6 = 343 быстрых + 7 медленных). Актуально на CP7:
> **366 тестов = 359 быстрых + 7 медленных**.

Первый результат MaskablePPO на текущем `Discrete(5008)` и награде CP3 —
**отрицательный по боевой эффективности** (политика не открывает огонь,
коллапсирует в избегание боя); это зафиксировано как экспериментальное
основание для следующей итерации reward/обучения, без изменения пространства
действий и боевой механики. Новые файлы CP7: `environment/training_env.py`,
`train.py`, `evaluate_ppo.py`, `requirements-rl.txt`,
`tests/test_training_env.py`, `tests/test_rl_training.py`,
`docs/phase2_cp7_report.md`. Изменены: `.gitignore`,
`environment/gym_env.py` (`step_action`, `_run_frame`),
`environment/evaluation.py` (`evaluate_source_policy`), `simulation/map.py`,
`simulation/pathfinding.py`, документация и README.

## Сравнение после CP8

Дата: 2026-12-29. CP8 исследовал reward design и семантику завершения
эпизода; диагностика — `docs/phase2_cp8_diagnostics.md`, итоги, таблицы
экспериментов и аудит — `docs/phase2_cp8_report.md`.

| Показатель | После CP7 | После CP8 |
|---|---|---|
| Тесты (всего) | 366 (359 быстрых + 7 медленных) | **421 (414 быстрых + 7 медленных)** |
| `compileall` | OK | OK |
| Баланс A (син/крас/ничья) | 19/26/5 (31.1) | 19/26/5 (31.1) |
| Баланс B | 27/22/1 (23.4) | 27/22/1 (23.4) |
| Баланс C | 25/24/1 (28.6) | 25/24/1 (28.6) |
| Расхождения при перестановке сторон | 0 | 0 |
| `truncated` в награде | `terminal` ±1 по `_compare_forces` + bootstrap SB3 | `terminal` = 0 (только промежуточные компоненты), bootstrap SB3 |
| W/D/L в метриках | `truncated` входил в W/D/L по compare-forces | W/D/L/T: `T` отдельно, `W+D+L+T = episodes` |
| CP7 smoke (переоценка) | 15 «побед» (все truncated), средняя награда −0.654 (со старым +1) | `0/0/45/15`, средняя награда −0.904 (CP8-A) |
| CP7 main (переоценка) | 0 «побед», `0/0/56/4`, награда −1.113 | то же `0/0/56/4` (4 T), награда −1.113 |
| Награда | `casualty_weight=0.05`, терминал ±1, hold/time 0 | + раздельные веса потерь, `ammo_cost`, `hold_progress_weight`, `objective_progress_weight`, `time_penalty`; пресеты `cp8_a`…`cp8_d` |
| Пространство действий / боевая механика / observation v2 / карты | без изменений | **без изменений** |
| CP8 50k (A/B/C/D/E1–E4) | — | 0 побед, 0 огня, 0 потерь противнику, 0 БК во всех 8 запусках (W/D/L/T `0/0/45/15`, у E4 `0/0/50/10`); scripted 27 W/4 D/27 L/2 T |
| CP8-C 200k (seed 42) | — | 200 192 шага, 11 508 эпизодов, 959.6 с, 208.4 шаг/с; W/D/L/T `0/0/30/30`, 0 огня/урона; `MOVE_TO` 100 %, повтор 100 % |
| CP8-E2 200k (`ent_coef=0.03`) | — | 200 192 шага, 15 774 эпизода, 1211.7 с, 165.1 шаг/с; W/D/L/T `0/0/35/25`, 0 огня/урона; `H_end` 6.03 |
| Scripted baseline (60 эп.) | 27 W/4 D/27 L/2 T, `FIRE_AT` 28.3 % | те же 27/4/27/2, `FIRE_AT` 28.3 % (494 шага), 3.1 потерь противнику, 124 БК/эп |

Новые файлы CP8: `environment/termination.py`, `tests/test_cp8_rewards.py`,
`docs/phase2_cp8_diagnostics.md`, `docs/phase2_cp8_report.md`. Изменены:
`environment/rewards.py`, `environment/gym_env.py`,
`environment/evaluation.py`, `environment/action_space.py`
(`action_kind_from_index`), `train.py`, `evaluate_ppo.py`, тесты старой
семантики truncated/breakdown, документация и README. Артефакты обучения CP8
(`models/cp8/`, `logs/cp8/`) не коммитятся; CP7-артефакты не перезаписывались.

Вывод CP8: исправление truncated и новые компоненты награды повысили
корректность и наблюдаемость, но **не дали роста тактической эффективности
PPO** (0 побед/0 огня/0 урона во всех 10 запусках; 0/60 против 27/60 у
scripted). Подтверждённые механизмы (truncated-эксплойт CP7; коллапс в одно
действие при `ent_coef=0` в A–D 50k и C 200k, в E4/E2 200k — 3/7 действий,
тоже без огня/побед; нейтральный таймаут как локальный оптимум) и гипотеза
исследовательского барьера `FIRE_AT` в `Discrete(5008)` — в отчёте CP8;
следующий шаг — отдельный этап по представлению политики/действий и
исследованию, а не только reward design.
