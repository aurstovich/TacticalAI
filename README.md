# Tactical AI — Phase 1 + Phase 2 (CP2–CP8)

Двумерная тактическая симуляция боя «отделение против отделения» на сетке 50×50.
Проект — фундамент для обучения с подкреплением (Gymnasium + PPO), поэтому
главное требование к коду — **воспроизводимость, отсутствие утечки информации
о противнике и чёткое разделение слоёв**. Обучение PPO (`MaskablePPO`, CPU-only
PyTorch/SB3) реализовано в CP7 (см. «Обучение PPO и оценка (CP7)» и
`docs\phase2_cp7_report.md`); CP8 исследовал reward design и семантику
завершения эпизода (см. «CP8 — reward design и семантика завершения»,
`docs\phase2_cp8_diagnostics.md`, `docs\phase2_cp8_report.md`).

> **Статус.** Реализованы Phase 1 + CP1 + CP4 + CP2 + CP3 + CP5 + CP6 + CP7 + CP8:
> плоское пространство действий `Discrete(5008)`, маска, механика изготовок,
> Gymnasium-среда `TacticalEnv` с frame-skip и early break, `ActionSource`,
> награды (`RewardConfig`/`RewardModel`), метрики и харнесс с CLI
> `evaluate.py`, пересоздание процедурной карты в `World.reset(seed)`,
> Observation v2 (352 = 57 + окно 7×7×6 + дедлайн), `ContactSlotTable`,
> обучение `MaskablePPO` (`train.py`, seed-поток `SeedStreamWrapper`) и оценка
> `evaluate_ppo.py` против `ScriptedActionSource` для `blue-1` и `red-1`;
> CP8: исправленная семантика `terminated/truncated` (W/D/L/T), расширенная
> награда и пресеты `cp8_a`…`cp8_d`, `ent_coef`, метрики действий/повторов/БК,
> диагностика CP7 и серия экспериментов A–E.
> **421 тест (414 быстрых + 7 медленных)**; зеркальный баланс 50 seed:
> A 19/26/5 (тик 31.1), B 27/22/1 (23.4), C 25/24/1 (28.6), 0 расхождений.
> Отчёты: `docs\phase2_cp4_report.md`, `docs\phase2_cp2_report.md`,
> `docs\phase2_cp3_report.md`, `docs\phase2_cp5_report.md`,
> `docs\phase2_cp6_report.md`, `docs\phase2_cp7_report.md`,
> `docs\phase2_cp8_report.md`.
> **Результат CP7/CP8:** PPO (50k/200k) пока не выигрывает ни одного эпизода
> A/B/C на обеих сторонах (0 огня/потерь противнику); исправление truncated
> убрало фиктивные победы, но reward design сам по себе не решил проблему
> исследования `FIRE_AT` — см. выводы CP8 и рекомендации для следующего этапа.

---

## Что реализовано

- Карта 50×50, шесть типов местности (открытая, лес, здание, дорога,
  препятствие, укрытие), процедурная генерация по seed.
- Отделения по 8–12 бойцов. Управление на уровне отделения, но состояние
  ведётся по каждому бойцу (`ACTIVE` / `WOUNDED` / `KILLED`), численность
  может меняться по ходу боя.
- Система обнаружения: истинное состояние мира отдельно от знаний отделения,
  **нулевая утечка** данных о противнике в наблюдение.
- Абстрактный бой: мораль, усталость, боеприпасы, укрытия, контролируемый ГСЧ.
- Три сценария (A/B/C), headless-режим, визуализация на pygame с HUD.
- Скриптовый командир (`ScriptedCommander`) и диспетчер решений (`Director`).
- CP4: пространство действий `Discrete(5008)` с кодеком и маской
  (`environment/action_space.py`), три изготовки с ценой по скорости и скрытности.
- CP2: Gymnasium-среда `TacticalEnv` (`environment/gym_env.py`): `reset`,
  `step`, `action_masks`, frame-skip до `decision_interval` тиков, early break;
  скриптовый противник по умолчанию и `ActionSource` (`environment/action_source.py`).
- CP3: система наград `RewardConfig`/`RewardModel` (`environment/rewards.py`),
  метрики и оценочный харнесс (`environment/evaluation.py`), CLI `evaluate.py`
  для оценки `hold`/`random` политик с выводом сводки и JSON.
- CP5: `World.reset(seed)` пересоздаёт карту по seed — для C новую
  процедурную (`GameMap.random` + очистка спавнов + `ensure_connected`), для
  A/B/symmetric прежнюю детерминированную; `TacticalEnv.reset(seed)` обновляет
  кэш проходимости и маску.
- CP6: Observation v2 (`environment/observations.py`) — 352 признака
  (57 старых + локальное окно 7×7×6 + остаток времени эпизода), v1 (57)
  сохранён в `observe(view)`; `ContactSlotTable`
  (`environment/contact_slots.py`) — стабильные слоты контактов 0..3 на
  эпизод с FIFO-очередью ожидания; `TacticalEnv` по умолчанию использует v2.
- CP7: `train.py` (`MaskablePPO`, seed-поток `SeedStreamWrapper`), `evaluate_ppo.py`
  (W/D/L, награда, потери, БК, `rejected_actions`, `path_not_found`, early break;
  PPO против `ScriptedActionSource` на A/B/C для `blue-1`/`red-1`), оптимизация
  `find_path`/`map.py` без изменения результатов.
- CP8: `environment/termination.py` (причины завершения); `RewardConfig` с
  раздельными весами потерь, стоимостью БК, удержанием, potential-based
  продвижением к цели и штрафом за время; пресеты `cp8_a`…`cp8_d`;
  `--reward-preset`/`--ent-coef` в `train.py`; W/D/L/T в метриках (truncated
  не победа/поражение и не получает терминальной награды, PPO bootstrap-ит
  последнее наблюдение); доли действий, повторы, достижение цели,
  эффективность БК, компоненты награды.

---

## Требования

- Python 3.13 (проверено на 3.13.1).
- Базовые зависимости: `numpy`, `pygame`, `pytest`, `gymnasium==1.4.0`
  (см. `requirements.txt`).
- Для обучения RL (CP7/CP8) — отдельный файл `requirements-rl.txt`:
  `torch==2.16.0+cpu`, `stable-baselines3==2.9.2`, `sb3-contrib==2.9.2`
  (совместимость проверена с Python 3.13.1, Gymnasium 1.4.0, NumPy 2.5.5).
  Основной `requirements.txt` ими не перегружается.

```powershell
cd E:\dev\TacticalAI
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# для CP7/CP8 (обучение PPO):
.\.venv\Scripts\python.exe -m pip install -r requirements-rl.txt
```

---

## Запуск

Все команды выполняются из каталога `E:\dev\TacticalAI`.

```powershell
# Оконная визуализация
.\.venv\Scripts\python.exe main.py --scenario A --seed 42
.\.venv\Scripts\python.exe main.py --scenario C --seed 7 --speed 2

# Без окна: итог боя, потери, остаток сил и БК
.\.venv\Scripts\python.exe main.py --headless --scenario C --seed 7
.\.venv\Scripts\python.exe main.py --headless --scenario A --seed 5 --verbose

# Серия зеркальных прогонов: баланс сторон и проверка симметрии
.\.venv\Scripts\python.exe main.py --mirror --seeds 50
.\.venv\Scripts\python.exe main.py --mirror --seeds 100 --scenario symmetric

# Список сценариев
.\.venv\Scripts\python.exe main.py --list-scenarios

# Оценка политик на TacticalEnv (CP3): сводка метрик + JSON
.\.venv\Scripts\python.exe evaluate.py --policy hold --seeds 10
.\.venv\Scripts\python.exe evaluate.py --policy random --seeds 10 --json report.json

# Обучение MaskablePPO (CP7): smoke 50k и основной прогон 200k–500k шагов
.\.venv\Scripts\python.exe train.py --timesteps 50000 --scenario C --seed 42 --run-name smoke_50000
.\.venv\Scripts\python.exe train.py --timesteps 200000 --scenario C --seed 42 --run-name main_200000

# Оценка модели на A/B/C (seed 1..10) для blue-1 и red-1 + сравнение со ScriptedActionSource
.\.venv\Scripts\python.exe evaluate_ppo.py --model models/main_200000/final_model.zip --json logs/eval_main_200000.json

# CP8: пресеты награды и entropy coefficient (пример; см. отчёт CP8)
.\.venv\Scripts\python.exe train.py --timesteps 50000 --scenario C --seed 42 --run-name cp8_c --reward-preset cp8_c --models-dir models\cp8 --logs-dir logs\cp8
.\.venv\Scripts\python.exe train.py --timesteps 50000 --scenario C --seed 42 --run-name cp8_e2 --reward-preset cp8_c --ent-coef 0.03 --models-dir models\cp8 --logs-dir logs\cp8
.\.venv\Scripts\python.exe evaluate_ppo.py --model models\cp8\cp8_c\final_model.zip --scenarios A B C --seeds 10 --reward-preset cp8_c --json logs\cp8\eval_cp8_c.json
```

Артефакты обучения: `models/<run_name>/final_model.zip`,
`models/<run_name>/checkpoints/*.zip`, `logs/<run_name>/` (`monitor.csv`,
`metrics.json`, `training_summary.json`, `seed_history.json`). Каталоги `models/`
и `logs/` в `.gitignore`.

Кириллица в консоли Windows: если вывод выглядит «кракозябрами», задайте
`$env:PYTHONIOENCODING="utf-8"` и запускайте с `-X utf8`.

### Управление в окне

| Клавиша | Действие |
|---|---|
| `Space` | пауза / продолжить |
| `R` | перезапустить сценарий |
| `1` / `2` / `3` | скорость ×1 / ×2 / ×4 |
| `N` | следующий сценарий (A → B → C) |
| `T` | следующий seed |
| `Esc` | выход |

---

## Сценарии

| ID | Название | Условие победы |
|---|---|---|
| `A` | Открытая местность | уничтожение или полный отход противника |
| `B` | Укрытия | удержание центральной точки **или** уничтожение/отход |
| `C` | Смешанная местность | удержание центральной точки **или** уничтожение/отход |
| `symmetric` | Симметричная открытая карта | уничтожение (для зеркальных прогонов) |

Точка считается **удержанной**, если сторона присутствует в её радиусе
(`hold_radius`) и имеет там больше бойцов, чем противник; при равенстве
присутствия точка оспорена и не засчитывается никому. Прогресс удержания
сбрасывается, как только контроль теряется. Для победы нужно удержание
`hold_ticks` тиков подряд.

---

## Архитектура

Три уровня управления — приказ → решение → действие:

```
Приказ (simulation/orders.py)
   │  что сделать: занять точку, удерживать, отойти, наблюдать, поддержать
   ▼
Решение (ai/base.py, ai/scripted.py)
   │  как выполнить: выдвижение, огневой бой, укрытие, подавление, отход…
   ▼
Действие (simulation/actions.py)
   │  что именно делает симуляция: MOVE_TO, FIRE_AT, HOLD, SET_POSTURE, WITHDRAW_TO
   ▼
World.step (simulation/world.py)
```

Симуляция понимает **только действия**. Политика не знает о картах, сценариях
и seed — она получает неизменяемый `SquadView` и приказ.

### Структура каталогов

```
E:\dev\TacticalAI
├── main.py                     CLI: GUI, headless, mirror, список сценариев
├── runner.py                   сборка сценария + прогон без графики
├── evaluate.py                 CLI оценки политик на TacticalEnv (CP3)
├── train.py                    обучение MaskablePPO на TacticalEnv (CP7)
├── evaluate_ppo.py             оценка PPO vs ScriptedActionSource, обе стороны (CP7)
├── requirements-rl.txt         RL-зависимости: torch-cpu, SB3, sb3-contrib (CP7)
├── configs\default.json        все параметры баланса и механики
├── simulation\                 «физика» мира, не знает про ИИ и графику
│   ├── terrain.py              типы местности и их свойства
│   ├── config.py               SimConfig (загрузка/валидация JSON)
│   ├── map.py                  GameMap: сетка, проходимость, ASCII
│   ├── pathfinding.py          A* по 8 направлениям, octile-эвристика
│   ├── actions.py              Action, ActionType, Posture, валидация
│   ├── orders.py               Order, OrderKind (уровень 1)
│   ├── detection.py            суперпокрытие лучей, LOS, контакты
│   ├── units.py                Soldier, Squad, потери, строй
│   ├── view.py                 неизменяемый SquadView / ContactView
│   ├── combat.py               обмен огнём, мораль, усталость, БК
│   ├── world.py                шаг симуляции, исход, приказы
│   └── scenarios.py            сборка сценариев A/B/C/symmetric
├── environment\                мост к будущему RL
│   ├── actions.py              Decision → Action, легаси-кодировка (10 004)
│   ├── action_space.py         Discrete(5008): кодек, маска, проходимость (CP4)
│   ├── contact_slots.py        ContactSlotTable: стабильные слоты контактов 0..3 (CP6)
│   ├── action_source.py        ActionSource: ScriptedActionSource, ModelActionSource (CP2)
│   ├── gym_env.py              TacticalEnv: Gymnasium-среда, frame-skip, early break (CP2)
│   ├── training_env.py         SeedStreamWrapper: воспроизводимый поток seed обучения (CP7)
│   ├── termination.py          NATURAL/TIME_LIMIT/ABORTED: причины завершения эпизода (CP8)
│   ├── rewards.py              RewardConfig, RewardModel, RewardBreakdown, пресеты CP8 (CP3/CP8)
│   ├── evaluation.py           метрики и оценочный харнесс TacticalEnv (CP3/CP8: W/D/L/T, действия)
│   └── observations.py         observe(view) → np.ndarray
├── ai\                         тактический уровень
│   ├── base.py                 CommanderPolicy, Decision, DecisionKind
│   ├── scripted.py             конечный автомат с гистерезисом
│   └── director.py             расписание решений, немедленный пересмотр
├── visualization\              pygame
│   ├── renderer.py             карта, отделения, туман, HUD
│   └── interface.py            цикл окна, ввод, тайминг
├── docs\                       аудиты, baseline, проектные документы, отчёты CP2–CP8
└── tests\                      421 тест: 414 быстрых + 7 медленных
```

### Порядок одного тика (`World.step`)

1. Обнаружение: обновление контактов и старение старых.
2. Действия: применяются после обнаружения, поэтому `Director` реагирует на
   контакты текущего тика, а не следующего.
3. Движение по маршрутам A*.
4. Сбор пар «стрелок → цель» по явным `FIRE_AT`.
5. Одновременный расчёт потерь (по состоянию на начало тика), мораль,
   усталость, состояния.
6. Отход отступивших, проверка прогресса удержания и исхода.

---

## Ключевые API

```python
from ai.director import Director, default_policies
from environment.action_space import action_mask, decode_index, encode_index
from environment.observations import observe
from runner import run_scenario
from simulation.scenarios import build_scenario

# Полный прогон без графики
world, director, result = run_scenario("A", seed=42)
print(result.outcome.label, result.tick)

# Пошаговое управление
world = build_scenario("B", seed=1)
director = Director(world, default_policies(world))
step = director.tick()

# Наблюдение отделения — только то, что оно знает само
view = world.view_for("blue-1")
vector_v1 = observe(view)             # v1: shape (57,), dtype float32 (совместимость)
vector_v2 = observe(view, version=2)  # v2: shape (352,) — 57 + окно 7x7x6 + дедлайн

# Пространство действий CP4: маска и кодирование индексов
mask = action_mask(view)            # shape (5008,), dtype bool
action = decode_index(1, view)      # Action.move_to((0.0, 0.0))
assert encode_index(action, view) == 1
```

**v1 (57)**: позиция (2), местность под собой (6), свои показатели (4), приказ
one-hot + наличие (6), состояние (4), изготовка (3), вектор до цели (3),
прогресс удержания (1), контакты (4 слота × 7 полей = 28).

**v2 (352, CP6)**: те же 57 признаков + локальное окно 7×7×6 (`TerrainType`
one-hot, 294) + остаток времени эпизода (1). Позиции противника попадают в
вектор **только** как контакты (порядок слотов задаёт `ContactSlotTable`).

---

## Пространство действий и изготовки (CP4)

`environment/action_space.py` — плоское `Discrete(5008)` для карты 50×50
(`S(N, K) = 2·N² + 1 + |Posture| + K`, K = 4):

| Индексы | Действие | Параметр |
|---|---|---|
| `0` | `HOLD` | — |
| `1..2500` | `MOVE_TO` | клетка `(x, y)`, `cell = y·N + x` |
| `2501..2503` | `SET_POSTURE` | `MOVING` / `DEFENSIVE` / `PRONE` |
| `2504..5003` | `WITHDRAW_TO` | клетка `(x, y)` |
| `5004..5007` | `FIRE_AT` | слот контакта `0..3` |

- `decode_index(index, view)` → `Action`, `encode_index(action, view)` →
  канонический индекс; у `HOLD` и `SET_POSTURE` нет координат, дубликатов нет.
- `action_mask(view, passable=None)` → булев массив длины 5008: `HOLD` и три
  изготовки валидны всегда; `MOVE_TO`/`WITHDRAW_TO` — только проходимые клетки;
  `FIRE_AT` — видимый контакт в пределах `engage_range`. Порядок слотов
  совпадает с контактным блоком `observe(view)`.
- `passable_cells(view)` → булева сетка `(N, N)` из `SquadView.grid`.
- Легаси-кодировщик `environment/actions.py` (`discrete_size(50) == 10004`)
  сохранён без изменений.

Изготовки (`SimConfig`, `configs/default.json`):

| Изготовка | Скорость | Скрытность | Защита (`defense_bonus`) |
|---|---:|---:|---:|
| `MOVING` | 1.00 | 0.00 | 0.0 |
| `DEFENSIVE` | 0.70 | 0.00 | 1.0 |
| `PRONE` | 0.25 | 0.30 | 0.7 |

Скорость умножается на множитель изготовки (`World._move_squads`), скрытность
цели уменьшает дальность обнаружения (`detection.detection_range(...,
target_posture=...)`): `PRONE` в открытом поле виден с 11.2 вместо 16.0 клеток.
`defense_bonus` не менялся. Коэффициенты — **рабочие предварительные
(экспериментальные)**; замеры и решение шлюза CP4.6 — в
`docs\phase2_cp4_report.md`.

---

## Gymnasium-среда (CP2)

```python
from environment.gym_env import TacticalEnv
from environment.action_source import ScriptedActionSource, ModelActionSource

env = TacticalEnv("A", seed=42)        # action_space: Discrete(5008), obs: (352,) float32 (v2)
obs, info = env.reset(seed=42)
mask = env.action_masks()              # (5008,) bool — для MaskablePPO
obs, reward, terminated, truncated, info = env.step(0)

# v1-наблюдение (57) при необходимости:
env_v1 = TacticalEnv("A", seed=42, observation_version=1)
```

- Один шаг среды = один цикл решения: индекс декодируется `decode_index`, и
  `World.step` крутится до `frame_skip` тиков (по умолчанию
  `config.decision_interval = 5`, можно переопределить).
- В кадре `MOVE_TO`/`WITHDRAW_TO`/`HOLD`/`SET_POSTURE` отправляются один раз,
  `FIRE_AT` — каждый тик.
- Кадр досрочно завершается при новом контакте (`new_contact`), потере цели
  `FIRE_AT` (`target_lost`), отклонённом действии (`rejected_action`) или
  завершении эпизода (`done` / `truncated`). Причины — в `info["early_break"]`.
- `info`: `ticks`, `early_break`, `events`, `rejected_actions`, `decision_tick`,
  `outcome`, `reward_breakdown` (компоненты награды за кадр).
- Награда настраивается `RewardConfig` (по умолчанию как в CP2): потери
  `(Δ потерь противника − Δ своих потерь) × 0.05` по тикам плюс терминальная
  `+1.0 / 0.0 / −1.0` (победа / ничья / поражение) относительно стороны
  управляемого отделения; опционально штраф за время и вклад прогресса
  удержания точки.
- Противник по умолчанию управляется `ScriptedActionSource`; можно передать
  свои `opponent_sources` (или `{}` для бездействия). `Director` в цикле
  среды не используется.
- `reset(seed)` сбрасывает мир, состояние среды и пересоздаёт карту по seed
  (CP5): для C — новую процедурную, для A/B/symmetric — ту же
  детерминированную. Кэш проходимости и маска обновляются автоматически.
- Подробности — `docs\phase2_cp2_report.md`, `docs\phase2_cp5_report.md`.

---

## Наблюдение и слоты контактов (CP6)

```python
from environment.observations import observe, observation_size, observation_spec
from environment.contact_slots import ContactSlotTable

assert observation_size() == 57 and observation_size(2) == 352
v1 = observe(view)                 # по умолчанию v1 — 57 (совместимость)
v2 = observe(view, version=2)      # 352 = 57 + 294 (окно 7x7x6) + 1 (дедлайн)
spec = observation_spec(2)         # version=2, shape=(352,), layout, local_window
```

- **v2**: те же 57 признаков, затем локальное окно 7×7×6: клетки `dy` от −3 до
  +3 (внешний), `dx` от −3 до +3 (внутренний), каналы 0..5 (внутренний) в
  порядке `TerrainType`; центр — `round(position)`, зажатый в карту; клетки за
  границей — нули. Последний признак — `max(0, min(1, (max_ticks − tick) /
  max(max_ticks, 1)))`; `max_ticks` берётся из фактического лимита мира
  (учитывает `TacticalEnv(max_ticks=...)`). Окно строится только из
  `view.grid`, утечки состояния противника нет.
- `ContactSlotTable` (`env.contact_slots`): слоты 0..3 на эпизод; слот
  закрепляется за `squad_id` и не зависит от дистанции; освобождается только
  при `age > contact_memory`; новые контакты занимают свободные слоты в
  порядке `squad_id`, при заполнении встают в FIFO-очередь ожидания
  (`waiting`), которая занимает освободившиеся слоты (наименьший индекс).
  Один порядок слотов используется в `observe`, `action_mask`, `decode_index`,
  `encode_index`; без явного `contact_slots` эти функции сохраняют
  легаси-порядок по дистанции.
- Ожидающие контакты (сверх 4 слотов) не отображаются в контактном блоке и
  недоступны для `FIRE_AT`, пока не получат слот.
- `TacticalEnv(..., observation_version=2)` — по умолчанию; `observation_space`
  и `env.observation_spec` соответствуют версии. `TacticalEnv(..., world=...)`
  позволяет передать мультиотрядный/кастомный `World`.
- Подробности — `docs\phase2_cp6_report.md`.

---

## Обучение PPO и оценка (CP7)

```powershell
# RL-зависимости (CPU-only; отдельно от requirements.txt)
.\.venv\Scripts\python.exe -m pip install -r requirements-rl.txt

# smoke 50k и основной прогон (200k–500k) на сценарии C
.\.venv\Scripts\python.exe train.py --timesteps 50000 --scenario C --seed 42 --run-name smoke_50000
.\.venv\Scripts\python.exe train.py --timesteps 200000 --scenario C --seed 42 --run-name main_200000

# оценка на A/B/C, seed 1..10, обе стороны, сравнение со ScriptedActionSource
.\.venv\Scripts\python.exe evaluate_ppo.py --model models/main_200000/final_model.zip --json logs/eval_main_200000.json
```

- `train.py` обучает `MaskablePPO` (`sb3-contrib`, `MlpPolicy`, `net_arch`
  pi/vf `[128,128]`, `n_steps=512`, `batch_size=256`, `n_epochs=4`,
  `learning_rate=3e-4`, `gamma=0.99`, `gae_lambda=0.95`, CPU, 1 поток) на
  `TacticalEnv` (`observation_version=2`, `frame_skip=5`, `Discrete(5008)`).
  Артефакты: `models/<run_name>/final_model.zip`,
  `models/<run_name>/checkpoints/checkpoint_*_steps.zip`,
  `logs/<run_name>/{monitor.csv,metrics.json,training_summary.json,seed_history.json}`.
- **Seed-поток обучения** (`environment/training_env.py`,
  `SeedStreamWrapper`): каждый `reset()` в обучении (включая автоматические
  сбросы SB3) берёт следующий seed из `np.random.default_rng(seed_обучения)` в
  диапазоне `[1_000_000, 2**31−1]`, поэтому на сценарии C каждый эпизод
  получает новую процедурную карту. Семантика CP5 не меняется:
  `TacticalEnv.reset(None)` / `World.reset(None)` по-прежнему сохраняют текущий
  seed и карту. Seed из этого диапазона не пересекаются с seed оценки (1..N <
  1_000_000).
- `TacticalEnv.step_action(Action)` (CP7) позволяет исполнять явные `Action`
  (путь `ScriptedActionSource`) в том же кадровом цикле/награде/early break.
  `evaluate_source_policy` (`environment/evaluation.py`) использует его для
  честного сравнения скрипта и модели на одних seed.
- `evaluate_ppo.py`: оценка `maskable_ppo` и `scripted` на A/B/C на
  непересекающихся seed 1..N для `blue-1` и `red-1`; метрики — W/D/L, win
  rate, средняя награда, тики, свои/чужие потери, расход БК, `rejected_actions`,
  `path_not_found`, `early_break`, `contact_rate`; вывод таблицей и/или JSON.
- **Первый результат (2026-12-29):** smoke 50 000 шагов — 50 176 шагов,
  5 140 эпизодов, 293 с (170.6 шаг/с); основной `main_200000` — 200 192 шага,
  12 034 эпизода, 964.6 с (207.3 шаг/с), 20 чекпоинтов. На текущей награде
  CP3 политика не открывает огонь (`FIRE_AT` 0 %): smoke коллапсирует в одно
  `MOVE_TO` и «выигрывает» только через `truncated`; main распределяет шаги
  между `MOVE_TO` (68.5 %) и `WITHDRAW_TO` (31.5 %), но имеет **0 побед** на
  A/B/C для `blue-1` и `red-1` (потери противника 0, свой расход БК 0).
  Скриптовый baseline на тех же seed выигрывает 20–70 % и наносит потери.
  Это экспериментальное основание для следующей итерации награды/обучения,
  а не изменение пространства действий или боевой механики.
  **CP8:** переоценка этих же моделей под исправленной семантикой `truncated`
  даёт smoke `W/D/L/T = 0/0/45/15` (15 бывших «побед» — это T) и main
  `0/0/56/4`; результаты CP7 в `logs/` не перезаписывались, подробности —
  `docs\phase2_cp8_report.md`.
- `gymnasium.utils.env_checker.check_env` применим к `TacticalEnv` (v1 и v2 —
  проходит); `SeedStreamWrapper` в тренировочном режиме намеренно игнорирует
  `reset(seed)` ради потока разных карт, поэтому `check_env` к нему не
  применяется (с `honor_explicit_seed=True` — проходит).
- Результаты smoke/основного прогонов, сравнение и поведенческий анализ —
  в `docs\phase2_cp7_report.md`.

---

## CP8 — reward design и семантика завершения

Основание — диагностика CP7 (`docs\phase2_cp8_diagnostics.md`): в CP7
терминальная награда начислялась и при `truncated=True` по
`World._compare_forces()`, при этом SB3 ещё и bootstrap-ил V; метрики W/D/L
считали такие эпизоды победами/поражениями (15 фиктивных «побед» smoke,
+15 к сумме награды).

```powershell
# пресеты награды: cp8_a (база), cp8_b (бой/БК), cp8_c (+продвижение/удержание), cp8_d (+время)
.\.venv\Scripts\python.exe train.py --timesteps 50000 --scenario C --seed 42 --run-name c_50k --reward-preset cp8_c --models-dir models\cp8 --logs-dir logs\cp8
.\.venv\Scripts\python.exe train.py --timesteps 50000 --scenario C --seed 42 --run-name e2_ent003_50k --reward-preset cp8_c --ent-coef 0.03 --models-dir models\cp8 --logs-dir logs\cp8
.\.venv\Scripts\python.exe evaluate_ppo.py --model models\cp8\c_50k\final_model.zip --scenarios A B C --seeds 10 --reward-preset cp8_c --json logs\cp8\eval_c_50k.json
```

- **Семантика завершения:** `environment/termination.py` (`NATURAL`/
  `TIME_LIMIT`/`ABORTED`); `info["termination_reason"]`. При `truncated`
  терминальная награда не начисляется (только промежуточные компоненты),
  `World.outcome`/`_compare_forces()` остаются для Phase 1/GUI; bootstrap
  делает SB3 (`DummyVecEnv` → `TimeLimit.truncated` + `terminal_observation`
  → `gamma*V`). В метриках W/D/L/T: `T` отдельно, `wins+draws+losses+
  truncated == episodes`.
- **Награда (`environment/rewards.py`):** `RewardConfig` + `enemy_casualty_weight`,
  `own_casualty_weight`, `ammo_cost`, `objective_progress_weight`
  (potential-based shaping `gamma*phi(s')-phi(s)` к цели приказа/центра,
  `phi(terminal)=0`); `RewardBreakdown` + `ammo`, `objective_progress`.
  Нет награды за сам `FIRE_AT`: выстрел списывает БК, положительный компонент
  даёт только фактический вывод бойцов противника из строя (дельта за тик,
  без двойного начисления). Пресеты — `REWARD_PRESETS`.
- **Метрики CP8:** доли `FIRE_AT`/`MOVE_TO`/`WITHDRAW_TO`/`HOLD`/`SET_POSTURE`,
  частота повторов действий, достижение цели/`max_hold_progress`,
  эффективность БК, компоненты награды, `ent_coef`/`reward_preset` в
  `training_summary.json`; `evaluate_ppo.py` показывает `W/D/L/T` и доли
  действий (доступны `--reward-preset`, `--gamma`), а `train.py` —
  `--reward-preset` и `--ent-coef`.
- **Результаты CP8 (2026-12-29):** 50k-серия A/B/C/D и E (`ent_coef`
  0.01/0.03/0.10/0.30), а также 200k CP8-C и E2 (`ent_coef=0.03`) — **0
  побед, 0 огня, 0 потерь противнику, 0 БК**; scripted на тех же seed —
  27 W/4 D/27 L/2 T (45 % побед), `FIRE_AT` 28.3 % (по 494 шагам). CP8-C 200k выучил
  уходить в `truncated` (30/60, награда 0 вместо −1), но не воевать.
  Подтверждено: reward design и `ent_coef` сами по себе не решают проблему
  в текущем `Discrete(5008)`; гипотеза исследовательского барьера
  `FIRE_AT` (1–4 действия из ~5000, валидны только в контакте) —
  см. `docs\phase2_cp8_report.md`, раздел 10 (рекомендации: факторизованная
  политика, behavior-cloning warm-start, curriculum).
- **Не менялись:** боевая механика, `Discrete(5008)` и кодек/маска,
  observation v2 (352), генерация карт, обнаружение, seed-поток CP5–CP7.
  Старые результаты CP7 в `models/`/`logs/` не перезаписывались; CP7-модели
  переоценены под новой семантикой: smoke `0/0/45/15`, main `0/0/56/4`.

---

## Награды, метрики и оценка (CP3)

```python
from environment.gym_env import TacticalEnv
from environment.rewards import RewardConfig
from environment.evaluation import (
    evaluate_policy, format_report, make_random_policy,
)

cfg = RewardConfig(
    win_reward=1.0, loss_reward=-1.0,
    casualty_weight=0.05, hold_progress_weight=0.1, time_penalty=0.01,
)
env = TacticalEnv("A", seed=42, reward_config=cfg)

report = evaluate_policy(
    env, make_random_policy(seed=0), seeds=range(1, 11), policy_name="random"
)
print(format_report(report))
data = report.to_dict()          # сводка + episode_metrics, готово к json.dumps
```

- `RewardConfig` — веса награды: `win_reward`, `draw_reward`, `loss_reward`,
  `casualty_weight`, `hold_progress_weight`, `time_penalty` (CP3) и поля CP8:
  `enemy_casualty_weight`, `own_casualty_weight` (`None` → общий
  `casualty_weight`), `ammo_cost`, `objective_progress_weight`; готовые
  пресеты — `cp8_a`…`cp8_d` (`environment/rewards.py::REWARD_PRESETS`).
  Значения по умолчанию совпадают с формулой CP2; старый аргумент
  `casualty_weight=` поддерживается (одновременно с `reward_config` передавать
  нельзя).
- `info["reward_breakdown"]`: `total` (= `reward`), `casualties`, `ammo`,
  `hold_progress`, `objective_progress`, `time`, `terminal` (есть и в
  `reset` — нулевой). `terminal` начисляется только при естественном
  завершении (`terminated=True`); при `truncated=True` награды за исход нет,
  `info["termination_reason"]` = `"natural"`/`"time_limit"`/`None`.
- Харнесс: `evaluate_episode(env, policy, seed=..., policy_name=...)` →
  `EpisodeMetrics`; `evaluate_policy(env, policy, seeds=...)` →
  `EvaluationReport`: W/D/L/T (truncated — отдельная категория T, не W/D/L),
  win-rate, truncation rate, средняя награда (за шаг/тик) и её компоненты,
  шаги/тики, потери, расход БК, контакты, early break, отклонённые действия,
  «путь не найден», доли действий, повтор действия, достижение цели,
  эффективность БК. Политика — функция `(observation, action_mask) -> int`;
  модель PPO подключается обёрткой `model.predict(obs, action_masks=mask,
  deterministic=True)`.
- Встроенные референсные политики: `hold_policy`, `make_random_policy(seed)`.
- CLI `evaluate.py`: `--scenario`, `--policy {hold,random}`, `--seeds`,
  `--seed-start`, `--policy-seed`, `--frame-skip`, `--max-ticks`, `--json PATH`.
- Подробности и пример метрик — `docs\phase2_cp3_report.md`.

---

## Конфигурация

Все параметры — в `configs/default.json`. Важнейшие:

| Параметр | Значение | Смысл |
|---|---|---|
| `map_size` | 50 | сторона карты в клетках |
| `squad_size` | 10 | бойцов в отделении по умолчанию |
| `squad_speed` | 1.2 | клеток за тик |
| `vision_range` | 16.0 | базовая дальность обнаружения |
| `los_block_threshold` | 0.6 | порог перекрытия линии обзора |
| `engage_range` | 12.0 | дальность огня |
| `hold_radius` | 2.5 | радиус точки |
| `hold_ticks` | 8 | тиков удержания для победы |
| `max_ticks` | 300 | лимит длительности боя |

Изготовки (CP4): `posture_speed_moving` 1.0, `posture_speed_defensive` 0.7,
`posture_speed_prone` 0.25, `posture_concealment_defensive` 0.0,
`posture_concealment_prone` 0.3 — рабочие предварительные коэффициенты.

Свой файл: `--config путь\к\файлу.json`.

---

## Тесты

```powershell
.\.venv\Scripts\python.exe -m pytest -q              # 421 passed: 414 быстрых + 7 медленных
.\.venv\Scripts\python.exe -m pytest -q -m slow      # только 7 медленных (зеркальные серии)
.\.venv\Scripts\python.exe -m pytest -q -m "not slow" # только 414 быстрых
```

CLI-тесты сами задают UTF-8 дочернему процессу, поэтому зелёный прогон не
зависит от `PYTHONIOENCODING` в окружении.

Что покрыто: генерация карты и воспроизводимость по seed, A* и движение,
таблица обнаружения (здания и препятствия закрывают обзор, лес — частично,
диагонали и лучи по границам клеток), бой и мораль, сборка сценариев,
вектор наблюдения, **отсутствие утечки** (сигнатура `observe(view)`, ловушка
вместо `world.squads`, поведенческая проверка на скрытом противнике),
headless-импорт без pygame, зеркальная симметрия сторон, кодек `Discrete(5008)`
и маска (включая совпадение слотов с наблюдением), границы слоёв,
роли изготовок и PRONE-манёвр, среда CP2 (frame-skip, early break, `FIRE_AT`
каждый тик, воспроизводимость `reset`, награда, `ActionSource`), система
наград CP3 (`RewardConfig`/`RewardModel`/`reward_breakdown`), метрики и
харнесс оценки (включая CLI `evaluate.py` и JSON), пересоздание карты в
`World.reset(seed)` и обновление маски/наблюдения (CP5), Observation v2
(352 признака, окно 7×7×6, дедлайн) и `ContactSlotTable` (стабильные слоты,
FIFO-ожидание, единый порядок observe/mask/decode/encode) — CP6; обучение
MaskablePPO (`train.py`, seed-поток `SeedStreamWrapper`, оптимизация
`find_path`), оценка `evaluate_ppo.py` против `ScriptedActionSource` для обеих
сторон — CP7; семантика terminated/truncated и W/D/L/T, компоненты награды
(`ammo`, `objective_progress`, potential-based shaping, удержание, время),
пресеты `cp8_a`…`cp8_d`, `ent_coef`, доли действий/повторы/эффективность
БК — CP8 (55 тестов `test_cp8_rewards.py`).

Отдельно закреплены регрессии на найденные при разработке дефекты:
одинаковые приказы обеим сторонам, боеприпасы в оценке остатка силы,
незавершение боя после отхода стороны, недостижимость победы по точке,
молчаливое игнорирование огня вне дальности, «мёртвая блокировка» отделения
с контактом вне дальности.

---

## Баланс сторон (50 seed на сценарий)

| Сценарий | Победа синих | Победа красных | Ничья | Средний тик |
|---|---|---|---|---|
| A | 38% | 52% | 10% | 31.1 |
| B | 54% | 44% | 2% | 23.4 |
| C | 48% | 50% | 2% | 28.6 |

Перестановка ролей сторон (`swap_sides`) даёт зеркальный исход во всех
150 прогонах: расхождений 0. Это проверка отсутствия структурной асимметрии,
а не «красивого» баланса.

После CP4 (коэффициенты изготовок включены) зеркальные прогоны 50 seed дают:
A 19/26/5 (средний тик 31.1), B 27/22/1 (23.4), C 25/24/1 (28.6), 150 прогонов,
0 ошибок, 0 расхождений. Подробности и качественный анализ —
`docs\phase2_cp4_report.md`. CP2 (среда, frame-skip, `ActionSource`), CP3
(награды, метрики, харнесс), CP5 (пересоздание карты в `reset`) и CP6
(Observation v2 и слоты контактов) боевую механику не меняли: те же цифры,
0 расхождений — `docs\phase2_cp2_report.md`, `docs\phase2_cp3_report.md`,
`docs\phase2_cp5_report.md`, `docs\phase2_cp6_report.md`. После CP5 на C
разные seed в `evaluate.py` дают разные карты (в CP3 карта фиксировалась).

---

## Ограничения Phase 1

- Бой абстрактный: нет баллистики, отдельных видов оружия, зон поражения.
- Один боец не моделируется отдельно в бою — потери распределяются по отделению.
- Нет ручного управления мышью: командир только скриптовый.
- Нет обучения: `CommanderPolicy` — единственная точка замены на нейросеть.
- Обнаружение не учитывает шум, дым и радиосвязь между отделениями
  (`share_contacts` выключен).

---

## Куда двигаться дальше (Phase 2)

Документы Phase 2 лежат в `docs\`:

- `phase2_decisions.md` — проектные решения CP2–CP8 и их статусы после проверок;
- `phase2_action_design.md` — проектирование пространства действий `Discrete(5008)`;
- `phase2_integration_design.md` — интеграция нейросетевой политики и механика изготовок;
- `phase2_cp4_implementation_plan.md` — план реализации CP4 (выполнен);
- `phase2_cp4_report.md` — итоговый отчёт CP4: резервная копия, тесты, баланс, качественный анализ;
- `phase2_cp2_report.md` — итоговый отчёт CP2: `TacticalEnv`, `ActionSource`, frame-skip, награда, тесты;
- `phase2_cp3_report.md` — итоговый отчёт CP3: `RewardConfig`/`RewardModel`, метрики, харнесс, CLI;
- `phase2_cp5_report.md` — итоговый отчёт CP5: пересоздание карты в `World.reset`, тесты, метрики C;
- `phase2_cp6_report.md` — итоговый отчёт CP6: Observation v2 (352), `ContactSlotTable`, тесты, аудит;
- `phase2_cp7_report.md` — итоговый отчёт CP7: MaskablePPO, seed-поток, smoke/main, оценка, анализ поведения, аудит;
- `phase2_cp8_diagnostics.md` — CP8, этап A: диагностика CP7 (трассы, truncated-эксплойт, факты и гипотезы);
- `phase2_cp8_report.md` — итоговый отчёт CP8: семантика завершения, reward design, эксперименты A–E (50k/200k), аудит;
- `action_space_audit.md`, `observation_audit.md`, `performance_baseline.md`,
  `phase2_baseline.md` — аудиты и замеры baseline.

CP4 (кодек, маска, изготовки), CP2 (Gymnasium-среда, frame-skip, `ActionSource`),
CP3 (награды, метрики, оценочный харнесс), CP5 (пересоздание карты в
`World.reset(seed)`), CP6 (Observation v2 и слоты контактов), CP7
(MaskablePPO, seed-поток, оценка против `ScriptedActionSource`, поведенческий
анализ) и CP8 (семантика terminated/truncated, reward design, `ent_coef`,
эксперименты A–E 50k/200k) выполнены. Следующие шаги:

1. Отдельный CP9 по представлению политики/действий и исследованию:
   факторизованная/иерархическая политика (тип действия + параметры) в
   рамках контракта `action_masks()`/`Discrete(5008)`; behavior-cloning
   warm-start от `ScriptedCommander`/`ScriptedActionSource`; curriculum
   горизонта/сближения и приор исследования `FIRE_AT` (без награды за сам
   выстрел). Только после этого — повторная оценка reward design CP8-C/D.
2. Отдельно решить семантику таймаута: нейтральный 0 выгоднее поражения −1
   и порождает «стояние в углу» (CP8-C 200k — 30/60 T); варианты — curriculum
   по `max_ticks`, обязательная цель удержания/уничтожения, иная функция
   полезности таймаута (truncated не автопоражение).
3. Обмен контактами и шум обнаружения (отдельные задачи из ограничений Phase 1).
4. Self-play и мультиагентные расширения — после получения боеспособной политики.
