# CP2 — итоговый отчёт: Gymnasium-среда, ActionSource, frame-skip

Дата: 2026-12-29. Проект: `E:\dev\TacticalAI`.
Основание: `docs/phase2_decisions.md` (D-05–D-08, P-07–P-13, §4.3–4.6),
`docs/phase2_integration_design.md`.

## 1. Итог

CP2 выполнен:

- `environment/gym_env.py` — `TacticalEnv(gym.Env)`: `reset`, `step`,
  `action_masks`, frame-skip до `frame_skip` (по умолчанию
  `config.decision_interval = 5`), early break, скриптовый противник по
  умолчанию, награда и `info`.
- `environment/action_source.py` — `ActionSource`, `ScriptedActionSource`,
  `ModelActionSource` (общий интерфейс исполнения скрипта и модели на
  границе `Action`).
- `requirements.txt` — добавлен `gymnasium==1.4.0` (зависимости:
  `cloudpickle 3.1.3`, `farama-notifications 0.0.6`, `typing-extensions 4.16.0`).
- Новые тесты: `tests/test_gym_env.py` (30), `tests/test_action_source.py` (8);
  обновлён тест границ импортов в `tests/test_action_space.py` (gymnasium
  разрешён только в `environment/gym_env.py`).
- Итоги: **286 быстрых** (248 + 38 CP2) и **7 медленных** тестов зелёные,
  `compileall` OK, `gymnasium.utils.env_checker.check_env` проходит;
  зеркальный баланс не изменился: A 19/26/5 (тик 31.1), B 27/22/1 (23.4),
  C 25/24/1 (28.6), 150 прогонов, 0 ошибок, 0 расхождений.

## 2. `environment/action_source.py`

| Класс | Назначение |
|---|---|
| `ActionSource` (ABC) | `select(view) -> Action`; `reset(seed=None)` (по умолчанию no-op) |
| `ScriptedActionSource(policy=None)` | обёртка над `CommanderPolicy`: `decision_to_action(policy.decide(view, view.order), view, view.order)`; по умолчанию `ScriptedCommander`; `reset` делегируется политике |
| `ModelActionSource(selector=0)` | `selector` — целое число или функция `view -> int`; `select(view)` = `decode_index(index, view)` |

- Использует только `SquadView` (включая `OrderView`), без доступа к `World`.
- Не импортирует `gymnasium`, `stable_baselines3`, `ai.director`.
- `ScriptedActionSource` — скриптовый противник по умолчанию в среде (P-10).

## 3. `TacticalEnv` — контракт

### 3.1. Конструктор

```python
TacticalEnv(
    scenario_id="A",
    seed=None,
    config=None,
    *,
    squad_id="blue-1",
    frame_skip=None,
    max_ticks=None,
    opponent_sources=None,
    casualty_weight=0.05,
)
```

- `action_space = Discrete(action_count(map_size))` → `Discrete(5008)` для 50×50.
- `observation_space = Box(-1.0, 1.0, (57,), float32)`.
- `frame_skip`: по умолчанию `config.decision_interval` (5); значение `< 1`
  запрещено; можно переопределить (P-12).
- `squad_id` должен существовать в сценарии; управляемое отделение не может
  быть в `opponent_sources`.
- `opponent_sources`: если `None` — для каждого остального отделения
  создаётся `ScriptedActionSource()` (P-10); явный словарь позволяет
  подменить источник или сделать противника бездействующим (`{}`).
- Уничтоженные отделения противника (`DESTROYED`/`strength <= 0`) не
  опрашиваются, как в `Director`.
- `World` строится через `build_scenario(scenario_id, seed=seed, config, max_ticks)`.
  `Director` не создаётся.

### 3.2. `reset(seed=None, options=None)`

- Вызывает `super().reset(seed=seed)`, `world.reset(seed=seed)`, затем
  `source.reset(seed=world.seed)` для всех источников противника.
- Сбрасывает собственное состояние: `known_contacts`, кэш проходимости,
  флаг завершения.
- Возвращает `(observation, info)`; `observation` — `np.ndarray(57,)`
  `float32` в `[-1, 1]` из `observe(world.view_for(squad_id))`.
  **CP6:** по умолчанию среда теперь использует Observation v2
  (`np.ndarray(352,)`, `observation_version=2`); `observation_version=1`
  возвращает прежние 57 — см. `docs/phase2_cp6_report.md`.
- `info` при сбросе содержит те же ключи, что и `step`, со значениями
  `ticks=0`, `early_break=()`, `events=[]`, `rejected_actions={}`,
  `decision_tick=0`, `outcome`.
- **Ограничение (снято в CP5):** в CP2 карта фиксировалась при создании
  среды (пересоздание процедурной карты в `World.reset` отложено в CP5,
  L-09); `reset(seed)` менял RNG мира и состояние отделений, но не
  перегенерировал карту. В CP5 `World.reset(seed)` пересоздаёт карту:
  `docs/phase2_cp5_report.md`.

### 3.3. `step(index)`

1. Если эпизод завершён — `RuntimeError` (нужен `reset()`); `World.step`
   после завершения также бросает `RuntimeError`.
2. `decision_tick = world.tick`; `action = decode_index(index, view_at_decision)`.
   `ValueError` для индекса вне диапазона и пустого слота `FIRE_AT`; мир при
   этом не продвигается. Маска средой не проверяется — вызывающий код обязан
   её соблюдать (`action_masks()`); замаскированный `FIRE_AT` вне
   `engage_range` декодируется, но отклоняется `World` и даёт early break
   `rejected_action`.
3. `known_contacts` = id видимых контактов на момент решения.
4. Действия противников выбираются их источниками по снимкам на момент решения.
5. Кадр: до `frame_skip` тиков `World.step`:
   - на первом тике кадра отправляются все действия;
   - на последующих тиках повторяются только `FIRE_AT` (и для управляемого
     отделения, и для противников); `MOVE_TO`, `WITHDRAW_TO`, `HOLD`,
     `SET_POSTURE` отправляются один раз (P-07);
   - после каждого тика агрегируются `events` и `rejected_actions`,
     начисляется награда и проверяются условия early break.
6. Возвращает `(observation, reward, terminated, truncated, info)`:
   `observation` — снимок после последнего тика кадра; `terminated` —
   естественное завершение, `truncated` — обрыв по `max_ticks`
   (взаимоисключающи).

### 3.4. Early break (P-08)

`info["early_break"]` — кортеж кодов причин, сработавших на последнем тике
кадра (пустой кортеж — кадр прошёл полностью):

| Код | Условие |
|---|---|
| `new_contact` | после тика у управляемого отделения появился id контакта, которого не было на решении |
| `target_lost` | текущее действие `FIRE_AT`, а цель больше не в `view.contact_for(...)` |
| `rejected_action` | `result.rejected_actions` не пуст |
| `done` | эпизод завершён естественно (`terminated`) |
| `truncated` | эпизод оборван лимитом `max_ticks` |

- Несколько причин на одном тике логируются все (порядок: `new_contact`,
  `target_lost`, `rejected_action`, `done`/`truncated`).
- Старение контакта или изменение дистанции разрывом не являются.
- `known_contacts` обновляется на каждом решении и на early break; тот же
  контакт на следующем решении уже известен — дребезга нет.
- Контакт, потерянный и снова обнаруженный между разными решениями, снова
  считается новым.

### 3.5. `info`

| Ключ | Тип | Смысл |
|---|---|---|
| `ticks` | `int` | число тиков `World`, выполненных в кадре (1..`frame_skip`; 0 при `reset`) |
| `early_break` | `tuple[str, ...]` | коды причин досрочного завершения кадра (см. 3.4) |
| `events` | `list[str]` | события всех тиков кадра |
| `rejected_actions` | `dict[str, list[str]]` | объединённые отклонённые действия тиков кадра |
| `decision_tick` | `int` | `world.tick` на момент принятия решения (0 для первого шага) |
| `outcome` | `str` | метка исхода (`world.outcome.label`) |
| `reward_breakdown` | `dict[str, float]` | компоненты награды кадра: `total`, `casualties`, `hold_progress`, `time`, `terminal` (**добавлен в CP3**) |

### 3.6. Награда (P-11)

> Обновление CP3: формула вынесена в `environment/rewards.py`
> (`RewardConfig`, `RewardModel`), добавляет `info["reward_breakdown"]` и
> опциональные `hold_progress_weight` / `time_penalty`; значения по
> умолчанию совпадают с описанием ниже. См. `docs/phase2_cp3_report.md`.

Награда суммируется по тикам кадра:

- за каждый тик: `(Δ enemy_casualties − Δ own_casualties) * casualty_weight`,
  где `casualties` — сумма `casualty_count` по сторонам управляемого
  отделения, `casualty_weight = 0.05` по умолчанию;
- при завершении эпизода на последнем тике кадра добавляется терминальная
  награда относительно стороны управляемого отделения: победа `+1.0`,
  ничья `0.0`, поражение `−1.0` (для `truncated` используется исход
  `World._compare_forces()`);
- `info["ticks"]` позволяет нормировать награду на длину кадра.

Константы: `WIN_REWARD`, `DRAW_REWARD`, `LOSS_REWARD`,
`DEFAULT_CASUALTY_WEIGHT` — начальные значения для CP7, не баланс
симуляции.

### 3.7. `action_masks()`

Возвращает `np.ndarray(bool)` длины 5008 (`action_mask(view, passable=...)`)
для текущего снимка управляемого отделения. Проходимость
(`passable_cells(view)`) кэшируется на эпизод (пересчитывается в `reset`).
Маска — новый массив на каждый вызов; её изменение не влияет на среду.

## 4. Тесты CP2

`tests/test_action_source.py` (8 тестов):

- абстрактность `ActionSource`, `reset` по умолчанию;
- `ScriptedActionSource` совпадает с прямым конвейером
  `policy.decide → decision_to_action` на реальном `SquadView` с `OrderView`;
- вызов политики и передача `seed` в `reset`, поддержка пользовательской политики;
- `ModelActionSource`: фиксированный индекс, callable-селектор, контакт для
  `FIRE_AT`, `ValueError` для недопустимых индексов.

`tests/test_gym_env.py` (30 тестов):

- пространства действий и наблюдений (`Discrete(5008)`, `Box(57,)` `float32`);
- `reset`: форма/типы/границы наблюдения, ключи `info`, `options`,
  отсутствие `newly_seen` до первого шага;
- `frame_skip`: значение по умолчанию `decision_interval = 5`, валидация
  `< 1`, явное переопределение;
- ошибки конструктора (`squad_id`, `opponent_sources`);
- работа на всех сценариях A/B/C/symmetric;
- маска: совпадение с `action_mask(view)`, копия на каждый вызов,
  блокировка `FIRE_AT` без контактов;
- полный кадр и ключи `info`, `decision_tick`;
- `MOVE_TO` один раз за кадр → 1 вызов `find_path` вместо 5
  (monkeypatch), движение за кадр; `SET_POSTURE` один раз и сохранение
  `PRONE` при `MOVE_TO`;
- `FIRE_AT` каждый тик: 5 выстрелов за кадр (расход БК `5 × 12 = 60`),
  награда за потери;
- `ValueError` на недопустимый индекс без продвижения мира;
- early break: `new_contact` (включая отсутствие дребезга на следующем
  шаге), `target_lost`, `rejected_action` (огонь вне `engage_range`),
  `done`, `truncated`;
- `RuntimeError` на `step` после завершения и восстановление после `reset`;
- воспроизводимость `reset(seed)`: две серии на одной среде и на свежей
  среде совпадают битово (включая скриптового противника с гистерезисом);
- отсутствие утечки: скрытое перемещение противника не меняет наблюдение,
  награду, флаги, `info` и маску;
- скриптовый противник по умолчанию двигается; `opponent_sources={}` —
  противник бездействует;
- `newly_seen` не используется (AST + поведенческий тест);
- награда: 0 в покое, терминальные `+1/0/−1`, положительный shaping за
  потери противника;
- границы слоёв: `gymnasium` импортируется только в `environment/gym_env.py`,
  `stable_baselines3` не импортируется, `gym_env`/`action_source` не тянут
  `ai.director`.

`tests/test_action_space.py`: тест границ импортов обновлён под решение CP2 —
`gymnasium` разрешён только в `environment/gym_env.py`; `stable_baselines3` и
`pygame` по-прежнему запрещены во всех `environment/`, `simulation/`, `ai/`.

## 5. Проверки

| Проверка | Результат |
|---|---|
| `pytest -q` (быстрые) | **286 passed** (60.40 с) = 248 CP4 + 38 CP2 |
| `pytest -q -m slow` | **7 passed**, 279 deselected (52.48 с) |
| `compileall` | OK |
| `gymnasium.utils.env_checker.check_env(TacticalEnv("A", seed=1), skip_render_check=True)` | без ошибок и предупреждений (ручная проверка; в тесты не вынесена, т.к. `check_env` сэмплирует случайные индексы, включая замаскированные слоты `FIRE_AT`) |
| `main.py --mirror --seeds 50` | не изменился: A 19/26/5 (31.1), B 27/22/1 (23.4), C 25/24/1 (28.6); 150 прогонов, 0 ошибок, 0 расхождений |

Симуляция (`simulation/`), `ai/`, легаси-кодек и кодек CP4 не изменялись.

## 6. Статусы P-07..P-13 после CP2

| ID | Статус |
|---|---|
| P-07 | принято и реализовано: `MOVE_TO`/`WITHDRAW_TO`/`HOLD`/`SET_POSTURE` один раз за кадр, `FIRE_AT` каждый тик; 1 вызов `find_path` на кадр, 5 выстрелов за кадр |
| P-08 | принято и реализовано: early break по `new_contact`, `target_lost`, `rejected_action`, `done`, `truncated`; без дребезга |
| P-09 | принята как известное отличие: среда решает по снимку до первого тика кадра; новый контакт даёт разрыв и реакцию на следующем шаге |
| P-10 | принято по умолчанию: противники управляются `ScriptedActionSource`; self-play — CP7+ |
| P-11 | принято и реализовано: награда суммируется по тикам кадра, `info["ticks"]` для нормировки |
| P-12 | принято и реализовано: длина кадра по умолчанию `config.decision_interval`, допускается явный `frame_skip >= 1` |
| P-13 | подтверждено: `newly_seen` не читается; diff контактов считается по `SquadView.visible_contacts()`; дефект не чинился |

## 7. Ограничения и следующие шаги

- PPO/SB3/PyTorch не установлены, обучения нет — следующий этап (CP7+).
- Карта фиксируется при создании среды; пересоздание в `reset` — CP5 (L-09).
- Среда не проверяет маску за переданный индекс: вызывающий код (например,
  `MaskablePPO`) обязан выбирать действия по `action_masks()`.
- Награда — рабочая базовая формула для обучения; её веса и shaping требуют
  проверки на PPO в CP7.
- Задержка реакции на 1 тик относительно `Director` принята (P-09).
- `ScriptedCommander` по-прежнему не выбирает `PRONE`; среда поддерживает
  все 5 008 действий и маску.
- Отложены: стабильные id целей (CP6), расширение наблюдения (CP6),
  `World.newly_seen` (отдельно), кэш `find_path` (CP7).

## 8. Файлы

**Новые:** `environment/action_source.py`, `environment/gym_env.py`,
`tests/test_action_source.py`, `tests/test_gym_env.py`,
`docs/phase2_cp2_report.md`.

**Изменённые:** `requirements.txt` (`gymnasium==1.4.0`),
`tests/test_action_space.py` (граница импорта gymnasium), `README.md`,
`docs/phase2_decisions.md`, `docs/phase2_baseline.md`,
`docs/phase2_action_design.md`, `docs/phase2_integration_design.md`.

**Не менялись:** `simulation/*`, `ai/*`, `environment/action_space.py`,
`environment/actions.py`, `environment/observations.py`, `runner.py`,
`main.py`, `visualization/*`.

## 9. Использование

```python
from environment.gym_env import TacticalEnv

env = TacticalEnv("A", seed=42)          # противник — ScriptedActionSource
obs, info = env.reset(seed=42)           # obs: (57,) float32
mask = env.action_masks()                # (5008,) bool
obs, reward, terminated, truncated, info = env.step(0)
```

## 10. Воспроизведение проверок

```powershell
.\.venv\Scripts\python.exe -m pytest -q                 # 286 passed
.\.venv\Scripts\python.exe -m pytest -q -m slow         # 7 passed
.\.venv\Scripts\python.exe main.py --mirror --seeds 50  # A 19/26/5, B 27/22/1, C 25/24/1
.\.venv\Scripts\python.exe -m compileall -q ai environment simulation visualization tests main.py runner.py
```
