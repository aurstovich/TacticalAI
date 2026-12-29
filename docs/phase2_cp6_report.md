# CP6 — итоговый отчёт: Observation v2 и ContactSlotTable

Дата: 2026-12-29. Проект: `E:\dev\TacticalAI`.

Основание: решения CP6, утверждённые 2026-12-29 (наблюдение v2 на 352
признака; стабильная таблица слотов контактов 0..3; мультиотрядная тестовая
конфигурация). Задачи L-04 (стабильные id целей) и L-05 (расширение
наблюдения) из `docs/phase2_decisions.md`.

## 1. Итог

- **Observation v2** (`environment/observations.py`):
  `OBSERVATION_VERSION = 2`, длина **352** = 57 старых признаков + локальное
  окно 7×7 (6 каналов one-hot по `TerrainType`, 294) + нормализованный остаток
  времени эпизода (1). `observe(view, version=1)` по-прежнему возвращает
  **57** признаков без изменений; прямой вызов `observe(view)` (без `version`)
  сохраняет v1 для совместимости. `TacticalEnv` по умолчанию использует v2
  (`observation_version=2`), `observation_space` и `observation_spec`
  соответствуют версии.
- **ContactSlotTable** (`environment/contact_slots.py`): слоты 0..3 на эпизод,
  слот закрепляется за `squad_id` и не зависит от дистанции; освобождается
  только при `age > contact_memory`; новые контакты получают слоты
  детерминированно, при заполнении — FIFO-очередь ожидания. Один порядок
  слотов используется в `observe`, `action_mask`, `decode_index`,
  `encode_index`; таблица принадлежит `TacticalEnv`, `SquadView` остаётся
  неизменяемым.
- В `SquadView` добавлено поле `max_ticks` (фактический лимит эпизода мира,
  включая `max_ticks` override в `TacticalEnv`); `World.view_for` передаёт
  `self.max_ticks`.
- Новые тесты: `tests/test_observation_v2.py` (14) и
  `tests/test_contact_slots.py` (8), плюс проверка Gymnasium env checker в
  `tests/test_gym_env.py` (1) — всего +22 к 327.

Проверки: **350 быстрых** и **7 медленных** тестов зелёные, `compileall` OK,
Gymnasium `check_env` проходит для v1 и v2; зеркальный баланс 50 seed не
изменился: A 19/26/5 (31.1), B 27/22/1 (23.4), C 25/24/1 (28.6), 0 ошибок,
0 расхождений.

## 2. Observation v2

### 2.1. Раскладка v2 (352 признака, `float32`, границы `[-1, 1]`)

| Индексы | Блок | Размер |
|---|---|---:|
| `0:2` | позиция | 2 |
| `2:8` | местность под отделением (one-hot, 6 `TerrainType`) | 6 |
| `8:12` | сила / мораль / усталость / БК | 4 |
| `12:17` | приказ one-hot (5 `OrderKind`) | 5 |
| `17:18` | наличие приказа | 1 |
| `18:22` | состояние (`SquadState`, 4) | 4 |
| `22:25` | изготовка (`Posture`, 3) | 3 |
| `25:28` | вектор до цели | 3 |
| `28:29` | прогресс удержания | 1 |
| `29:57` | контакты: 4 слота × 7 полей | 28 |
| `57:351` | локальное окно местности 7×7×6 | 294 |
| `351:352` | остаток времени эпизода | 1 |

Первые 57 признаков v2 **побитово совпадают** с v1 при одинаковом порядке
слотов контактов. В v2 контактный блок заполняется в порядке слотов
(`contact_slots`), а не в порядке `visible_contacts()` по дистанции.

### 2.2. Локальное окно 7×7

- Центр окна — клетка `round(view.position)`, зажатая в `[0, map_size-1]`
  (то же округление, что у `SquadView.terrain_at`).
- Порядок обхода (row-major): `dy` от −3 до +3 (внешний), `dx` от −3 до +3
  (внутренний), каналы `0..5` (внутренний) в порядке `TerrainType`:
  `OPEN, FOREST, BUILDING, ROAD, OBSTACLE, COVER`.
- Индекс признака: `57 + ((dy + 3) * 7 + (dx + 3)) * 6 + terrain_id`.
- В клетке ровно один канал равен `1.0` (one-hot); клетки за границей карты
  дают 6 нулей.
- Источник — только `view.grid` (терраин собственного снимка); скрытое
  состояние противника в окно не попадает.

`observation_spec(2)["local_window"]` фиксирует радиус 3, размер 7, список
каналов `[t.name for t in TerrainType]`, порядок обхода, правило центра и
padding.

### 2.3. Остаток времени эпизода

```
time_remaining = max(0, min(1, (max_ticks - tick) / max(max_ticks, 1)))
```

1.0 в начале эпизода (тик 0), 0.0 на тике `max_ticks` и позже.
`SquadView.max_ticks` берётся из `World.max_ticks`; `TacticalEnv(...,
max_ticks=40)` передаёт override в `build_scenario`, поэтому наблюдение
видит 40, а не `config.max_ticks = 300`.

### 2.4. API версий

| Функция / параметр | Поведение по умолчанию | v2 |
|---|---|---|
| `OBSERVATION_VERSION` | — | константа `2` (текущая версия для среды) |
| `observe(view)` | `version=1` → 57 (совместимость) | `observe(view, version=2, ...)` → 352 |
| `observation_size()` | `version=1` → 57 | `observation_size(2)` → 352 |
| `observation_spec()` | `version=1`, shape `(57,)` | `observation_spec(2)`, shape `(352,)`, `"version": 2` |
| `TacticalEnv(...)` | `observation_version=2` → `Box(-1,1,(352,), float32)` | `observation_version=1` → `Box(...,(57,))` |

Дополнительно: `observe`, `action_mask`, `decode_index`, `encode_index`
принимают keyword-only `contact_slots: Sequence[ContactView | None] | None =
None` (длина 4; см. раздел 3). `TacticalEnv.observation_spec` — словарь
`observation_spec(self.observation_version)`.

## 3. ContactSlotTable

### 3.1. Модуль `environment/contact_slots.py`

`ContactSlotTable(capacity=MAX_CONTACT_SLOTS)`:

| Метод / свойство | Смысл |
|---|---|
| `reset()` | очистить слоты и очередь (начало эпизода) |
| `update(view)` | синхронизировать таблицу с `view.visible_contacts()` |
| `slots` | кортеж `str`/`None` длины 4 по слотам |
| `waiting` | `tuple[str, ...]` — очередь ожидания |
| `slot_of(squad_id)` | индекс слота или `None` |
| `is_waiting(squad_id)` | есть ли контакт в очереди |
| `slot_contacts(view)` | кортеж `ContactView`/`None` длины 4 в порядке слотов |

### 3.2. Правила (детерминированные)

1. Слоты 0..3 существуют весь эпизод; `reset()` очищает таблицу.
2. Слот закрепляется за `squad_id` при первом появлении в
   `view.visible_contacts()` и **не меняется** при изменении дистанций и
   порядка `visible_contacts()`.
3. Слот освобождается, только если `squad_id` отсутствует в
   `view.visible_contacts()`, то есть `age > contact_memory` (на границе
   `age == contact_memory` контакт ещё видим и слот сохраняется).
4. Очередь ожидания — FIFO по моменту появления: ранее ожидавшие контакты
   сохраняют порядок; новые контакты, не получившие слот, дописываются в
   очередь в порядке возрастания `squad_id` (если появились несколько за один
   шаг). Приоритет по `squad_id` не вытесняет тех, кто ждёт дольше.
5. Освободившиеся слоты (по возрастанию индекса) занимает очередь ожидания
   в порядке FIFO.
6. Контакт, ставший невидимым и появившийся снова, считается новым и встаёт
   в конец очереди.

### 3.3. Единый порядок слотов

- `observe(view, version, contact_slots=...)` — контактный блок слотов 0..3
  в переданном порядке; пустой слот (`None`) — 7 нулей.
- `action_mask(view, ..., contact_slots=...)` — `FIRE_AT` слот `k` валиден,
  только если `contact_slots[k]` не `None` и дистанция до него `<=
  engage_range`.
- `decode_index(index, view, contact_slots=...)` — `FIRE_AT` слот `k` →
  `Action.fire_at(contact_slots[k].squad_id)`; пустой слот → `ValueError`.
- `encode_index(action, view, contact_slots=...)` — `FIRE_AT` ищет
  `target_squad` среди слотов; не найден (в т.ч. контакт только в очереди
  ожидания) → `ValueError`.
- Без `contact_slots` (прямые вызовы вне среды) все четыре функции
  используют легаси-порядок `visible_contacts()[:4]` — совместимость с CP4
  сохранена.
- Неверная длина `contact_slots` (не 4) → `ValueError`.

Ожидающие контакты (сверх 4 слотов) остаются видимыми для early break
`new_contact`, но не отображаются в контактном блоке наблюдения и не могут
быть целью `FIRE_AT`, пока не получат слот.

### 3.4. Интеграция в `TacticalEnv`

- Таблица — `env.contact_slots` (`ContactSlotTable`), принадлежит среде;
  `SquadView` таблицу не содержит (только новое поле `max_ticks`).
- Синхронизация (`_sync_contact_slots(view)`: `update` + `slot_contacts`)
  выполняется согласованно:
  - в `reset` — после сброса мира, перед первым наблюдением;
  - в `action_masks` — перед построением маски;
  - в `step` — на снимке решения (перед `decode_index`) и на финальном
    снимке кадра (перед возвращаемым наблюдением).
- `observe`, `decode_index`, `action_mask` получают один и тот же кортеж
  слотов для соответствующего снимка; `encode_index` использует тот же
  контракт `contact_slots`.
- `reset` очищает таблицу; `observation_version=1` в среде также использует
  порядок слотов таблицы в контактном блоке (v1-совместимость по размеру,
  единый порядок слотов).
- Мультиотрядный `World` можно передать в `TacticalEnv(..., world=...)`
  (для тестов и кастомных сценариев); конфиг/`max_ticks`/`scenario_id`
  берутся из мира.

## 4. Тесты CP6

`tests/test_observation_v2.py` (14):
- версии и размеры (57/352, ошибки для неизвестной версии), `observation_spec`
  v1/v2 (сумма layout = размеру, порядок ключей, метаданные окна);
- `observe(view)` = v1, `observe(view, version=2)` = 352, первые 57 совпадают
  с v1, dtype/границы;
- раскладка окна: центр, порядок каналов и обхода, one-hot, округление
  центра (25.4 → 25, 25.6 → 26), padding за границей (нули), изменение окна
  при смене терраина без изменения v1-части;
- дедлайн: `max_ticks=20` (1.0 → 0.75 → 0.0), override `TacticalEnv(max_ticks=40)`
  (1.0 → 0.875, `view.max_ticks == 40`);
- `TacticalEnv` по умолчанию v2 (`observation_space (352,)`, `observation_spec`
  v2, наблюдение равно `observe(view, version=2, contact_slots=...)`),
  явный `observation_version=1` (57), ошибка для `observation_version=3`;
- отсутствие утечки в v2: скрытое перемещение/потери противника не меняют
  вектор (одинаковый тик/позиция), видимый противник меняет только
  контактный блок.

`tests/test_contact_slots.py` (8):
- начальное назначение слотов по `squad_id` (а не по дистанции) и очередь
  ожидания;
- неизменность слотов при смене дистанций (позиции контактов обновляются);
- освобождение только при `age > contact_memory` (граница `age == memory`
  сохраняет слот), продвижение ожидающего в освободившийся слот; отдельный
  тест естественного старения реальными тиками `World` (21 тик — слот ещё
  занят, 22-й тик — освобождён и занят ожидающим);
- FIFO очереди ожидания: новый контакт с меньшим `squad_id` встаёт в конец
  (`red-5`, затем `red-0`), освобождение слотов 2 и 0 продвигает их по
  очереди в наименьшие свободные слоты;
- `reset()` таблицы;
- единый порядок слотов: `decode_index`/`encode_index`/`action_mask`/`observe`
  v1 и v2, отличие от легаси-порядка по дистанции, пустой слот (`None`),
  ожидающий контакт недоступен для `FIRE_AT`, неверная длина `contact_slots`;
- мультиотрядный `World` (2 синих + 5 красных рядом + red-0 вне обзора) в
  `TacticalEnv`: назначение слотов после обнаружения, смена дистанций,
  устаревание и продвижение red-5 в слот 1, `FIRE_AT` слота 1 стреляет по
  red-5 (`firing_target`, расход БК), очистка таблицы при `reset`.

`tests/test_gym_env.py`: обновлены проверки формы наблюдения (v2 = 352,
смещение контактного блока), добавлен `test_gymnasium_env_checker_accepts_v2`
(`check_env` с засеянным `action_space`, `skip_render_check=True`).
`tests/test_no_leakage.py`: сигнатурный тест обновлён под
`observe(view, version=1, *, contact_slots=None)`.
`tests/test_map_reset.py`: проверка формы наблюдения приведена к v2.
`tests/test_action_space.py`: в список разрешённых импортов кодека добавлен
`collections.abc` (stdlib, для `Sequence`).

Старые тесты не удалялись и не ослаблялись: правки — только под новую
сигнатуру `observe` и новый размер наблюдения v2 по умолчанию.

## 5. Проверки

| Проверка | Результат |
|---|---|
| `pytest -q` | **350 passed** (327 + 23 CP6) |
| `pytest -q -m slow` | **7 passed** |
| `compileall` | OK |
| Gymnasium `check_env` | OK для v2 и v1 (0 предупреждений); v2-проверка добавлена тестом |
| `main.py --mirror --seeds 50` | A 19/26/5 (31.1), B 27/22/1 (23.4), C 25/24/1 (28.6); 150 прогонов, 0 ошибок, 0 расхождений |
| Независимый аудит `tester` | см. раздел 7 (акт аудита) |

## 6. Ограничения

- Вместимость слотов — 4 (`MAX_CONTACT_SLOTS`); контакты сверх 4 ждут в
  очереди и не наблюдаются/не адресуются, пока слот не освободится.
- Отдельный стабильный id цели вроде `target_id` не добавлялся: стабильность
  обеспечивает таблица слотов эпизода; ожидающие контакты не имеют слота.
- `observe(view)` без `version` и без `contact_slots` остаётся легаси v1 с
  сортировкой по дистанции (для совместимости); среда всегда передаёт
  таблицу слотов.
- В `TacticalEnv(observation_version=1)` контактный блок имеет размер 57, но
  порядок слотов по-прежнему задаёт таблица среды (единый контракт слотов).
- `World.newly_seen` (L-03) не исправлялся.
- Новых зависимостей нет.

## 7. Независимый аудит (`tester`)

Аудит выполнен отдельным субагентом `tester` (сеанс
`ses_d3f4b75cfffe7LGwaanUHmVE4a`, 2026-12-29): только чтение файлов и запуск
проверок, исходные файлы не изменялись.

**Итог: все 10 требований CP6 — PASS, блокирующих багов нет.**

Что проверено субагентом:

- `pytest -q` — 349 passed (62.72 с) на момент аудита (до добавления теста
  естественного старения; после — 350 passed); `compileall` — exit 0;
- `gymnasium.utils.env_checker.check_env` для `observation_version=1` и `2` —
  OK (формы `(57,)` и `(352,)`);
- побитовое сравнение v1 с реализацией из `HEAD` (`git show
  HEAD:environment/observations.py`) на 4 сценариях × 3 seed × шаги: 96
  наблюдений, 0 расхождений;
- независимая эталонная реализация окна 7×7×6 на 11 позициях (углы, края,
  дробные, `25.5`) — 0 расхождений (padding, порядок);
- `max_ticks` override: env с 7 и 40, отдельный `World(max_ticks=17)` — формула
  времени подтверждена;
- рандомизированная сверка `ContactSlotTable` с независимой эталонной
  моделью, 500 шагов — 0 расхождений; adversarial-сценарии (одновременное
  освобождение, FIFO, возврат контакта, повторный `update`, capacity);
- естественное старение реальными тиками (21 шаг) — слот `red-2` освобождён,
  `red-5` назначен в слот 1;
- `observation_version=1` в env с 5 видимыми контактами — порядок слотов в
  наблюдении совпадает с mask/decode/encode.

Неблокирующие замечания и реакция:

1. Слабая валидация версии (`int(version)` принимал `1.9`, `True`, `"2"`;
   `None` падал `TypeError`) — **исправлено после аудита**: строгая проверка
   целого (без `bool`) в `_validate_version`, `TacticalEnv` берёт версию из
   `observation_spec`, добавлены тесты на нечисловые/дробные/`None`.
2. `TacticalEnv(world=..., max_ticks=...)`: при переданном `world` параметр
   `max_ticks` игнорируется (берётся `world.max_ticks`) — задокументировано в
   docstring, не баг.
3. Низкоуровневые `contact_slots` не валидируют дубликаты/принадлежность
   `view`; через `TacticalEnv` это недостижимо (таблица уникальна и строится
   из `visible_contacts()`); оставлено как есть, отмечено в ограничениях.
4. `ContactSlotTable(capacity != 4)` несовместим с `observe`/`action_mask`/
   кодеком (они требуют 4 слота); в среде используется capacity=4.
5. v1 `observation_spec()` получил аддитивное поле `"version": 1` — остальные
   поля идентичны, регрессии нет.
6. Тесты старения использовали ручную правку `last_seen_tick` — добавлен
   отдельный тест естественного старения реальными тиками `World`.

Статус: **независимый аудит CP6 пройден**; замечания 1 и 6 устранены,
остальные носят характер задокументированных ограничений.

## 8. Файлы

**Новые:** `environment/contact_slots.py`, `tests/test_observation_v2.py`,
`tests/test_contact_slots.py`, `docs/phase2_cp6_report.md`.

**Изменённые:** `environment/observations.py`,
`environment/action_space.py`, `environment/gym_env.py`,
`simulation/view.py`, `simulation/world.py` (передача `max_ticks` в view),
`tests/test_gym_env.py`, `tests/test_no_leakage.py`, `tests/test_map_reset.py`,
`tests/test_action_space.py`, `README.md`, `docs/phase2_decisions.md`,
`docs/phase2_baseline.md`, `docs/phase2_cp2_report.md`, `docs/phase2_cp3_report.md`.

## 9. Воспроизведение

```powershell
.\.venv\Scripts\python.exe -m pytest -q                 # 350 passed
.\.venv\Scripts\python.exe -m pytest -q -m slow         # 7 passed
.\.venv\Scripts\python.exe -m compileall -q ai environment simulation visualization tests main.py runner.py evaluate.py
.\.venv\Scripts\python.exe -X utf8 -c "from gymnasium.utils.env_checker import check_env; from environment.gym_env import TacticalEnv; e=TacticalEnv('A', seed=1); e.action_space.seed(0); check_env(e, skip_render_check=True)"
```
