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
