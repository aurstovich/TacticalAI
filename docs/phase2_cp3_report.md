# CP3 — итоговый отчёт: система наград, метрики и оценочный харнесс

Дата: 2026-12-29. Проект: `E:\dev\TacticalAI`.

Основание: номер CP3 отсутствовал в исходной нумерации Phase 2 (CP0, CP1,
CP2, CP4–CP7). По решению от 2026-12-29 CP3 введён как отдельный этап
«система наград, метрики и оценочный харнесс для `TacticalEnv`» — **без
установки Stable-Baselines3 и PyTorch**. После CP3 план — CP5 → CP6 → CP7.

## 1. Итог

Реализовано:

- `environment/rewards.py` — `RewardConfig`, `RewardModel`,
  `RewardBreakdown`: настраиваемая награда за потери, прогресс удержания,
  время и исход относительно стороны управляемого отделения.
- `TacticalEnv` использует `RewardModel`; в `info` добавлен
  `reward_breakdown` (в `step` и `reset`). Значения по умолчанию совпадают с
  формулой CP2, старый аргумент `casualty_weight=` сохранён.
- `environment/evaluation.py` — метрики эпизода (`EpisodeMetrics`),
  агрегированный отчёт (`EvaluationReport`), харнесс
  `evaluate_episode`/`evaluate_policy`, референсные политики `hold_policy` и
  `make_random_policy(seed)`, форматирование `format_report`.
- `evaluate.py` — CLI оценки встроенных политик (`hold`/`random`) на
  `TacticalEnv` с выводом сводки и сохранением JSON.
- Новые тесты: `tests/test_rewards.py` (17 тест-кейсов: 11 функций, одна
  параметризована 7 случаями) и `tests/test_evaluation.py` (14 тестов).

Проверки: **317 быстрых** (286 + 31 CP3) и **7 медленных** тестов зелёные,
`compileall` OK; зеркальный баланс не изменился (A 19/26/5, B 27/22/1,
C 25/24/1, 0 расхождений). Новых зависимостей нет; SB3/PyTorch/Torch не
устанавливались.

## 2. Система наград

### 2.1. `RewardConfig`

Неизменяемый (`frozen`) набор весов:

| Поле | По умолчанию | Смысл |
|---|---:|---|
| `win_reward` | `1.0` | терминальная награда за победу стороны агента |
| `draw_reward` | `0.0` | терминальная награда за ничью |
| `loss_reward` | `-1.0` | терминальная награда за поражение стороны агента |
| `casualty_weight` | `0.05` | вклад `(Δ потерь противника − Δ своих потерь)` за каждого бойца |
| `hold_progress_weight` | `0.0` | вклад изменения прогресса удержания точки |
| `time_penalty` | `0.0` | штраф за каждый тик кадра |

Валидация: все значения — конечные числа; `casualty_weight`,
`hold_progress_weight`, `time_penalty` не могут быть отрицательными; `bool`
не принимается. `RewardConfig.with_overrides(**kwargs)` возвращает копию.

Значения по умолчанию **побитово повторяют** награду CP2: терминальные
`+1/0/−1`, потери `0.05`, удержание и время выключены. `TacticalEnv`:

```python
# старый вызов CP2 продолжает работать:
env = TacticalEnv("A", seed=42, casualty_weight=0.05)

# новая конфигурация CP3:
from environment.rewards import RewardConfig
cfg = RewardConfig(win_reward=2.0, casualty_weight=0.1, hold_progress_weight=0.5, time_penalty=0.01)
env = TacticalEnv("A", seed=42, reward_config=cfg)
```

Одновременная передача `reward_config` и `casualty_weight` — `ValueError`.
Константы `WIN_REWARD`, `DRAW_REWARD`, `LOSS_REWARD`,
`DEFAULT_CASUALTY_WEIGHT` по-прежнему импортируются из `environment.gym_env`
(реэкспорт).

### 2.2. `RewardModel` и формула

`RewardBreakdown(casualties, hold_progress, time, terminal)` — компоненты
награды; `.total` — сумма, `.to_dict()` — словарь для `info`.

За один тик кадра:

```
casualties    = (enemy_casualties_delta - own_casualties_delta) * casualty_weight
hold_progress = hold_progress_delta * hold_progress_weight
time          = -1 * time_penalty
```

где `hold_progress_delta` — изменение `world.hold_progress[controlled_squad_id]`
за тик (рост на точке — плюс, сброс прогресса — минус).

Терминальная награда (добавляется на тике завершения эпизода):

| Исход | Сторона управляемого отделения победила | Сторона проиграла | Ничья | ONGOING |
|---|---:|---:|---:|---:|
| `win_reward` | `win_reward` | `loss_reward` | `draw_reward` | `0.0` |

Исход берётся из `World.outcome` (`FRIENDLY_WIN` / `ENEMY_WIN` / `DRAW`);
для `truncated` используется исход `World._compare_forces()` — как в CP2.
Отсчёт всегда относительно стороны `squad_id`, поэтому при управлении
`red-1` победа красных даёт `+win_reward`, а победа синих — `loss_reward`.

Награда шага = сумма `RewardBreakdown` по тикам кадра + терминальный
компонент. В `info`:

```python
info["reward_breakdown"] == {
    "total": <равно reward>,
    "casualties": ...,
    "hold_progress": ...,
    "time": ...,
    "terminal": ...,
}
```

В `reset` возвращается нулевой `reward_breakdown`.

## 3. Метрики и оценочный харнесс

### 3.1. Политика

`PolicyFn = Callable[[observation, action_mask], int]` — функция получает
`np.ndarray(57,) float32` и `np.ndarray(5008,) bool`, возвращает индекс
действия. `gymnasium`, `stable_baselines3`, `torch` модуль не импортирует
(AST-тест). Подключение модели PPO в CP7:

```python
def model_policy(obs, mask):
    action, _ = model.predict(obs, action_masks=mask, deterministic=True)
    return int(action)

report = evaluate_policy(env, model_policy, seeds=range(1, 51), policy_name="ppo")
```

Встроенные референсные политики:

- `hold_policy(obs, mask)` — всегда `HOLD` (индекс 0);
- `make_random_policy(seed)` — равномерный выбор по валидной маске
  (`np.flatnonzero(mask)`), детерминирован по `seed`; на пустой маске
  возвращает 0.

### 3.2. `EpisodeMetrics`

`evaluate_episode(env, policy, *, seed=None, policy_name="policy")` крутит
эпизод до `terminated`/`truncated` и возвращает:

| Поле | Смысл |
|---|---|
| `seed`, `scenario_id`, `policy_name` | идентификация эпизода |
| `steps`, `ticks` | число шагов среды и тиков `World` |
| `outcome`, `outcome_label` | `Outcome` мира и его русская метка |
| `result` | `"win"` / `"draw"` / `"loss"` / `"ongoing"` относительно управляемого отделения |
| `terminated`, `truncated` | флаги завершения |
| `total_reward` | суммарная награда |
| `reward_casualties`, `reward_hold_progress`, `reward_time`, `reward_terminal` | компоненты награды (`reward_breakdown` — свойство-словарь) |
| `own_casualties`, `enemy_casualties` | потери сторон за эпизод |
| `own_ammo_spent`, `enemy_ammo_spent` | расход БК сторон (сумма `ammo_start − ammo`) |
| `first_contact_tick`, `max_contacts` | тик первого контакта у управляемого отделения и максимум видимых контактов |
| `early_breaks` | счётчик причин early break по шагам (`dict[str, int]`) |
| `rejected_actions` | число сообщений об отклонённых действиях |
| `path_not_found` | число событий «путь не найден» |

`to_dict()` даёт JSON-сериализуемый словарь (`outcome` — имя `Outcome`,
`outcome_label` — русская метка).

### 3.3. `EvaluationReport`

`evaluate_policy(env, policy, *, seeds, policy_name="policy")` — серия
эпизодов на одном экземпляре среды (`env.reset(seed)` перед каждым; в CP3
карта фиксировалась при создании среды, с CP5 пересоздаётся в `reset(seed)` —
см. `docs/phase2_cp5_report.md`). Пустой `seeds` — `ValueError`.

Свойства отчёта:

- `count`, `wins`, `draws`, `losses` (относительно стороны агента),
  `truncated_count`, `win_rate`, `draw_rate`, `loss_rate`;
- `mean_reward`, `mean_reward_per_step`, `mean_reward_per_tick`,
  `mean_reward_breakdown`;
- `mean_steps`, `mean_ticks`, `min_ticks`, `max_ticks`,
  `mean_ticks_per_step`;
- `mean_own_casualties`, `mean_enemy_casualties`,
  `mean_own_ammo_spent`, `mean_enemy_ammo_spent`;
- `episodes_with_contact`, `contact_rate`, `mean_first_contact_tick`,
  `max_contacts`;
- `early_break_counts`, `mean_rejected_actions`, `mean_path_not_found`;
- `summary()` — сводный словарь, `to_dict(include_episodes=True)` — сводка +
  `episode_metrics`, `format_report(report)` — текстовая сводка для CLI.

Важно: `losses`/`wins` классифицируют по `Outcome` мира, а `truncated_count`
показывает долю обрывов по `max_ticks` отдельно. При обрыве исход может быть
назначен `_compare_forces()` (например, `FRIENDLY_WIN` при `truncated=True`);
такой эпизод учитывается и в `wins`, и в `truncated_count`, как это делает
`World`.

### 3.4. CLI `evaluate.py`

```powershell
.\.venv\Scripts\python.exe evaluate.py --policy hold --seeds 10
.\.venv\Scripts\python.exe evaluate.py --scenario A --policy random --seeds 10 --json report.json
.\.venv\Scripts\python.exe evaluate.py --policy hold --seeds 5 --frame-skip 5 --max-ticks 60
```

Аргументы: `--scenario` (A/B/C/symmetric; по умолчанию все A/B/C),
`--policy {hold,random}` (по умолчанию hold), `--seeds` (10),
`--seed-start` (1), `--policy-seed` (0, для random), `--config`,
`--frame-skip`, `--max-ticks`, `--json PATH`. Для каждого сценария
создаётся `TacticalEnv` с seed=`--seed-start` (скриптовый противник по
умолчанию), печатается `format_report`; JSON — список отчётов
(`to_dict(include_episodes=True)`).

### 3.5. Пример метрик (A/B/C, 10 seed, скриптовый противник)

> Срез на момент CP3 (до CP5): для C карта фиксировалась при создании среды.
> После CP5 `reset(seed)` пересоздаёт карту C, поэтому метрики C изменились —
> актуальные значения в `docs/phase2_cp5_report.md` (раздел 4). Значения A и B
> не изменились.

`evaluate.py --policy hold --seeds 10`:

| Сценарий | W/D/L | truncated | mean reward | mean ticks | own losses | enemy losses | enemy ammo | contact rate | early break |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| A | 0/0/10 | 0 | −1.165 | 38.6 | 3.3 | 0.0 | 163.2 | 100 % | done=10, new_contact=10 |
| B | 0/0/10 | 0 | −1.130 | 48.7 | 2.6 | 0.0 | 176.4 | 100 % | done=10, new_contact=10 |
| C | 0/0/10 | 0 | −1.000 | 24.0 | 0.0 | 0.0 | 0.0 | 0 % | done=10 |

`evaluate.py --policy random --seeds 10` (policy-seed 0):

| Сценарий | W/D/L | truncated | mean reward | mean ticks | own losses | enemy losses | enemy ammo | contact rate | rejected actions | early break |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A | 0/0/10 | 0 | −1.270 | 29.3 | 5.4 | 0.0 | 118.8 | 100 % | 0.1 | done=10, new_contact=10, rejected_action=1 |
| B | 0/0/10 | 0 | −1.190 | 32.6 | 3.8 | 0.0 | 97.2 | 100 % | 0.2 | done=10, new_contact=10, rejected_action=2 |
| C | 0/0/10 | 0 | −1.115 | 25.4 | 2.3 | 0.0 | 68.4 | 60 % | 0.0 | done=10, new_contact=6 |

(Политики `hold`/`random` — только smoke-референс для проверки харнесса;
это не RL-политики, и их win-rate не является целью баланса. Скриптовый
противник закономерно побеждает: `hold` стоит на месте.)

## 4. Тесты CP3

`tests/test_rewards.py` (17 тест-кейсов):

- значения `RewardConfig` по умолчанию совпадают с CP2; неизменяемость и
  `with_overrides`; валидация (отрицательные веса, `NaN`/`inf`, `bool`,
  строки);
- `RewardModel.tick_breakdown` (знаки потерь/удержания/времени), сложение
  `RewardBreakdown`, `to_dict`;
- терминальная награда относительно `Side.FRIENDLY`/`Side.ENEMY`;
- интеграция с `TacticalEnv`: `reward_breakdown` в `info`, штраф за время,
  награда за удержание точки и терминальная победа (сценарий B, 5 + 3 тика),
  старый `casualty_weight=`, запрет одновременной передачи
  `reward_config` и `casualty_weight`.

`tests/test_evaluation.py` (14 тестов):

- референсные политики: `hold`, `random` (маска, детерминизм, пустая маска);
- `evaluate_episode`: idle-эпизод с `truncated` (3 шага, 12 тиков, DRAW,
  `early_breaks={"truncated": 1}`), победа на точке B (5 шагов, 22 тика,
  `+1.0`), перспектива `red-1` (`result="win"` при `ENEMY_WIN`), контакты/БК/
  потери против скриптового противника (36 тиков, 4 своих потери, 132 БК,
  первый контакт на 20-м тике), уважение маски случайной политикой;
- `evaluate_policy`/`EvaluationReport`: детерминизм двух прогонов, все
  агрегаты, смешение win/draw/loss, `summary`/`to_dict`/JSON, пустой `seeds`
  → `ValueError`, `format_report`;
- границы импортов (`evaluation.py`/`rewards.py` не тянут
  `gymnasium`/`stable_baselines3`/`torch`/`ai`, `evaluate.py` — не тянет
  gymnasium напрямую);
- CLI `evaluate.py` (hold, 2 seed, `--max-ticks 12`, `--json`): код 0,
  вывод и JSON-структура.

## 5. Проверки

| Проверка | Результат |
|---|---|
| `pytest -q` | **317 passed** (286 + 31 CP3) |
| `pytest -q -m slow` | **7 passed** |
| `compileall` (включая `evaluate.py`) | OK |
| `main.py --mirror --seeds 50` | A 19/26/5 (31.1), B 27/22/1 (23.4), C 25/24/1 (28.6); 150 прогонов, 0 ошибок, 0 расхождений |
| Зависимости | `requirements.txt` не менялся; SB3/PyTorch не устанавливались |

## 6. Ограничения

- Харнесс оценивает одну политику агента против скриптового противника (или
  бездействующего через `opponent_sources={}`); self-play — CP7+.
- При переиспользовании среды `seeds` меняют только RNG и начальное
  состояние; в CP3 карта оставалась от создания среды (в CP5 `reset(seed)`
  пересоздаёт карту, см. `docs/phase2_cp5_report.md`).
- `truncated`-эпизоды могут одновременно иметь `result="win"/"loss"` по
  исходу `_compare_forces()`; смотрите `truncated_count`.
- Политика должна уважать маску; за замаскированный индекс среда по-прежнему
  отвечает `ValueError` (пустой слот) или отклонением `World` с early break
  `rejected_action`.
- Веса награды — рабочие; подбор под PPO и проверка на обучении — CP7.

## 7. Файлы

**Новые:** `environment/rewards.py`, `environment/evaluation.py`,
`evaluate.py`, `tests/test_rewards.py`, `tests/test_evaluation.py`,
`docs/phase2_cp3_report.md`.

**Изменённые:** `environment/gym_env.py` (интеграция `RewardConfig`/
`RewardModel`, `reward_breakdown` в `info`, свойство `casualty_weight`),
`README.md`, `docs/phase2_decisions.md`, `docs/phase2_baseline.md`,
`docs/phase2_cp2_report.md` (ссылка на CP3).

**Не менялись:** `simulation/*`, `ai/*`, `environment/action_space.py`,
`environment/actions.py`, `environment/observations.py`,
`environment/action_source.py`, `runner.py`, `main.py`, `visualization/*`.

## 8. Воспроизведение

```powershell
.\.venv\Scripts\python.exe -m pytest -q                 # 317 passed
.\.venv\Scripts\python.exe -m pytest -q -m slow         # 7 passed
.\.venv\Scripts\python.exe evaluate.py --policy hold --seeds 10
.\.venv\Scripts\python.exe evaluate.py --policy random --seeds 10
.\.venv\Scripts\python.exe -m compileall -q ai environment simulation visualization tests main.py runner.py evaluate.py
```
