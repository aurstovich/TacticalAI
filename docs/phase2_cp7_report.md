# CP7 — итоговый отчёт: MaskablePPO, seed-поток обучения и оценка

Дата: 2026-12-29. Проект: `E:\dev\TacticalAI`.

Основание: решения CP7, утверждённые 2026-12-29 (пункты 11–18 и проверки):
CPU-only PyTorch + SB3 + sb3-contrib в `requirements-rl.txt`, `train.py` с
`MaskablePPO`, seed-поток обучения для сценария C, `evaluate_ppo.py` со
сравнением со `ScriptedActionSource` для `blue-1`/`red-1`, smoke 50k,
основной эксперимент 200k–500k, поведенческий анализ.

## 1. Итог

- **RL-зависимости** вынесены в `requirements-rl.txt`:
  `torch==2.16.0+cpu`, `stable-baselines3==2.9.2`, `sb3-contrib==2.9.2`
  (плюс `-r requirements.txt`, `--extra-index-url` CPU-колёс). Совместимость
  проверена: Python 3.13.1, Gymnasium 1.4.0, NumPy 2.5.5; CUDA не
  используется (`torch.cuda.is_available() == False`). Основной
  `requirements.txt` не расширялся.
- **Seed-поток обучения** — `environment/training_env.py` (`SeedStreamWrapper`):
  каждый `reset()` в обучении получает следующий seed из
  `np.random.default_rng(seed_обучения)` в диапазоне `[1_000_000, 2**31−1]`,
  поэтому сценарий C каждый эпизод играет на новой процедурной карте.
  Семантика CP5 (`TacticalEnv.reset(None)` / `World.reset(None)` хранят
  seed/карту) не изменена.
- **`train.py`** — обучение `MaskablePPO` (`MlpPolicy`, pi/vf `[128,128]`,
  `n_steps=512`, `batch_size=256`, `n_epochs=4`, `lr=3e-4`, `gamma=0.99`,
  `gae_lambda=0.95`, CPU, 1 поток). Checkpoints — `models/<run>/checkpoints/`,
  итоговая модель — `models/<run>/final_model.zip`, логи —
  `logs/<run>/{monitor.csv,metrics.json,training_summary.json,seed_history.json}`.
  `models/` и `logs/` в `.gitignore`.
- **`evaluate_ppo.py`** — оценка `maskable_ppo` и `scripted` на A/B/C, seed
  1..N (< 1_000_000, гарантированно вне диапазона seed обучения), для обеих
  сторон `blue-1` и `red-1`; скриптовый baseline исполняется через
  `ScriptedActionSource` и `TacticalEnv.step_action()` в том же кадровом
  цикле/награде. Метрики: W/D/L, truncated, win rate, mean reward, тики,
  свои/чужие потери и БК, `rejected_actions`, `path_not_found`, контакты,
  early break.
- **Первый результат MaskablePPO** на текущем `Discrete(5008)` (без изменения
  пространства действий и боевой механики): smoke 50k и основной прогон 200k
  на C — см. разделы 5–8. Главный вывод поведенческого анализа: на текущей
  награде политика не открывает огонь и вырождается в избегание боя. Smoke
  50k коллапсирует в единственное `MOVE_TO` в клетку у края и получает
  «победы» только через `truncated`/сравнение сил; main 200k распределяет
  действия между `MOVE_TO` (68.5 %) и `WITHDRAW_TO` (31.5 %), но по-прежнему
  не стреляет и не выигрывает ни одного сочетания сценарий × сторона
  (0 побед, потери противника 0). Это зафиксировано как экспериментальное
  основание для следующей итерации reward/обучения, а не как балансный
  результат.
- Оптимизирован горячий путь `simulation/map.py`/`pathfinding.py`
  (кэши проходимости/стоимости, ранний выход BFS, целочисленный A*) без
  изменения результатов: сверка 2000 случаев со старой реализацией — 0
  расхождений, зеркальный баланс не изменился.
- Тесты: **366 тестов = 359 быстрых + 7 медленных**; `compileall` OK;
  `main.py --mirror --seeds 50` — A 19/26/5, B 27/22/1, C 25/24/1, 150
  прогонов, 0 ошибок, 0 расхождений.

## 2. Зависимости и версии (пункты 11–12)

`requirements-rl.txt`:

```
--extra-index-url https://download.pytorch.org/whl/cpu
-r requirements.txt
torch==2.16.0+cpu
stable-baselines3==2.9.2
sb3-contrib==2.9.2
```

Проверено в `.venv` (Python 3.13.1): импорт `torch`, `stable_baselines3`,
`sb3_contrib`, `gymnasium`; `MaskablePPO` создаётся и обучается на
`TacticalEnv` (Observation v2, `Discrete(5008)`); `torch.__version__ ==
"2.16.0+cpu"`, CUDA недоступна. Основной `requirements.txt` содержит только
`numpy`, `pygame`, `pytest`, `gymnasium==1.4.0`.

## 3. Seed-поток обучения и совместимость с CP5 (пункт 15)

`environment/training_env.py::SeedStreamWrapper(env, seed, *,
honor_explicit_seed=False)`:

- поток: `np.random.default_rng(seed_обучения)`;
- каждый `reset()` в тренировочном режиме (включая авто-сбросы SB3 **и первый
  `reset(seed=...)`, который SB3 передаёт при старте обучения**) получает
  следующий seed `integers(1_000_000, 2**31−1)`; переданный SB3
  `seed=42` игнорируется, чтобы первый эпизод не совпал с seed оценки;
- `info["episode_seed"]` — seed эпизода; `seed_history` — все использованные
  seed; `episode_index`, `last_seed` — диагностика;
- `honor_explicit_seed=True` — только для ручных экспериментов: явный
  `reset(seed=X)` используется как есть и не сдвигает поток;
- `action_masks()` — прокси к среде (контракт MaskablePPO, `gym.Wrapper` в
  Gymnasium 1.4 не форвардит атрибуты автоматически);
- CP5 не изменён: `TacticalEnv.reset(None)` и `World.reset(None)` сохраняют
  текущий seed и пересоздают ту же карту; обёртка — отдельный механизм только
  для обучения;
- диапазон seed обучения `[1_000_000, 2**31−1]` не пересекается с seed
  оценки по умолчанию (1..N < 1_000_000); `evaluate_ppo.py` отклоняет
  seed >= 1_000_000 и отрицательные seed.

## 4. `train.py`

CLI: `--timesteps`, `--scenario` (по умолчанию C), `--seed` (42),
`--config`, `--frame-skip`, `--max-ticks`, `--run-name`, `--models-dir`
(`models`), `--logs-dir` (`logs`), `--checkpoint-freq` (10 000),
`--n-steps` (512), `--batch-size` (256), `--n-epochs` (4), `--learning-rate`
(3e-4), `--gamma` (0.99), `--gae-lambda` (0.95), `--net-arch 128 128`,
`--device` (cpu), `--verbose` (0).

- Среда: `SeedStreamWrapper(TacticalEnv("C", seed=seed, frame_skip=5,
  observation_version=2))` → `Monitor` (эпизодная статистика в
  `logs/<run>/monitor.csv`).
- Детерминизм: `random.seed`, `np.random.seed`, `torch.manual_seed`,
  `torch.set_num_threads(1)`, `MaskablePPO(seed=seed, device="cpu")`.
- Callback'и: `TrainingMetricsCallback` (числовые значения логгера SB3 по
  rollout'ам → `logs/<run>/metrics.json`), `CheckpointCallback`
  (`models/<run>/checkpoints/checkpoint_<N>_steps.zip` каждые N шагов).
- После обучения: `final_model.zip`, `seed_history.json`,
  `training_summary.json` (гиперпараметры, эпизоды, min/max seed, fps,
  чекпоинты).
- Пространство действий и боевая механика не менялись: `Discrete(5008)`,
  `RewardConfig()` по умолчанию, `defense_bonus`, урон, дальности — как в CP4.

## 5. Smoke-обучение 50 000 шагов (пункт 14)

Команда:
```powershell
.\.venv\Scripts\python.exe train.py --timesteps 50000 --scenario C --seed 42 --run-name smoke_50000
```

Результат (`logs/smoke_50000/training_summary.json`):

| Параметр | Значение |
|---|---:|
| фактических шагов | 50 176 |
| эпизодов (разных seed/карт C) | 5 140 |
| время обучения | 293.16 с |
| скорость | 170.6 шаг/с |
| чекпоинтов | 5 (`models/smoke_50000/checkpoints/`) |
| модель | `models/smoke_50000/final_model.zip` |
| seed эпизодов | все в `[1_000_000, 2**31−1]`, 42 отсутствует |

### Оценка smoke-модели (A/B/C, seed 1..10, `evaluate_ppo.py`)

| Сцен | Сторона | Политика | W/D/L | trunc | win% | reward | ticks | свои потери | потери пр. | БК свои | БК пр. | contact% |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | blue-1 | maskable_ppo | 0/0/10 | 0 | 0 | −1.200 | 42.2 | 4.0 | 0.0 | 0.0 | 146.4 | 100 |
| A | blue-1 | scripted | 3/2/5 | 1 | 30 | −0.245 | 52.4 | 4.2 | 3.3 | 116.4 | 116.4 | 100 |
| A | red-1 | maskable_ppo | 0/0/10 | 0 | 0 | −1.275 | 24.8 | 5.5 | 0.0 | 0.0 | 117.6 | 100 |
| A | red-1 | scripted | 5/2/3 | 1 | 50 | 0.245 | 52.4 | 3.3 | 4.2 | 116.4 | 116.4 | 100 |
| B | blue-1 | maskable_ppo | 10/0/0 | 10 | 100 | 1.000 | 300.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0 |
| B | blue-1 | scripted | 2/1/7 | 0 | 20 | −0.570 | 38.3 | 2.9 | 1.5 | 157.2 | 158.4 | 100 |
| B | red-1 | maskable_ppo | 0/0/10 | 0 | 0 | −1.260 | 21.5 | 5.2 | 0.0 | 0.0 | 114.0 | 100 |
| B | red-1 | scripted | 7/1/2 | 0 | 70 | 0.570 | 38.3 | 1.5 | 2.9 | 158.4 | 157.2 | 100 |
| C | blue-1 | maskable_ppo | 5/0/5 | 5 | 50 | 0.000 | 173.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0 |
| C | blue-1 | scripted | 4/0/6 | 0 | 40 | −0.205 | 22.5 | 3.4 | 3.3 | 102.0 | 93.6 | 100 |
| C | red-1 | maskable_ppo | 0/0/10 | 0 | 0 | −1.190 | 33.1 | 3.8 | 0.0 | 0.0 | 112.8 | 100 |
| C | red-1 | scripted | 6/0/4 | 0 | 60 | 0.205 | 22.5 | 3.3 | 3.4 | 93.6 | 102.0 | 100 |

`rejected_actions` у smoke: 0.00 везде, кроме C/red-1 maskable_ppo (2.60);
`path_not_found` — 0.00 везде.

### Поведенческий профиль smoke-модели

Поведенческий анализ 60 эпизодов (A/B/C × 10 seed × blue-1/red-1):

| Показатель | maskable_ppo (smoke) | scripted |
|---|---:|---:|
| доля `MOVE_TO` | **100 %** | 41.9 % |
| `FIRE_AT` | **0 %** | 28.3 % |
| `WITHDRAW_TO` | 0 % | 29.6 % |
| `SET_POSTURE` | 0 % | 0.2 % |
| `HOLD` | 0 % | 0 % |
| изготовки (тики) | MOVING 87.9 %, DEFENSIVE 12.1 % | MOVING 90.3 %, DEFENSIVE 9.7 % |
| средняя награда | −0.654 | 0.000 |
| шагов на эпизод | 20.55 | 8.23 |

Политика всегда выбирает один и тот же индекс **1201** (`MOVE_TO` в клетку
`(0, 24)` у западного края), доходит до края и остаётся там, не стреляет и не
меняет изготовку. «Победы» на B/blue-1 (100 %) и C/blue-1 (50 %) — это
`truncated`-эпизоды, где исход назначен `World._compare_forces()` после 300
тиков, потому что скриптовый противник, потративший силы/уставший, оказался
слабее по эффективной силе. По сути это **вырожденная стратегия избегания
боя**, а не освоение тактики.

Динамика обучения по логам `logs/smoke_50000`:

- `monitor.csv`: средняя награда эпизода (первые 200 → последние 200 эпизодов)
  выросла с −1.171 до −0.600; средняя длина эпизода — с 6.83 до 22.05 шагов
  (агент научился дольше выживать, а не воевать);
- `metrics.json`: `train/entropy_loss` упал с −8.51 (почти равномерное
  распределение по 5008 действиям, ln 5008 ≈ 8.52) до −1.76 — политика
  коллапсировала почти в детерминированную; `explained_variance` вырос с −2.5
  до 0.56–0.72; `approx_kl` в конце ~0.001–0.006; `value_loss` 0.24–0.48.

Наблюдаемая причина вырождения согласуется с формулой награды CP3: при
`gamma=0.99`, отсутствии штрафа за время и отрицательной терминальной
награде за поражение агент максимизирует выживание (откладывает/избегает
отрицательного терминального сигнала) и получает «победы» на `truncated` за
счёт сравнения остатков сил. Это экспериментальное основание для следующей
итерации (штраф за время / отказ от зачёта `truncated`-сравнения как победы /
более плотный shaping / `ent_coef`), а не для изменения боевой механики.

## 6. Основной эксперимент 200 000 шагов (пункты 14–15)

Команда:
```powershell
.\.venv\Scripts\python.exe train.py --timesteps 200000 --scenario C --seed 42 --run-name main_200000
```

Результат (`logs/main_200000/training_summary.json`):

| Параметр | Значение |
|---|---:|
| фактических шагов | 200 192 |
| эпизодов (разных seed/карт C) | 12 034 (все seed уникальны, 42 отсутствует) |
| время обучения | 964.56 с (≈16.1 мин) |
| скорость | 207.3 шаг/с |
| чекпоинтов | 20 (`models/main_200000/checkpoints/`) |
| записей `metrics.json` | 391 (timesteps 512 … 200 192) |
| завершённых эпизодов в `monitor.csv` | 12 033 (последний не успел завершиться) |
| модель | `models/main_200000/final_model.zip` |
| диапазон seed обучения | `[1_001_867, 2_147_396_250]` (все >= 1 000 000) |

Динамика обучения (`monitor.csv`, `metrics.json`):

| Метрика | Smoke 50k | Main 200k |
|---|---:|---:|
| средняя награда эпизода (первые 200 → последние 200) | −1.171 → −0.600 | −1.171 → −0.711 |
| средняя длина эпизода, шагов | 6.83 → 22.05 | 6.83 → 22.54 (средняя за всё обучение 16.6) |
| `train/entropy_loss` | −8.51 → −1.76 | −8.51 → −3.78 (min −8.51, max −1.45) |
| `train/approx_kl` | ~0.001–0.006 в конце | 0.011 в конце (max 0.025) |
| `train/explained_variance` | 0.56–0.72 в конце | 0.40 в конце (max 0.78) |
| `train/value_loss` | 0.24–0.48 в конце | 0.040 в конце |

Эпизоды стали длиннее и награда выросла с −1.171 до ≈−0.71, но, как
показывает оценка ниже, рост награды не связан с боевой эффективностью:
политика по-прежнему не стреляет.

## 7. Оценка основной модели и сравнение со ScriptedActionSource (пункт 16)

Команда:
```powershell
.\.venv\Scripts\python.exe evaluate_ppo.py --model models/main_200000/final_model.zip ^
  --scenarios A B C --seeds 10 --seed-start 1 --json logs/eval_main_200000.json
```

Seed оценки 1..10 (`< 1_000_000`) не пересекаются с seed обучения
(`>= 1_000_000`). Модель оценена в обоих слотах: `blue-1` и `red-1`;
скриптовый baseline — `ScriptedActionSource` + `step_action` на тех же
seed/картах/сторонах.

| Сцен | Сторона | Политика | W/D/L | trunc | win% | reward | ticks | свои потери | потери пр. | БК свои | БК пр. | rejected | path_not_found | contact% | 1-й контакт |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | blue-1 | maskable_ppo | 0/0/10 | 0 | 0 | −1.210 | 42.6 | 4.20 | 0.00 | 0.0 | 139.2 | 0.00 | 0.00 | 100 | 21.0 |
| A | blue-1 | scripted | 3/2/5 | 1 | 30 | −0.245 | 52.4 | 4.20 | 3.30 | 116.4 | 116.4 | 0.00 | 0.00 | 100 | 10.0 |
| A | red-1 | maskable_ppo | 0/0/10 | 0 | 0 | −1.245 | 31.3 | 4.90 | 0.00 | 0.0 | 122.4 | 0.30 | 0.00 | 100 | 11.0 |
| A | red-1 | scripted | 5/2/3 | 1 | 50 | 0.245 | 52.4 | 3.30 | 4.20 | 116.4 | 116.4 | 0.00 | 0.00 | 100 | 10.0 |
| B | blue-1 | maskable_ppo | 0/0/10 | 0 | 0 | −1.150 | 73.7 | 3.00 | 0.00 | 0.0 | 164.4 | 0.00 | 0.00 | 100 | 55.0 |
| B | blue-1 | scripted | 2/1/7 | 0 | 20 | −0.570 | 38.3 | 2.90 | 1.50 | 157.2 | 158.4 | 0.00 | 0.00 | 100 | 12.0 |
| B | red-1 | maskable_ppo | 0/0/10 | 0 | 0 | −1.260 | 21.5 | 5.20 | 0.00 | 0.0 | 114.0 | 0.00 | 0.00 | 100 | 12.0 |
| B | red-1 | scripted | 7/1/2 | 0 | 70 | 0.570 | 38.3 | 1.50 | 2.90 | 158.4 | 157.2 | 0.00 | 0.00 | 100 | 12.0 |
| C | blue-1 | maskable_ppo | 0/4/6 | 4 | 0 | −0.620 | 153.2 | 0.40 | 0.00 | 0.0 | 13.2 | 0.10 | 0.00 | 10 | 86.0 |
| C | blue-1 | scripted | 4/0/6 | 0 | 40 | −0.205 | 22.5 | 3.40 | 3.30 | 102.0 | 93.6 | 0.00 | 0.00 | 100 | 9.4 |
| C | red-1 | maskable_ppo | 0/0/10 | 0 | 0 | −1.195 | 31.6 | 3.90 | 0.00 | 0.0 | 110.4 | 2.30 | 0.00 | 100 | 10.0 |
| C | red-1 | scripted | 6/0/4 | 0 | 60 | 0.205 | 22.5 | 3.30 | 3.40 | 93.6 | 102.0 | 0.00 | 0.00 | 100 | 9.4 |

Early break (main): у `maskable_ppo` — `done=10, new_contact=10` в A/blue-1,
A/red-1 (`+rejected_action=3`), B/blue-1, B/red-1 и C/red-1
(`+rejected_action=23`); C/blue-1 — `done=6, new_contact=1,
rejected_action=1, truncated=4`; у `scripted` — `done=10, new_contact=10`
(A: `done=9, new_contact=10, truncated=1`). Основные наблюдения:

- **MaskablePPO (200k): 0 побед во всех 6 сочетаниях сценарий × сторона**
  (0/0/10 в A, B и C/red-1; 0/4/6 в C/blue-1, где 4 ничьи — `truncated`).
  Противник ни разу не понёс потерь (`enemy_casualties = 0`), свой расход БК
  = 0 (модель не сделала ни одного выстрела). `path_not_found = 0`.
- **Scripted baseline** на тех же seed: 30 % (A/blue-1), 50 % (A/red-1),
  20 % (B/blue-1), 70 % (B/red-1), 40 % (C/blue-1), 60 % (C/red-1); наносит
  потери 1.5–4.2 бойца в среднем, расходует 94–158 БК.
- `rejected_actions`: у PPO 0.00–0.30, кроме C/red-1 — 2.30 (23 сообщения за
  10 эпизодов, early break `rejected_action=23`); у scripted — 0.00.
- `red-1` для PPO не лучше `blue-1`: модель ведёт себя пассивно в обеих
  перспективах (симметрично проваливается), значит проблема не в стороне, а в
  выученной стратегии.
- C/blue-1 у PPO: contact rate 10 % (контакт был только в 1 из 10 эпизодов,
  на 86-м тике), 6 поражений и 4 ничьи по `truncated`.

Сравнение с smoke: smoke-модель хотя бы «выигрывала» B/blue-1 и половину
C/blue-1 через `truncated`/`_compare_forces()`; после 200k шагов она
перестала и это делать (0 побед), т.е. увеличение бюджета на текущей награде
не привело к появлению огневого поведения.

## 8. Поведенческий анализ основной модели (пункт 18)

Поведенческий профиль по 60 эпизодам (A/B/C × 10 seed × blue-1/red-1,
детерминированный `predict`), скриптовый baseline — те же 60 эпизодов:

| Показатель | Smoke 50k | Main 200k | Scripted |
|---|---:|---:|---:|
| `MOVE_TO` (доля шагов) | 100.0 % | 68.5 % | 41.9 % |
| `WITHDRAW_TO` | 0.0 % | 31.5 % | 29.6 % |
| `FIRE_AT` | **0.0 %** | **0.0 %** | 28.3 % |
| `SET_POSTURE` | 0.0 % | 0.0 % | 0.2 % |
| `HOLD` | 0.0 % | 0.0 % | 0.0 % |
| изготовка `MOVING` (доля шагов) | 87.9 % | 82.8 % | 90.3 % |
| изготовка `DEFENSIVE` | 12.1 % | 17.2 % | 9.7 % |
| изготовка `PRONE` | 0.0 % | 0.0 % | 0.0 % |
| средняя награда за эпизод | −0.654 | −1.113 | 0.000 |
| шагов на эпизод | 20.55 | 12.97 | 8.23 |

По сторонам (main): `blue-1` — `MOVE_TO` 57.9 % / `WITHDRAW_TO` 42.1 %,
средняя награда −0.993; `red-1` — `MOVE_TO` 96.3 % / `WITHDRAW_TO` 3.7 %,
−1.233. На C/blue-1 `MOVE_TO` 60.3 %, `WITHDRAW_TO` 39.7 %, 91.9 % шагов в
`MOVING`; на A/blue-1 `WITHDRAW_TO` 40.4 %.

Что это означает:

1. **Политика не открывает огонь и не меняет изготовку.** Ни в одном из 60
   эпизодов не выбраны `FIRE_AT` (0 из 778 шагов main), `SET_POSTURE`, `HOLD`
   или `PRONE`. Пространство `Discrete(5008)` огромно относительно редких
   полезных действий: `FIRE_AT` — это 4 индекса из 5008, доступные только
   при контакте в пределах 12 клеток, а эпизоды длятся 5–30 шагов.
2. **Эволюция от smoke к main — «выучиться отступать», а не воевать.**
   Smoke коллапсировал в единственное `MOVE_TO` (индекс 1201, клетка (0,24))
   и «выигрывал» только за счёт `truncated`. В main выбранные действия
   разделились между `MOVE_TO` (68.5 %) и `WITHDRAW_TO` (31.5 %) — по сути,
   политика научилась убегать/
   отходить (при `WITHDRAW_TO` `World` принудительно ставит `MOVING`), но так
   и не открыл огонь. Награда за эпизод в обучении выросла (−1.171 → −0.711)
   именно за счёт выживания/отступления, а не боевого результата.
3. **Механизм вырождения согласуется с наградой CP3.** `gamma=0.99`,
   `time_penalty=0`, терминальный штраф за поражение −1: отступление и
   затягивание эпизода уменьшают приведённую величину отрицательного
   терминального сигнала; `truncated`-эпизоды с `_compare_forces()` могут
   превращаться в «победу» без боя (smoke B/blue-1 — 100 % таких побед).
   Положительный сигнал за нанесение урона слишком редок: чтобы его получить,
   нужно сначала случайно выбрать одно из 4 огневых действий.
4. **Скриптовый baseline остаётся сильным ориентиром**: он стреляет в 28.3 %
   шагов, применяет `SET_POSTURE` и `WITHDRAW_TO`, выигрывает 20–70 % в
   зависимости от сценария/стороны и наносит потери. Модель с текущей наградой
   и гиперпараметрами ему не конкурентна.

Вывод для следующей итерации (не входит в CP7 и не менялось в CP7):
проблема не в пространстве действий или боевой механике (их трогать без
новых данных не нужно), а в **исследовании и награде**. Кандидаты:
положительный shaping за выстрел/попадание или потенциальная награда за
урон; штраф за время/шаг; не засчитывать `truncated`-сравнение сил как
победу (или учитывать отдельно); `ent_coef > 0` / более длинная разведка;
имитационный warm-start от `ScriptedCommander` (behavior cloning) или
иерархическая/факторизованная политика; больше шагов и/или curriculum с
ранним сближением. Любое из этих изменений требует отдельного эксперимента
и повторного шлюза; в CP7 зафиксирован первый честный результат на текущем
`Discrete(5008)` и текущей награде.

## 9. Оптимизация производительности (пункт 17, без изменения результатов)

Первый замер показал, что обучение упирается не в сеть, а в среду:
`GameMap.reachable_cells`/`ensure_connected` при каждом `reset` карты C
(≈8–14 мс) и `find_path` (≈2–3 мс на вызов, вызывается на большинстве шагов
рандомной политики). Оптимизация не меняет боевую механику и пространство
действий:

- `simulation/map.py`:
  - `reachable_cells` обходит кэш `passable_mask()` по целочисленным id
    клеток вместо `is_passable()`/`cell_of()` на каждого соседа;
  - `is_connected` получил ранний выход при достижении цели и `bytearray`
    посещённых (без построения полного множества);
  - добавлен кэш `move_cost_mask()` (стоимость шага по клеткам); оба кэша
    сбрасываются в `invalidate_cache()` (вызывается из `set_terrain`,
    `clear_area`, `ensure_connected`);
  - `is_passable` использует кэш проходимости;
- `simulation/pathfinding.py`:
  - `find_path` читает `passable_mask`/`move_cost_mask`, хранит узлы как
    целочисленные id в списках/`bytearray` вместо словарей/множеств кортежей,
    эвристика октилей вычисляется на месте; порядок соседей и ключ очереди
    `(f, h, x, y)` сохранены — маршрут побитово совпадает с прежним;
  - `nearest_passable` читает `passable_mask` напрямую.

Проверка эквивалентности и эффект:

| Проверка | Результат |
|---|---|
| Сверка нового и старого (`git show HEAD`) `find_path`/`is_connected` на 2000 случайных парах (40 карт × 25 пар, allow_nearest True/False) | 0 расхождений |
| Независимая сверка `tester` (18 498 проверок, включая кэши и инвалидацию) | 0 расхождений |
| `find_path` × 50 на карте C | 0.328 с → 0.116 с (≈2.8×) |
| Сырой env, 512 шагов случайной политики | 5.09 с → 2.51 с (≈2×) |
| SB3 `learn` 512 шагов (2 эпохи, 2 потока) | 5.76 с → 3.24 с (≈1.8×) |
| Скорость smoke / main | 170.6 / 207.3 шаг/с |
| Зеркальный баланс 50 seed | без изменений: A 19/26/5, B 27/22/1, C 25/24/1, 0 расхождений |
| Все 366 тестов | проходят |

## 10. Тесты CP7

Всего в наборе **366 тестов: 359 быстрых + 7 медленных** (`pytest -q` по
умолчанию запускает и медленные; `pytest -q -m slow` — только 7). Уточнение к
ранним отчётам CP2–CP6: число в их рубрике «быстрых» фактически означало
полный прогон `pytest -q`, включая 7 медленных (CP6: 350 всего = 343 + 7).
CP7 добавил **16 быстрых тестов**:

`tests/test_training_env.py` (11):

- `SeedStreamWrapper`: точное совпадение последовательности seed с
  `np.random.default_rng(stream_seed).integers(1_000_000, 2**31−1, ...)`;
  воспроизводимость, разные seed на эпизод, игнорирование seed SB3 (42);
  `honor_explicit_seed=True` использует явный seed и не сдвигает поток;
  `info["episode_seed"]`, `seed_history`, `episode_index`, `last_seed`;
- разные карты C на последовательных `reset()`; воспроизводимость той же
  карты у второй обёртки с тем же `stream_seed`;
- CP5 не сломан: `TacticalEnv.reset(None)`/`World.reset(None)` хранят seed и
  карту;
- `action_masks()` обёртки;
- `TacticalEnv.step_action`: эквивалентность `step()` для `HOLD` (obs, reward,
  флаги, info, `truth_state`), сохранение inline-изготовки `MOVE_TO(PRONE)`,
  `TypeError` для не-`Action`, `RuntimeError` после завершения эпизода;
- `evaluate_source_policy` со `ScriptedActionSource`: детерминизм,
  агрегаты, обе стороны (`blue-1`, `red-1`);
- `requirements-rl.txt` (пины, `-r requirements.txt`, extra-index) и чистота
  `requirements.txt`; `models/` и `logs/` в `.gitignore`.

`tests/test_rl_training.py` (5):

- `train_agent` (64 шага, 2 rollout'а): `final_model.zip`,
  `checkpoint_32_steps.zip`/`checkpoint_64_steps.zip`, `metrics.json` (2
  записи), `monitor.csv`, `seed_history.json` (все seed >= 1 000 000, 42
  отсутствует), `training_summary.json`;
- сохранение/загрузка `MaskablePPO.load`: детерминированный `predict`,
  валидное действие по маске, форма observation (352,);
- воспроизводимость обучения: два запуска с одним seed дают одинаковые
  `seed_history`, `metrics.json` и поэлементно равные веса политики;
- `evaluate_model_and_scripted`: 4 строки (1 сценарий × 2 стороны × 2
  политики), все требуемые метрики, детерминизм повторного прогона,
  `DEFAULT_SCENARIOS == ("A","B","C")`, `DEFAULT_SIDES == ("blue-1","red-1")`,
  отказ при seed >= 1 000 000 и при отрицательных seed;
- CLI `evaluate_ppo.py` (symmetric, 1 seed, 20 тиков, JSON): exit 0, таблица,
  JSON из 4 строк.

Дополнительные проверки: `compileall` (включая `train.py`, `evaluate_ppo.py`)
— OK; `gymnasium.utils.env_checker.check_env` для `TacticalEnv` с
`observation_version=1` и `2` — OK; полный `pytest -q` — 366 passed;
`pytest -q -m slow` — 7 passed; `main.py --mirror --seeds 50` — без
изменений.

## 11. Ограничения и следующие шаги

Ограничения CP7:

- **Первый результат MaskablePPO отрицательный**: на текущей награде и
  гиперпараметрах политика не открывает огонь и не выигрывает ни одного
  сочетания сценарий × сторона у основной 200k-модели (у smoke — «победы»
  только через `truncated`/`_compare_forces()`). Пространство действий и
  боевая механика не менялись — это осознанное требование CP7.
- `requirements-rl.txt` обязателен для `train.py`/`evaluate_ppo.py` и
  RL-тестов (`pytest.importorskip` пропускает 5 RL-тестов, если SB3 не
  установлен; в данном окружении установлен).
- Обучение шло на одном окружении (DummyVecEnv, 1 поток CPU); SubprocVecEnv и
  подбор гиперпараметров не использовались.
- `SeedStreamWrapper` в тренировочном режиме намеренно нарушает
  Gymnasium-детерминизм `reset(seed)` (каждый reset — новый seed); `check_env`
  применим к `TacticalEnv` и к обёртке с `honor_explicit_seed=True`.
- `models/` и `logs/` не коммитятся (артефакты локальны).
- Кэши `GameMap` инвалидируются только методами карты; прямая запись в
  `grid` их не сбрасывает (унаследованное свойство дизайна).
- В `training_summary.json` `episodes` считает начатые эпизоды, а
  `monitor.csv` — завершённые (разница 1 в конце обучения); `fps` считается
  по запрошенным `timesteps` (200 000), а не по `actual_timesteps` (200 192).
- Self-play/мультиагентность, обмен контактами, шум обнаружения и подбор
  награды в CP7 не входили.

Рекомендуемые следующие шаги (на основании раздела 8):

1. Пересмотреть награду/условия обучения: положительный shaping за
   выстрел/попадание (или потенциальная награда за урон), штраф за время,
   не засчитывать `truncated`-сравнение сил как полноценную победу,
   `ent_coef > 0` для исследования; сравнить на одинаковых seed.
2. Проверить exploration-friendly варианты: имитационный warm-start от
   `ScriptedActionSource` (behavior cloning/предобучение), curriculum с
   ранним сближением, факторизованная/иерархическая политика — но только
   после эксперимента с наградой, без слепого изменения `Discrete(5008)`.
3. Повторить основной прогон 200k–500k с отобранной наградой и сравнить со
   скриптом на A/B/C, обе стороны, seed 1..N.
4. После получения боеспособной политики — self-play, обмен контактами, шум
   обнаружения.

## 12. Независимый аудит (`tester`)

Аудит выполнен отдельным субагентом `tester` (сеанс
`ses_d3f3702ebffeIV5WuDOw5ZYlFv`, 2026-12-29): только чтение и запуск проверок,
исходные файлы не изменялись. На момент аудита smoke 50k уже был завершён,
основной прогон `main_200000` находился в процессе (~60k/200k шагов).

**Итог: пункты 11–18 — PASS (по main-эксперименту и его анализу на момент
аудита — «в процессе», закрыто после завершения прогона), критических багов
реализации CP7 нет.**

Независимо подтверждено субагентом:

- версии: Python 3.13.1, `torch 2.16.0+cpu` (`cuda False`),
  `stable-baselines3 2.9.2`, `sb3-contrib 2.9.2`, `gymnasium 1.4.0`, `numpy
  2.5.5`; `pip check` — `No broken requirements found`; CUDA/nvidia-пакетов
  нет; `requirements-rl.txt` — только RL-зависимости, `requirements.txt` чист;
- `train.py`: временный CLI-прогон 32 шага — exit 0, 6 эпизодов, все
  артефакты (`final_model.zip`, checkpoints, `monitor.csv`, `metrics.json`,
  `seed_history.json`, `training_summary.json`) созданы;
- `SeedStreamWrapper`: `seed_history` smoke (5140 уникальных seed, 42
  отсутствует) точно совпал с `default_rng(42).integers(...)`; CP5 не сломан
  (`World.reset(None)`/`TacticalEnv.reset(None)` сохраняют seed/карту);
  карты C по разным seed различаются; `get_action_masks` через
  `DummyVecEnv(Monitor(SeedStreamWrapper))` работает;
- `evaluate_ppo.py`: загрузка модели, `deterministic=True`, обе стороны,
  A/B/C, seed-гард `< 1_000_000`, скриптовый baseline через
  `evaluate_source_policy` → `step_action`; полный прогон A/B/C × обе стороны
  × seed 1 дважды дал идентичные строки отчёта;
- `pytest -q`: 366 тестов (359 быстрых + 7 `slow`) — все прошли;
  `compileall` — OK; `check_env` для `TacticalEnv` v1/v2 — OK; сохранение/
  загрузка модели и воспроизводимость обучения подтверждены;
- эквивалентность оптимизаций `map.py`/`pathfinding.py` старой реализации из
  `git show HEAD`: **18 498 проверок, 0 расхождений** (random 50×50 seed
  1..30, random 15×15, структурные карты, `passable_mask`, `move_cost_mask`,
  `reachable_cells`, `is_connected`, `nearest_passable`, `find_path`,
  `path_cost`, инвалидация кэшей после `set_terrain`/`clear_area`/
  `ensure_connected`; генерация `GameMap.random` — 32 seed, 0 расхождений);
- эквивалентность `step_action` и `step`: 40 случайных прогонов
  (A/B/C/symmetric, seed 1..5, с противниками и без, 120 шагов) — 0
  расхождений по observation/reward/info/truth_state; отдельно проверены
  hold, set_posture, move, withdraw, FIRE_AT с early break, reward.

Замечания субагента и реакция:

1. `SeedStreamWrapper` в тренировочном режиме намеренно игнорирует
   `reset(seed)` (детерминизм `check_env` для обёртки не выполняется);
   `check_env` применим к `TacticalEnv` v1/v2 (проходит), а с
   `honor_explicit_seed=True` проходит и для обёртки — задокументировано.
2. `step_action` не синхронизировал таблицу слотов на снимке решения, в
   отличие от `step` — **исправлено после аудита** (вызывается
   `_sync_contact_slots(view)` перед кадром; для A/B/C поведение не менялось).
3. Кэши `GameMap` инвалидируются методами карты (`set_terrain`, `clear_area`,
   `ensure_connected`); прямая запись в `grid` минует инвалидацию — это
   унаследованное свойство дизайна, отмечено в ограничениях.
4. Валидация seed оценки проверяла только верхнюю границу — **исправлено
   после аудита**: отрицательные seed отклоняются в `evaluate_ppo.py` (и в
   CLI), добавлена проверка в
   `test_evaluate_model_and_scripted_both_sides_and_reproducible`.
5. Отчётность: `episodes` в `training_summary.json` считает начатые эпизоды
   (в smoke 5140), `monitor.csv` — завершённые (5139, последний не успел
   завершиться); `fps` считается по запрошенным `timesteps`, а не по
   `actual_timesteps`; число тестов в ранних отчётах включало `slow` в
   «быстрых» — уточнено в разделах 1 и 10 (366 = 359 быстрых + 7 медленных).
6. Недостающие проверки: точное сравнение последовательности seed с
   `default_rng(seed)` и несдвиг потока при `honor_explicit_seed=True` —
   **добавлены в тесты**; проверка дефолтных сценариев/сторон `evaluate_ppo`
   — добавлена.

### Повторная проверка после завершения main_200000

Тем же субагентом `tester` (только чтение и запуск проверок) выполнена
повторная независимая проверка; все четыре блока — **PASS**, критических
расхождений и багов не выявлено:

- артефакты `models/main_200000` и `logs/main_200000`: `final_model.zip`
  загружается и даёт детерминированные предсказания; 20 чекпоинтов
  (`checkpoint_10000_steps.zip` … `checkpoint_200000_steps.zip`) совпадают со
  списком в `training_summary.json`; `actual_timesteps=200192`,
  `episodes=12034`, `elapsed_seconds=964.56`, `fps=207.3`; `seed_history` —
  12034 уникальных seed, `min=1001867`, `max=2147396250`, все `>= 1_000_000`,
  42 отсутствует, последовательность точно совпала с
  `default_rng(42).integers(1_000_000, 2**31, size=12034)`; `metrics.json` —
  391 запись (512 … 200192, NaN нет); `monitor.csv` — 12033 завершённых
  эпизода;
- оценка и поведенческий анализ: в обоих eval-JSON по 12 строк полного набора
  сочетаний, `episodes=10`; повторный независимый расчёт
  `evaluate_model_and_scripted(..., seeds=range(1, 11))` для smoke и main
  **побитово совпал** с сохранёнными JSON (`rerun_matches_json True`);
  автоматическая сверка таблиц разделов 5 и 7 с JSON — **0 расхождений**;
  main PPO — 0 побед во всех 6 сочетаниях, C/blue-1 `0/4/6` (`truncated=4`),
  `enemy_casualties=0` и `own_ammo=0` во всех 6 строках PPO,
  `path_not_found=0` везде; scripted win% 30/50/20/70/40/60; данные разделов
  8 и `analysis_*.json` сверены — соответствует;
- исправления после первого аудита: `step_action` синхронизирует слоты
  (`environment/gym_env.py`), `evaluate_ppo.py` отклоняет отрицательные seed и
  seed >= 1 000 000 (функция и CLI — `returncode 2` до загрузки модели); тесты
  seed-потока проверяют точное совпадение с `default_rng` и несдвиг потока при
  `honor_explicit_seed=True`; счёт тестов и список файлов в отчёте/README
  соответствуют `git status`/фактическому сбору;
- запуски: `pytest -q` — **366 passed** (366 collected; 7 `slow`, 359
  `not slow`), `compileall` — OK, `main.py --mirror --seeds 50` — 150
  прогонов, 0 ошибок, 0 расхождений (A 19/26/5, B 27/22/1, C 25/24/1).

Мелкие текстовые замечания повторной проверки (округление длины первых 200
эпизодов `6.83`, упоминание `rejected_action=3/23` в сводке early break)
исправлены в разделах 5–7; на ключевые числа и выводы они не влияли.

## 13. Файлы

**Новые:** `environment/training_env.py`, `train.py`, `evaluate_ppo.py`,
`requirements-rl.txt`, `tests/test_training_env.py`,
`tests/test_rl_training.py`, `docs/phase2_cp7_report.md`.

**Изменённые:** `.gitignore` (`models/`, `logs/`),
`environment/gym_env.py` (`step_action`, `_run_frame`, версия наблюдения),
`environment/evaluation.py` (`evaluate_source_episode`,
`evaluate_source_policy`, общий `_evaluate_with_stepper`),
`simulation/map.py` (кэши `move_cost_mask`, быстрый `is_connected`/
`reachable_cells`), `simulation/pathfinding.py` (оптимизация `find_path`/
`nearest_passable`), `README.md`, `docs/phase2_decisions.md`,
`docs/phase2_baseline.md`. (Разрешение импорта gymnasium в
`environment/training_env.py` для `tests/test_action_space.py` и
`tests/test_gym_env.py` уже зафиксировано в CP6-коммите `a8e693a`.)

**Не менялись:** `environment/action_space.py` (пространство `Discrete(5008)`),
`simulation/combat.py`, `simulation/actions.py`, `simulation/units.py`,
`simulation/detection.py`, `simulation/world.py` (боевая механика), `ai/*`.

## 14. Воспроизведение

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-rl.txt
.\.venv\Scripts\python.exe train.py --timesteps 50000 --scenario C --seed 42 --run-name smoke_50000
.\.venv\Scripts\python.exe train.py --timesteps 200000 --scenario C --seed 42 --run-name main_200000
.\.venv\Scripts\python.exe evaluate_ppo.py --model models/main_200000/final_model.zip --scenarios A B C --seeds 10 --json logs/eval_main_200000.json
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pytest -q -m slow
```
