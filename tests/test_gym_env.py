"""Тесты Gymnasium-среды TacticalEnv (CP2)."""

from __future__ import annotations

import ast
import pathlib

import gymnasium as gym
import numpy as np
import pytest

from environment.action_source import ScriptedActionSource
from environment.action_space import action_count, action_mask
from environment.gym_env import (
    DEFAULT_CASUALTY_WEIGHT,
    DRAW_REWARD,
    EARLY_BREAK_DONE,
    EARLY_BREAK_NEW_CONTACT,
    EARLY_BREAK_REJECTED_ACTION,
    EARLY_BREAK_TARGET_LOST,
    EARLY_BREAK_TRUNCATED,
    LOSS_REWARD,
    WIN_REWARD,
    TacticalEnv,
)
from environment.observations import observation_size, observation_spec, observe
from simulation.actions import Posture
from simulation.scenarios import build_scenario
from simulation.units import SoldierStatus, SquadState
from simulation.world import Outcome

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIRE_BASE = 5004
POSTURE_BASE = 2501
# CP6: TacticalEnv по умолчанию использует observation v2 (352 признака).
OBSERVATION_V2_SIZE = observation_size(2)
assert OBSERVATION_V2_SIZE == 352
# Контактный блок v1/v2 расположен в первых 57 признаках; вычисляем смещение
# по раскладке v1, чтобы не дублировать магическое число.
CONTACT_START = sum(
    size
    for name, size in observation_spec(1)["layout"].items()
    if name != "contacts"
)


def move_index(x: int, y: int, map_size: int = 50) -> int:
    return 1 + y * map_size + x


def make_env(config, scenario_id="symmetric", seed=1, **kwargs):
    kwargs.setdefault("opponent_sources", {})
    return TacticalEnv(scenario_id, seed=seed, config=config, **kwargs)


def place_squad(env, squad_id, position):
    env.world.squads[squad_id].position = np.array(position, dtype=float)


# --- Gymnasium-интерфейс и reset --------------------------------------------


def test_gymnasium_env_checker_accepts_v2(config):
    from gymnasium.utils.env_checker import check_env

    env = TacticalEnv("A", seed=1, config=config, observation_version=2)
    env.action_space.seed(0)
    check_env(env, skip_render_check=True)


def test_spaces_match_codec_and_observation(config):
    env = TacticalEnv("A", seed=1, config=config)
    assert isinstance(env.action_space, gym.spaces.Discrete)
    assert env.action_space.n == action_count(50) == 5008
    assert isinstance(env.observation_space, gym.spaces.Box)
    assert env.observation_space.shape == (OBSERVATION_V2_SIZE,) == (352,)
    assert env.observation_space.dtype == np.float32
    assert np.all(env.observation_space.low == -1.0)
    assert np.all(env.observation_space.high == 1.0)
    assert env.observation_version == 2
    assert env.observation_spec["version"] == 2
    assert env.observation_spec["shape"] == (352,)


def test_reset_returns_valid_observation_and_info(config):
    env = make_env(config)
    obs, info = env.reset(seed=3)
    assert obs.shape == (OBSERVATION_V2_SIZE,)
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))
    assert np.all((obs >= -1.0) & (obs <= 1.0))
    assert env.world.tick == 0
    assert not hasattr(env.world, "newly_seen")  # P-13: до первого шага атрибута нет
    for key in ("ticks", "early_break", "events", "rejected_actions", "decision_tick"):
        assert key in info
    assert info["ticks"] == 0
    assert info["early_break"] == ()
    assert info["decision_tick"] == 0
    obs2, reward, terminated, truncated, step_info = env.step(0)
    assert obs2.shape == (OBSERVATION_V2_SIZE,)
    assert not terminated and not truncated
    assert "ticks" in step_info


def test_reset_accepts_options(config):
    env = make_env(config)
    obs, info = env.reset(seed=5, options={})
    assert obs.shape == (OBSERVATION_V2_SIZE,)
    assert info["decision_tick"] == 0


def test_default_frame_skip_is_decision_interval(config):
    env = TacticalEnv("symmetric", seed=1, config=config, opponent_sources={})
    assert env.frame_skip == config.decision_interval == 5
    with pytest.raises(ValueError):
        TacticalEnv("symmetric", seed=1, config=config, opponent_sources={}, frame_skip=0)
    with pytest.raises(ValueError):
        TacticalEnv("symmetric", seed=1, config=config, opponent_sources={}, frame_skip=-2)
    short = make_env(config, frame_skip=2)
    short.reset(seed=1)
    _, _, _, _, info = short.step(0)
    assert info["ticks"] == 2


def test_invalid_constructor_arguments(config):
    with pytest.raises(ValueError):
        TacticalEnv("A", seed=1, config=config, squad_id="ghost")
    with pytest.raises(ValueError):
        TacticalEnv(
            "A",
            seed=1,
            config=config,
            squad_id="red-1",
            opponent_sources={"red-1": ScriptedActionSource()},
        )
    with pytest.raises(ValueError):
        TacticalEnv(
            "A",
            seed=1,
            config=config,
            opponent_sources={"ghost": ScriptedActionSource()},
        )


@pytest.mark.parametrize("scenario_id", ["A", "B", "C", "symmetric"])
def test_env_steps_on_all_scenarios(scenario_id, config):
    env = TacticalEnv(scenario_id, seed=2, config=config)
    obs, _ = env.reset(seed=2)
    assert obs.shape == (OBSERVATION_V2_SIZE,)
    mask = env.action_masks()
    assert mask.shape == (5008,)
    assert mask.dtype == bool
    obs, reward, terminated, truncated, info = env.step(0)
    assert obs.shape == (OBSERVATION_V2_SIZE,)
    assert 1 <= info["ticks"] <= env.frame_skip
    assert isinstance(reward, float)
    assert isinstance(terminated, bool) and isinstance(truncated, bool)
    assert not (terminated and truncated)


# --- маска и действия --------------------------------------------------------


def test_action_masks_matches_codec_and_returns_copy(config):
    env = make_env(config)
    env.reset(seed=1)
    mask = env.action_masks()
    assert mask.shape == (action_count(50),)
    assert mask.dtype == bool
    expected = action_mask(env.world.view_for("blue-1"))
    assert np.array_equal(mask, expected)
    assert mask[0]
    assert mask[POSTURE_BASE:POSTURE_BASE + 3].all()
    assert not mask[FIRE_BASE:].any()
    mask[:] = False
    assert env.action_masks()[0]


def test_full_frame_and_info_keys(config):
    env = make_env(config)
    env.reset(seed=1)
    obs, reward, terminated, truncated, info = env.step(0)
    assert info["ticks"] == env.frame_skip == 5
    assert info["early_break"] == ()
    assert info["decision_tick"] == 0
    assert info["events"] == []
    assert info["rejected_actions"] == {}
    assert reward == 0.0
    assert not terminated and not truncated
    assert np.array_equal(
        obs,
        observe(
            env.world.view_for("blue-1"),
            version=2,
            contact_slots=env.contact_slots.slot_contacts(
                env.world.view_for("blue-1")
            ),
        ),
    )
    # Второй шаг принимает решение уже на тике 5.
    _, _, _, _, info2 = env.step(0)
    assert info2["decision_tick"] == 5
    assert info2["ticks"] == 5


def test_move_to_is_sent_once_and_reduces_astar_calls(config, monkeypatch):
    import simulation.world as world_module

    original = world_module.find_path
    calls = []

    def counting_find_path(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(world_module, "find_path", counting_find_path)
    env = make_env(config)
    env.reset(seed=1)
    blue = env.world.squads["blue-1"]
    start_x = float(blue.position[0])
    _, _, _, _, info = env.step(move_index(30, 25))
    assert info["ticks"] == 5
    assert info["early_break"] == ()
    assert len(calls) == 1  # не 5: маршрут отправлен один раз за кадр
    assert float(blue.position[0]) > start_x + 4.0


def test_set_posture_is_sent_once_and_prone_persists(config):
    env = make_env(config)
    env.reset(seed=1)
    blue = env.world.squads["blue-1"]
    _, _, _, _, info = env.step(POSTURE_BASE + int(Posture.PRONE))
    assert info["ticks"] == 5 and info["early_break"] == ()
    assert blue.posture is Posture.PRONE
    start = blue.position.copy()
    _, _, _, _, info = env.step(move_index(6, 45))
    assert info["ticks"] == 5
    assert blue.posture is Posture.PRONE
    travelled = float(blue.distance_to(start))
    assert 0.5 < travelled < 2.0  # PRONE медленный, изготовка сохранилась


def test_fire_at_repeats_every_tick(config):
    env = make_env(config)
    env.reset(seed=1)
    place_squad(env, "red-1", (15.0, 25.0))
    obs, _, _, _, info = env.step(0)
    assert info["ticks"] == 1
    assert info["early_break"] == (EARLY_BREAK_NEW_CONTACT,)
    assert obs[CONTACT_START] == pytest.approx(1.0)  # слот контакта 0 в наблюдении
    assert env.action_masks()[FIRE_BASE:].tolist() == [True, False, False, False]

    blue = env.world.squads["blue-1"]
    red = env.world.squads["red-1"]
    ammo_before = blue.ammo
    _, reward, terminated, truncated, info = env.step(FIRE_BASE)
    assert info["ticks"] == 5
    assert info["early_break"] == ()
    assert not terminated and not truncated
    assert blue.ammo == pytest.approx(ammo_before - 5 * config.ammo_per_burst)
    assert reward == pytest.approx(red.casualty_count * DEFAULT_CASUALTY_WEIGHT)


def test_invalid_action_raises_without_advancing(config):
    env = make_env(config)
    env.reset(seed=1)
    for index in (-1, FIRE_BASE, env.action_space.n):
        with pytest.raises(ValueError):
            env.step(index)
    assert env.world.tick == 0


# --- early break -------------------------------------------------------------


def test_new_contact_breaks_frame_early_and_does_not_thrash(config):
    env = make_env(config)
    env.reset(seed=1)
    place_squad(env, "red-1", (25.0, 25.0))
    obs, _, terminated, truncated, info = env.step(move_index(30, 25))
    assert not terminated and not truncated
    assert info["ticks"] < env.frame_skip
    assert info["early_break"] == (EARLY_BREAK_NEW_CONTACT,)
    assert obs[CONTACT_START] == pytest.approx(1.0)
    assert [c.squad_id for c in env.world.view_for("blue-1").visible_contacts()] == ["red-1"]

    # Тот же контакт уже известен на следующем решении — дребезга нет.
    _, _, _, _, info2 = env.step(0)
    assert info2["ticks"] == env.frame_skip
    assert EARLY_BREAK_NEW_CONTACT not in info2["early_break"]


def test_target_lost_breaks_frame_early(config):
    env = make_env(config)
    env.reset(seed=1)
    place_squad(env, "red-1", (15.0, 25.0))
    _, _, _, _, info = env.step(0)
    assert info["early_break"] == (EARLY_BREAK_NEW_CONTACT,)

    # Цель уходит из видимости, контакт вот-вот устареет (age == contact_memory).
    blue = env.world.squads["blue-1"]
    place_squad(env, "red-1", (45.0, 45.0))
    blue.contacts["red-1"].last_seen_tick = env.world.tick - config.contact_memory

    _, _, _, _, info = env.step(FIRE_BASE)
    assert info["ticks"] == 1
    assert EARLY_BREAK_TARGET_LOST in info["early_break"]
    assert EARLY_BREAK_REJECTED_ACTION in info["early_break"]
    assert "blue-1" in info["rejected_actions"]


def test_rejected_action_breaks_frame_early(config):
    env = make_env(config)
    env.reset(seed=1)
    place_squad(env, "red-1", (19.0, 25.0))  # 13 клеток: виден, но вне engage_range
    _, _, _, _, info = env.step(0)
    assert info["ticks"] == 1
    assert info["early_break"] == (EARLY_BREAK_NEW_CONTACT,)
    assert not env.action_masks()[FIRE_BASE:].any()

    _, reward, terminated, truncated, info = env.step(FIRE_BASE)
    assert not terminated and not truncated
    assert info["ticks"] == 1
    assert info["early_break"] == (EARLY_BREAK_REJECTED_ACTION,)
    assert "вне дальности" in " ".join(info["rejected_actions"]["blue-1"])
    assert reward == 0.0


def test_done_breaks_frame_and_terminated(config):
    env = make_env(config)
    env.reset(seed=1)
    red = env.world.squads["red-1"]
    red.state = SquadState.ROUTED
    red.morale = 0.0
    _, reward, terminated, truncated, info = env.step(0)
    assert terminated and not truncated
    assert env.world.outcome is Outcome.FRIENDLY_WIN
    assert info["ticks"] == 1
    assert info["early_break"] == (EARLY_BREAK_DONE,)
    assert reward == pytest.approx(WIN_REWARD)
    with pytest.raises(RuntimeError):
        env.step(0)
    _, info = env.reset(seed=1)
    assert info["decision_tick"] == 0
    _, _, terminated, _, _ = env.step(0)
    assert not terminated


def test_truncated_breaks_frame_and_requires_reset(config):
    env = make_env(config, max_ticks=3)
    env.reset(seed=1)
    assert env.world.max_ticks == 3
    _, reward, terminated, truncated, info = env.step(0)
    assert not terminated and truncated
    assert env.world.outcome is Outcome.DRAW
    assert info["ticks"] == 3
    assert info["early_break"] == (EARLY_BREAK_TRUNCATED,)
    assert reward == pytest.approx(DRAW_REWARD)
    with pytest.raises(RuntimeError):
        env.step(0)
    env.reset(seed=1)
    assert env.world.tick == 0 and not env.world.truncated
    _, _, terminated2, truncated2, info2 = env.step(0)
    assert not terminated2 and truncated2
    assert info2["ticks"] == 3


# --- reset, детерминизм, утечки, границы слоёв ------------------------------


def _rollout(env, actions, seed):
    obs, _ = env.reset(seed=seed)
    trace = [obs.tobytes()]
    for action in actions:
        obs, reward, terminated, truncated, info = env.step(action)
        trace.append(
            (
                obs.tobytes(),
                reward,
                terminated,
                truncated,
                info["ticks"],
                info["early_break"],
                info["decision_tick"],
                tuple(info["events"]),
            )
        )
        if terminated or truncated:
            break
    return trace


def test_reset_is_reproducible_with_scripted_opponent(config):
    actions = [move_index(30, 25), move_index(30, 25), 0, 0, 0, 0]
    env = TacticalEnv("A", seed=7, config=config)  # противник скриптовый по умолчанию
    first = _rollout(env, actions, seed=7)
    second = _rollout(env, actions, seed=7)
    assert first == second
    fresh = TacticalEnv("A", seed=7, config=config)
    assert _rollout(fresh, actions, seed=7) == first
    assert env.world.seed == 7
    env.reset(seed=8)
    assert env.world.seed == 8 and env.world.tick == 0


def test_hidden_opponent_movement_does_not_change_observation_or_mask(config):
    env_a = make_env(config, frame_skip=1)
    env_b = make_env(config, frame_skip=1)
    env_a.reset(seed=1)
    env_b.reset(seed=1)
    place_squad(env_b, "red-1", (45.0, 30.0))  # скрытое перемещение противника
    obs_a, reward_a, terminated_a, truncated_a, info_a = env_a.step(0)
    obs_b, reward_b, terminated_b, truncated_b, info_b = env_b.step(0)
    assert np.array_equal(obs_a, obs_b)
    assert reward_a == reward_b
    assert terminated_a == terminated_b and truncated_a == truncated_b
    assert info_a == info_b
    assert np.array_equal(env_a.action_masks(), env_b.action_masks())
    assert env_a.world.squads["red-1"].position[0] != env_b.world.squads["red-1"].position[0]


def test_scripted_opponent_acts_by_default(config):
    env = TacticalEnv("A", seed=1, config=config)
    assert list(env.opponent_sources) == ["red-1"]
    assert isinstance(env.opponent_sources["red-1"], ScriptedActionSource)
    env.reset(seed=1)
    red = env.world.squads["red-1"]
    start_x = float(red.position[0])
    for _ in range(3):
        _, _, terminated, truncated, _ = env.step(0)
        if terminated or truncated:
            break
    assert float(red.position[0]) < start_x - 10.0


def test_empty_opponent_sources_make_opponent_idle(config):
    env = make_env(config)
    env.reset(seed=1)
    red = env.world.squads["red-1"]
    start = red.position.copy()
    env.step(0)
    assert np.array_equal(red.position, start)


def test_env_does_not_use_newly_seen(config):
    source = (ROOT / "environment" / "gym_env.py").read_text(encoding="utf-8")
    assert "newly_seen" not in source
    env = make_env(config)
    env.reset(seed=1)
    assert not hasattr(env.world, "newly_seen")
    env.step(0)
    # После reset атрибут от прошлого эпизода не должен влиять на среду.
    env.reset(seed=1)
    env.world.newly_seen = {"fake": ["red-1"]}
    _, _, _, _, info = env.step(0)
    assert info["ticks"] == env.frame_skip
    assert info["early_break"] == ()


# --- награда -----------------------------------------------------------------


def test_reward_zero_when_idle(config):
    env = make_env(config)
    env.reset(seed=1)
    _, reward, terminated, truncated, _ = env.step(0)
    assert reward == 0.0
    assert not terminated and not truncated


def test_terminal_reward_win_loss_draw(config):
    # Победа.
    env = make_env(config)
    env.reset(seed=1)
    red = env.world.squads["red-1"]
    red.state = SquadState.ROUTED
    red.morale = 0.0
    _, reward, terminated, truncated, _ = env.step(0)
    assert terminated and not truncated
    assert reward == pytest.approx(WIN_REWARD)

    # Поражение.
    env.reset(seed=1)
    blue = env.world.squads["blue-1"]
    blue.state = SquadState.ROUTED
    blue.morale = 0.0
    _, reward, terminated, truncated, _ = env.step(0)
    assert terminated and not truncated
    assert env.world.outcome is Outcome.ENEMY_WIN
    assert reward == pytest.approx(LOSS_REWARD)

    # Ничья: обе стороны уничтожены до шага.
    env.reset(seed=1)
    for squad in env.world.squads.values():
        for soldier in squad.soldiers:
            soldier.status = SoldierStatus.KILLED
        squad.state = SquadState.DESTROYED
    _, reward, terminated, truncated, _ = env.step(0)
    assert terminated and not truncated
    assert env.world.outcome is Outcome.DRAW
    assert reward == pytest.approx(DRAW_REWARD)


def test_casualty_reward_shaping(config):
    env = make_env(config)
    env.reset(seed=1)
    place_squad(env, "red-1", (15.0, 25.0))
    env.step(0)  # обнаружение контакта
    red = env.world.squads["red-1"]
    start_casualties = red.casualty_count
    total_reward = 0.0
    terminated = False
    for _ in range(3):
        _, reward, terminated, truncated, _ = env.step(FIRE_BASE)
        total_reward += reward
        if terminated or truncated:
            break
    enemy_losses = red.casualty_count - start_casualties
    assert enemy_losses > 0
    # Противник бездействует: возможен только выигрыш (или продолжение),
    # поэтому к сумме потерь добавляется WIN_REWARD при завершении.
    expected = enemy_losses * DEFAULT_CASUALTY_WEIGHT + (WIN_REWARD if terminated else 0.0)
    assert total_reward == pytest.approx(expected)
    assert total_reward > 0.0


# --- границы слоёв ------------------------------------------------------------


def _imported_modules(path: pathlib.Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


def test_gymnasium_import_only_in_gym_env():
    gym_files = set()
    paths = [ROOT / "main.py", ROOT / "runner.py"]
    for package in ("environment", "simulation", "ai"):
        paths.extend((ROOT / package).glob("*.py"))
    for path in paths:
        roots = {module.split(".")[0] for module in _imported_modules(path)}
        assert "stable_baselines3" not in roots, path.name
        if "gymnasium" in roots:
            gym_files.add(path.name)
    # CP7: gymnasium также импортирует environment/training_env.py
    # (SeedStreamWrapper — gym.Wrapper для воспроизводимого потока seed).
    assert "gym_env.py" in gym_files
    assert gym_files <= {"gym_env.py", "training_env.py"}


def test_gym_env_does_not_import_director():
    modules = _imported_modules(ROOT / "environment" / "gym_env.py")
    modules |= _imported_modules(ROOT / "environment" / "action_source.py")
    assert not any(module.startswith("ai.director") for module in modules)
    assert not any(module.startswith("stable_baselines3") for module in modules)
    assert "gymnasium" not in {
        module.split(".")[0] for module in _imported_modules(ROOT / "environment" / "action_source.py")
    }
