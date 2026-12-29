"""CP8: компоненты награды, terminated/truncated и метрики политики."""

from __future__ import annotations

import math

import numpy as np
import pytest

from environment.action_source import ScriptedActionSource
from environment.action_space import (
    action_count,
    action_kind_from_index,
)
from environment.evaluation import (
    EpisodeMetrics,
    EvaluationReport,
    evaluate_episode,
    evaluate_policy,
    hold_policy,
)
from environment.gym_env import TacticalEnv
from environment.rewards import (
    CP8_A_CONFIG,
    CP8_B_CONFIG,
    CP8_C_CONFIG,
    CP8_D_CONFIG,
    REWARD_PRESETS,
    RewardBreakdown,
    RewardConfig,
    RewardModel,
    get_reward_preset,
)
from simulation.actions import ActionType
from simulation.scenarios import build_scenario
from simulation.units import Side, SquadState
from simulation.world import Outcome


# --- RewardConfig / пресеты --------------------------------------------------


def test_cp8_reward_config_defaults_presets_and_to_dict():
    cfg = RewardConfig()
    assert cfg.win_reward == 1.0
    assert cfg.draw_reward == 0.0
    assert cfg.loss_reward == -1.0
    assert cfg.casualty_weight == 0.05
    assert cfg.hold_progress_weight == 0.0
    assert cfg.time_penalty == 0.0
    assert cfg.enemy_casualty_weight is None
    assert cfg.own_casualty_weight is None
    assert cfg.ammo_cost == 0.0
    assert cfg.objective_progress_weight == 0.0
    assert cfg.resolved_enemy_casualty_weight == 0.05
    assert cfg.resolved_own_casualty_weight == 0.05
    data = cfg.to_dict()
    assert set(data) == {
        "win_reward",
        "draw_reward",
        "loss_reward",
        "casualty_weight",
        "hold_progress_weight",
        "time_penalty",
        "enemy_casualty_weight",
        "own_casualty_weight",
        "ammo_cost",
        "objective_progress_weight",
    }
    assert data["enemy_casualty_weight"] is None

    assert CP8_A_CONFIG == cfg
    assert CP8_B_CONFIG.enemy_casualty_weight == 0.15
    assert CP8_B_CONFIG.own_casualty_weight == 0.10
    assert CP8_B_CONFIG.ammo_cost == 0.001
    assert CP8_B_CONFIG.resolved_enemy_casualty_weight == 0.15
    assert CP8_B_CONFIG.resolved_own_casualty_weight == 0.10
    assert CP8_C_CONFIG.hold_progress_weight == 0.10
    assert CP8_C_CONFIG.objective_progress_weight == 0.25
    assert CP8_D_CONFIG.time_penalty == 0.002
    assert set(REWARD_PRESETS) == {"default", "cp8_a", "cp8_b", "cp8_c", "cp8_d"}
    assert get_reward_preset("CP8_D").config == CP8_D_CONFIG
    with pytest.raises(ValueError):
        get_reward_preset("nope")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ammo_cost": -0.001},
        {"objective_progress_weight": -0.1},
        {"enemy_casualty_weight": -0.1},
        {"own_casualty_weight": float("nan")},
        {"enemy_casualty_weight": True},
        {"own_casualty_weight": "0.1"},
        {"ammo_cost": float("inf")},
    ],
)
def test_cp8_reward_config_rejects_bad_new_fields(kwargs):
    with pytest.raises(ValueError):
        RewardConfig(**kwargs)


def test_cp8_reward_model_asymmetric_weights_ammo_and_sum():
    model = RewardModel(
        RewardConfig(
            enemy_casualty_weight=0.15,
            own_casualty_weight=0.10,
            ammo_cost=0.001,
            hold_progress_weight=0.10,
            time_penalty=0.002,
        )
    )
    tick = model.tick_breakdown(
        own_casualties_delta=1,
        enemy_casualties_delta=3,
        own_ammo_spent=24.0,
        hold_progress_delta=5,
        ticks=5,
    )
    assert tick.casualties == pytest.approx(0.45 - 0.10)
    assert tick.ammo == pytest.approx(-0.024)
    assert tick.hold_progress == pytest.approx(0.5)
    assert tick.time == pytest.approx(-0.010)
    assert tick.objective_progress == 0.0
    assert tick.terminal == 0.0
    assert tick.total == pytest.approx(0.35 - 0.024 + 0.5 - 0.010)
    assert sum(v for k, v in tick.to_dict().items() if k != "total") == pytest.approx(
        tick.total
    )
    # Отрицательный «расход» не превращается в положительную награду.
    refill = model.tick_breakdown(own_ammo_spent=-100.0, ticks=0)
    assert refill.ammo == 0.0
    assert refill.total == 0.0
    # Сложение всех компонентов, включая новые.
    total = tick + RewardBreakdown(objective_progress=0.12, terminal=1.0)
    assert total.to_dict() == {
        "total": pytest.approx(tick.total + 1.12),
        "casualties": pytest.approx(tick.casualties),
        "ammo": pytest.approx(tick.ammo),
        "hold_progress": pytest.approx(tick.hold_progress),
        "objective_progress": pytest.approx(0.12),
        "time": pytest.approx(tick.time),
        "terminal": pytest.approx(1.0),
    }


@pytest.mark.parametrize(
    "field",
    [
        "win_reward",
        "draw_reward",
        "loss_reward",
        "casualty_weight",
        "hold_progress_weight",
        "time_penalty",
        "ammo_cost",
        "objective_progress_weight",
    ],
)
@pytest.mark.parametrize("bad", [None, True, float("nan")])
def test_cp8_reward_config_rejects_non_numeric_core_fields(field, bad):
    with pytest.raises(ValueError):
        RewardConfig(**{field: bad})


@pytest.mark.parametrize("field", ["enemy_casualty_weight", "own_casualty_weight"])
@pytest.mark.parametrize("bad", [True, float("nan"), float("inf")])
def test_cp8_reward_config_rejects_bad_optional_weights(field, bad):
    with pytest.raises(ValueError):
        RewardConfig(**{field: bad})


def test_cp8_hold_progress_oscillation_nets_zero_and_negative_ticks_rejected():
    model = RewardModel(RewardConfig(hold_progress_weight=0.1, time_penalty=0.002))
    up = model.tick_breakdown(hold_progress_delta=3)
    down = model.tick_breakdown(hold_progress_delta=-3)
    assert up.hold_progress == pytest.approx(0.3)
    assert down.hold_progress == pytest.approx(-0.3)
    assert (up + down).hold_progress == pytest.approx(0.0)
    with pytest.raises(ValueError):
        model.tick_breakdown(ticks=-1)


# --- terminated / truncated --------------------------------------------------


def _truncated_env(config, *, friendly_size, enemy_size, reward_config=None, gamma=0.99):
    world = build_scenario(
        "symmetric",
        config=config,
        friendly_size=friendly_size,
        enemy_size=enemy_size,
        max_ticks=1,
    )
    return TacticalEnv(
        "symmetric",
        config=config,
        world=world,
        opponent_sources={},
        frame_skip=1,
        reward_config=reward_config,
        gamma=gamma,
    )


def test_cp8_truncated_compare_forces_win_gives_no_terminal_reward_or_win(config):
    env = _truncated_env(config, friendly_size=10, enemy_size=1)
    env.reset(seed=1)
    _, reward, terminated, truncated, info = env.step(0)
    assert not terminated and truncated
    assert env.world.outcome is Outcome.FRIENDLY_WIN  # compare_forces
    assert info["termination_reason"] == "time_limit"
    assert info["reward_breakdown"]["terminal"] == 0.0
    assert reward == 0.0
    assert info["early_break"] == ("truncated",)

    metrics = evaluate_episode(env, hold_policy, seed=1, policy_name="hold")
    assert metrics.terminated is False
    assert metrics.truncated is True
    assert metrics.outcome is Outcome.FRIENDLY_WIN
    assert metrics.result == "truncated"
    assert metrics.termination_reason == "time_limit"
    assert metrics.reward_terminal == 0.0
    assert metrics.total_reward == 0.0

    report = evaluate_policy(env, hold_policy, seeds=[1, 2], policy_name="hold")
    assert report.wins == 0
    assert report.draws == 0
    assert report.losses == 0
    assert report.truncated_count == 2
    assert report.terminated_count == 0
    assert report.truncation_rate == 1.0
    assert report.win_rate == 0.0
    summary = report.summary()
    assert summary["wins"] + summary["draws"] + summary["losses"] + summary["truncated"] == 2


def test_cp8_truncated_compare_forces_loss_gives_no_loss_reward_or_loss(config):
    env = _truncated_env(config, friendly_size=1, enemy_size=10)
    env.reset(seed=1)
    _, reward, terminated, truncated, info = env.step(0)
    assert not terminated and truncated
    assert env.world.outcome is Outcome.ENEMY_WIN
    assert info["termination_reason"] == "time_limit"
    assert info["reward_breakdown"]["terminal"] == 0.0
    assert reward == 0.0

    metrics = evaluate_episode(env, hold_policy, seed=1, policy_name="hold")
    assert metrics.result == "truncated"
    assert metrics.reward_terminal == 0.0
    assert metrics.total_reward == 0.0
    report = evaluate_policy(env, hold_policy, seeds=[1], policy_name="hold")
    assert report.wins == 0 and report.draws == 0 and report.losses == 0
    assert report.truncated_count == 1


def test_cp8_dummy_vec_env_marks_truncated_for_sb3_bootstrap(config):
    """SB3 DummyVecEnv видит TimeLimit.truncated и terminal_observation.

    Значит, bootstrap стоимости выполняется силами SB3 (OnPolicyAlgorithm),
    а наша среда не добавляет терминальную награду на truncated.
    """
    pytest.importorskip("stable_baselines3")
    from stable_baselines3.common.vec_env import DummyVecEnv

    env = _truncated_env(config, friendly_size=10, enemy_size=1)
    vec_env = DummyVecEnv([lambda: env])
    try:
        vec_env.reset()
        _, rewards, dones, infos = vec_env.step(np.array([0]))
        assert bool(dones[0]) is True
        assert infos[0]["TimeLimit.truncated"] is True
        assert "terminal_observation" in infos[0]
        assert infos[0]["termination_reason"] == "time_limit"
        assert float(rewards[0]) == 0.0
    finally:
        vec_env.close()


def test_cp8_natural_termination_still_pays_terminal_reward(config):
    reward_config = RewardConfig(win_reward=2.5, draw_reward=0.25, loss_reward=-2.5)
    world = build_scenario("symmetric", config=config, max_ticks=100)
    env = TacticalEnv(
        "symmetric",
        config=config,
        world=world,
        opponent_sources={},
        frame_skip=1,
        reward_config=reward_config,
    )
    env.reset(seed=1)
    red = env.world.squads["red-1"]
    red.state = SquadState.ROUTED
    red.morale = 0.0
    _, reward, terminated, truncated, info = env.step(0)
    assert terminated and not truncated
    assert env.world.outcome is Outcome.FRIENDLY_WIN
    assert info["termination_reason"] == "natural"
    assert info["reward_breakdown"]["terminal"] == pytest.approx(2.5)
    assert reward == pytest.approx(2.5)

    # В оценочном цикле reset() пересоздаёт мир, поэтому «подставляем» отход
    # противника политикой непосредственно перед шагом.
    env2 = TacticalEnv(
        "symmetric",
        config=config,
        world=build_scenario("symmetric", config=config, max_ticks=100),
        opponent_sources={},
        frame_skip=1,
        reward_config=reward_config,
    )

    def route_policy(observation, action_mask):
        enemy = env2.world.squads["red-1"]
        enemy.state = SquadState.ROUTED
        enemy.morale = 0.0
        return 0

    metrics = evaluate_episode(env2, route_policy, seed=1, policy_name="route")
    assert metrics.terminated and not metrics.truncated
    assert metrics.result == "win"
    assert metrics.termination_reason == "natural"
    assert metrics.total_reward == pytest.approx(2.5)


def test_cp8_report_counts_truncated_separately_from_wdl():
    def ep(result: str, outcome: Outcome, *, terminated: bool, truncated: bool, reward: float):
        return EpisodeMetrics(
            seed=1,
            scenario_id="A",
            policy_name="test",
            steps=1,
            ticks=1,
            outcome=outcome,
            result=result,
            terminated=terminated,
            truncated=truncated,
            total_reward=reward,
            reward_casualties=0.0,
            reward_hold_progress=0.0,
            reward_time=0.0,
            reward_terminal=0.0,
            own_casualties=0,
            enemy_casualties=0,
            own_ammo_spent=0.0,
            enemy_ammo_spent=0.0,
            first_contact_tick=None,
            max_contacts=0,
        )

    report = EvaluationReport(
        scenario_id="A",
        policy_name="test",
        episodes=(
            ep("win", Outcome.FRIENDLY_WIN, terminated=True, truncated=False, reward=1.0),
            ep("loss", Outcome.ENEMY_WIN, terminated=True, truncated=False, reward=-1.0),
            ep("draw", Outcome.DRAW, terminated=True, truncated=False, reward=0.0),
            ep("truncated", Outcome.FRIENDLY_WIN, terminated=False, truncated=True, reward=0.0),
        ),
    )
    assert (report.wins, report.draws, report.losses) == (1, 1, 1)
    assert report.truncated_count == 1
    assert report.terminated_count == 3
    assert report.win_rate == pytest.approx(0.25)
    assert report.truncation_rate == pytest.approx(0.25)
    summary = report.summary()
    assert summary["episodes"] == 4
    assert (
        summary["wins"] + summary["draws"] + summary["losses"] + summary["truncated"]
        == 4
    )


# --- бой, БК, «нет награды за выстрел» --------------------------------------


def test_cp8_fire_without_effect_has_no_positive_reward(config):
    # Lethality=0: валидный FIRE_AT по видимой цели не наносит потерь и не
    # тратит БК (expected_losses=0), значит и награды быть не должно.
    no_leth = config.with_overrides(lethality=0.0)
    env = TacticalEnv(
        "symmetric",
        seed=1,
        config=no_leth,
        squad_id="blue-1",
        opponent_sources={},
        frame_skip=1,
        max_ticks=50,
        reward_config=RewardConfig(
            enemy_casualty_weight=0.15,
            own_casualty_weight=0.10,
            ammo_cost=0.001,
        ),
    )
    env.reset(seed=1)
    red = env.world.squads["red-1"]
    red.position = np.array([15.0, 25.0])
    env.step(0)  # обнаружение и контакт, без выстрела
    mask = env.action_masks()
    fire_base = action_count(config.map_size) - 4
    valid_fire = [idx for idx in range(fire_base, fire_base + 4) if mask[idx]]
    assert valid_fire, "цель в радиусе поражения должна давать валидный FIRE_AT"
    ammo_before = float(env.world.squads["blue-1"].ammo)
    enemy_before = env.world.squads["red-1"].casualty_count
    _, reward, terminated, truncated, info = env.step(valid_fire[0])
    assert not terminated and not truncated
    assert float(env.world.squads["blue-1"].ammo) == pytest.approx(ammo_before)
    assert env.world.squads["red-1"].casualty_count == enemy_before
    assert info["reward_breakdown"]["casualties"] == 0.0
    assert info["reward_breakdown"]["ammo"] == 0.0
    assert reward == 0.0


def test_cp8_ammo_cost_is_negative_and_fire_without_target_is_rejected(config):
    model = RewardModel(RewardConfig(enemy_casualty_weight=0.15, ammo_cost=0.001))
    shot = model.tick_breakdown(own_ammo_spent=12.0)
    assert shot.casualties == 0.0
    assert shot.ammo == pytest.approx(-0.012)
    assert shot.total == pytest.approx(-0.012)
    assert shot.total < 0.0

    env = TacticalEnv(
        "symmetric",
        seed=1,
        config=config,
        opponent_sources={},
        frame_skip=1,
        max_ticks=50,
        reward_config=RewardConfig(ammo_cost=0.001),
    )
    env.reset(seed=1)
    red = env.world.squads["red-1"]
    red.position = np.array([45.0, 45.0])  # вне видимости
    # FIRE_AT по невидимой цели отклоняется миром, награды быть не должно.
    from simulation.actions import Action

    _, reward, _, _, info = env.step_action(Action.fire_at("red-1"))
    assert "rejected_action" in info["early_break"]
    assert info["rejected_actions"]
    assert reward == 0.0
    assert info["reward_breakdown"]["terminal"] == 0.0


def test_cp8_integration_breakdown_matches_actual_deltas_no_double_count(config):
    reward_config = CP8_D_CONFIG
    env = TacticalEnv(
        "B",
        seed=1,
        config=config,
        squad_id="blue-1",
        frame_skip=5,
        max_ticks=100,
        reward_config=reward_config,
    )
    source = ScriptedActionSource()
    obs, info = env.reset(seed=1)
    source.reset(seed=1)
    total_reward = 0.0
    breakdown_sums = {
        "casualties": 0.0,
        "ammo": 0.0,
        "hold_progress": 0.0,
        "objective_progress": 0.0,
        "time": 0.0,
        "terminal": 0.0,
    }
    discounted_objective_progress = 0.0
    ticks = 0
    steps = 0
    terminated = truncated = False
    while True:
        view = env.world.view_for("blue-1")
        action = source.select(view)
        obs, reward, terminated, truncated, info = env.step_action(action)
        breakdown = info["reward_breakdown"]
        discounted_objective_progress += (0.99**steps) * float(
            breakdown["objective_progress"]
        )
        steps += 1
        ticks += int(info["ticks"])
        total_reward += float(reward)
        assert reward == pytest.approx(breakdown["total"])
        assert breakdown["total"] == pytest.approx(
            sum(breakdown[key] for key in breakdown_sums)
        )
        for key in breakdown_sums:
            breakdown_sums[key] += float(breakdown[key])
        if terminated or truncated:
            break
    assert steps > 1, "эпизод должен быть содержательным"
    own_side = env.world.squads["blue-1"].side
    enemy_side = Side.ENEMY if own_side is Side.FRIENDLY else Side.FRIENDLY
    own_cas = sum(
        s.casualty_count for s in env.world.squads.values() if s.side is own_side
    )
    enemy_cas = sum(
        s.casualty_count for s in env.world.squads.values() if s.side is enemy_side
    )
    own_ammo_spent = 400.0 - float(env.world.squads["blue-1"].ammo)
    assert breakdown_sums["casualties"] == pytest.approx(
        enemy_cas * 0.15 - own_cas * 0.10
    )
    assert breakdown_sums["ammo"] == pytest.approx(-0.001 * own_ammo_spent)
    assert breakdown_sums["time"] == pytest.approx(-0.002 * ticks)
    assert total_reward == pytest.approx(sum(breakdown_sums.values()))
    if terminated:
        win_outcome = (
            Outcome.FRIENDLY_WIN if own_side is Side.FRIENDLY else Outcome.ENEMY_WIN
        )
        if env.world.outcome is win_outcome:
            expected_terminal = 1.0
        elif env.world.outcome is Outcome.DRAW:
            expected_terminal = 0.0
        else:
            expected_terminal = -1.0
        assert breakdown_sums["terminal"] == pytest.approx(expected_terminal)
        # Potential-based shaping: дисконтированная сумма по естественному
        # эпизоду равна gamma^T*phi(s_T) - phi(s_0) = 0.
        assert discounted_objective_progress == pytest.approx(0.0, abs=1e-9)
    else:
        assert truncated
        assert breakdown_sums["terminal"] == 0.0


# --- potential-based shaping ------------------------------------------------


def test_cp8_objective_potential_and_shaping_formula():
    model = RewardModel(RewardConfig(objective_progress_weight=0.25))
    assert model.objective_potential(37.0, 37.0) == pytest.approx(0.0)
    assert model.objective_potential(0.0, 37.0) == pytest.approx(0.25)
    assert model.objective_potential(18.5, 37.0) == pytest.approx(0.125)
    assert model.objective_potential(100.0, 37.0) == pytest.approx(0.0)  # clamp
    assert model.objective_potential(None, 37.0) == 0.0
    assert model.objective_potential(1.0, 0.0) == 0.0
    assert RewardModel(RewardConfig()).objective_potential(0.0, 37.0) == 0.0
    assert model.objective_shaping(0.05, 0.10, 0.99) == pytest.approx(
        0.99 * 0.10 - 0.05
    )


def test_cp8_shaping_does_not_reward_standing_still(config):
    env = TacticalEnv(
        "A",
        seed=1,
        config=config,
        opponent_sources={},
        frame_skip=5,
        max_ticks=100,
        reward_config=CP8_C_CONFIG,
        gamma=0.99,
    )
    env.reset(seed=1)
    _, _, terminated, truncated, info = env.step(0)  # HOLD на старте
    assert not terminated and not truncated
    assert info["reward_breakdown"]["objective_progress"] == pytest.approx(0.0)
    assert info["reward_breakdown"]["total"] == pytest.approx(
        info["reward_breakdown"]["hold_progress"]
        + info["reward_breakdown"]["time"]
        + info["reward_breakdown"]["casualties"]
        + info["reward_breakdown"]["ammo"]
        + info["reward_breakdown"]["objective_progress"]
    )


def test_cp8_shaping_rewards_progress_and_telescopes_on_natural_end(config):
    env = TacticalEnv(
        "A",
        seed=1,
        config=config,
        opponent_sources={},
        frame_skip=5,
        max_ticks=100,
        reward_config=CP8_C_CONFIG,
        gamma=0.99,
    )
    env.reset(seed=1)
    blue = env.world.squads["blue-1"]
    start_distance = math.dist(
        (float(blue.position[0]), float(blue.position[1])), (43.0, 24.5)
    )
    # Клетка (12, 24): движение к цели (вражеский старт) в сценарии A.
    move_index = 1 + 24 * config.map_size + 12
    _, _, terminated, truncated, info = env.step(move_index)
    assert not terminated and not truncated
    new_distance = math.dist(
        (float(blue.position[0]), float(blue.position[1])), (43.0, 24.5)
    )
    assert new_distance < start_distance - 1.0
    progress = 1.0 - new_distance / start_distance
    expected_phi = 0.25 * progress
    assert info["reward_breakdown"]["objective_progress"] == pytest.approx(
        0.99 * expected_phi
    )
    assert info["reward_breakdown"]["objective_progress"] > 0.0

    # Естественный эпизод: дисконтированная сумма shaping равна 0 (phi_T=0).
    env_b = TacticalEnv(
        "B",
        seed=1,
        config=config,
        frame_skip=5,
        max_ticks=120,
        reward_config=CP8_C_CONFIG,
        gamma=0.99,
    )
    source = ScriptedActionSource()
    source.reset(seed=1)
    env_b.reset(seed=1)
    discounted_shaping = 0.0
    step_index = 0
    terminated = False
    for _ in range(50):
        view = env_b.world.view_for("blue-1")
        _, _, terminated, truncated, info = env_b.step_action(source.select(view))
        discounted_shaping += (0.99**step_index) * info["reward_breakdown"][
            "objective_progress"
        ]
        step_index += 1
        if terminated or truncated:
            break
    assert terminated and not truncated
    assert discounted_shaping == pytest.approx(0.0, abs=1e-9)


def test_cp8_truncated_shaping_keeps_final_potential(config):
    # Усечённый эпизод: сумма shaping = gamma^T * phi(s_T) >= 0 (без phi=0).
    reward_config = RewardConfig(objective_progress_weight=0.25)
    env = TacticalEnv(
        "A",
        seed=1,
        config=config,
        opponent_sources={},
        frame_skip=5,
        max_ticks=10,
        reward_config=reward_config,
        gamma=0.99,
    )
    env.reset(seed=1)
    # Двигаемся к цели один шаг, затем ждём до лимита тиков.
    blue = env.world.squads["blue-1"]
    start_distance = math.dist(
        (float(blue.position[0]), float(blue.position[1])), (43.0, 24.5)
    )
    move_index = 1 + 24 * config.map_size + 12
    _, _, terminated, truncated, info = env.step(move_index)
    assert not terminated and not truncated
    first_shaping = info["reward_breakdown"]["objective_progress"]
    distance = math.dist(
        (float(blue.position[0]), float(blue.position[1])), (43.0, 24.5)
    )
    phi = 0.25 * (1.0 - distance / start_distance)
    assert first_shaping == pytest.approx(0.99 * phi)
    discounted_shaping = first_shaping
    steps = 1
    while not (terminated or truncated):
        _, _, terminated, truncated, info = env.step(0)
        # При стоянии на месте p=const: F = (gamma - 1) * phi < 0.
        assert info["reward_breakdown"]["objective_progress"] == pytest.approx(
            (0.99 - 1.0) * phi
        )
        discounted_shaping += (0.99**steps) * info["reward_breakdown"][
            "objective_progress"
        ]
        steps += 1
    assert truncated and not terminated
    assert info["reward_breakdown"]["terminal"] == 0.0
    assert info["termination_reason"] == "time_limit"
    # Σ gamma^t F_t = gamma^T phi(s_T) - phi(s_0) = gamma^steps * phi.
    assert discounted_shaping == pytest.approx((0.99**steps) * phi)


# --- пространство действий и интеграция train/evaluate -----------------------


def test_cp8_action_kind_helper_and_unchanged_spaces(config):
    assert action_count(config.map_size) == 5008
    assert action_kind_from_index(0, 50) is ActionType.HOLD
    assert action_kind_from_index(1, 50) is ActionType.MOVE_TO
    assert action_kind_from_index(2500, 50) is ActionType.MOVE_TO
    assert action_kind_from_index(2501, 50) is ActionType.SET_POSTURE
    assert action_kind_from_index(2503, 50) is ActionType.SET_POSTURE
    assert action_kind_from_index(2504, 50) is ActionType.WITHDRAW_TO
    assert action_kind_from_index(5003, 50) is ActionType.WITHDRAW_TO
    assert action_kind_from_index(5004, 50) is ActionType.FIRE_AT
    assert action_kind_from_index(5007, 50) is ActionType.FIRE_AT
    for bad in (-1, 5008):
        with pytest.raises(ValueError):
            action_kind_from_index(bad, 50)

    env = TacticalEnv("C", seed=1, config=config)
    assert env.action_space.n == 5008
    assert env.observation_space.shape == (352,)
    assert env.observation_version == 2


def test_cp8_evaluation_collects_action_repeat_and_tactical_metrics(config):
    env = TacticalEnv("B", seed=1, config=config, frame_skip=5, max_ticks=100)
    report = evaluate_policy(
        env,
        hold_policy,
        seeds=[1],
        policy_name="hold",
    )
    assert report.action_share.get("HOLD") == pytest.approx(1.0)
    assert report.fire_share == 0.0
    assert report.repeat_action_rate == pytest.approx(1.0)
    assert report.objective_reach_rate == 0.0
    summary = report.summary()
    assert summary["action_counts"] == {"HOLD": report.episodes[0].steps}
    assert summary["repeat_action_rate"] == pytest.approx(1.0)
    for key in ("ammo", "objective_progress"):
        assert key in summary["mean_reward_breakdown"]


def test_cp8_train_and_evaluate_reward_preset_plumbing(tmp_path):
    pytest.importorskip("stable_baselines3")
    pytest.importorskip("sb3_contrib")
    from evaluate_ppo import evaluate_model_and_scripted
    from train import train_agent

    summary = train_agent(
        timesteps=32,
        scenario_id="C",
        seed=7,
        run_name="cp8_plumbing",
        models_dir=tmp_path / "models",
        logs_dir=tmp_path / "logs",
        checkpoint_freq=0,
        n_steps=16,
        batch_size=16,
        n_epochs=1,
        reward_preset="cp8_c",
        ent_coef=0.01,
    )
    assert summary["reward_preset"] == "cp8_c"
    assert summary["reward_config"]["enemy_casualty_weight"] == 0.15
    assert summary["reward_config"]["objective_progress_weight"] == 0.25
    assert summary["hyperparameters"]["ent_coef"] == 0.01
    assert summary["hyperparameters"]["gamma"] == 0.99

    with pytest.raises(ValueError):
        train_agent(
            timesteps=16,
            seed=1,
            models_dir=tmp_path / "m2",
            logs_dir=tmp_path / "l2",
            checkpoint_freq=0,
            reward_preset="cp8_c",
            reward_config=CP8_C_CONFIG,
        )
    with pytest.raises(ValueError):
        train_agent(
            timesteps=16,
            seed=1,
            models_dir=tmp_path / "m3",
            logs_dir=tmp_path / "l3",
            checkpoint_freq=0,
            ent_coef=-0.01,
        )

    rows = evaluate_model_and_scripted(
        model_path=summary["model_path"],
        scenarios=("symmetric",),
        seeds=range(1, 2),
        sides=("blue-1",),
        max_ticks=20,
        include_scripted=True,
        reward_preset="cp8_d",
    )
    assert len(rows) == 2
    for row in rows:
        assert row["reward_preset"] == "cp8_d"
        for key in ("ammo", "objective_progress", "terminal"):
            assert key in row["mean_reward_breakdown"]
        assert "action_share" in row and "repeat_action_rate" in row
        assert row["wins"] + row["draws"] + row["losses"] + row["truncated"] == 1
