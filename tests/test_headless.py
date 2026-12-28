"""Headless-тесты: симуляция без графики, детерминизм, независимость слоёв."""

from __future__ import annotations

import ast
import os
import pathlib
import subprocess
import sys

import pytest

from ai.director import Director, default_policies
from runner import run_scenario
from simulation.scenarios import build_scenario


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    """Запустить main.py отдельным процессом с гарантированно UTF-8 выводом.

    На Windows дочерний процесс при перенаправленном stdout пишет кириллицу
    в кодировке локали (cp1251), а тест читает вывод как UTF-8. Поэтому
    кодировка задаётся явно через окружение, а не зависит от настроек машины.
    """
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(
        [sys.executable, "-X", "utf8", "main.py", *args],
        cwd=str(pathlib.Path(__file__).resolve().parent.parent),
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
    )


def test_simulation_imports_without_pygame():
    """Симуляция и ИИ должны импортироваться, не подтягивая pygame."""
    code = (
        "import sys; "
        "import simulation.scenarios, simulation.world, environment.observations, "
        "environment.actions, ai.director, ai.scripted; "
        "assert 'pygame' not in sys.modules, 'pygame загружен'; "
        "print('ok')"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(pathlib.Path(__file__).resolve().parent.parent),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout


def test_full_run_without_gui(config):
    world, director, result = run_scenario("A", seed=3, config=config)
    assert result.done
    assert world.tick > 0


def test_two_runs_same_seed_identical(config):
    first_world, _, first = run_scenario("C", seed=21, config=config)
    second_world, _, second = run_scenario("C", seed=21, config=config)
    assert first.tick == second.tick
    assert first.outcome == second.outcome
    assert first_world.truth_state() == second_world.truth_state()


def test_different_seed_may_differ(config):
    first_world, _, first = run_scenario("C", seed=1, config=config)
    second_world, _, second = run_scenario("C", seed=2, config=config)
    assert (first.tick, first.outcome) != (second.tick, second.outcome) or (
        first_world.truth_state()["squads"] != second_world.truth_state()["squads"]
    )


def test_director_summary_structure(config):
    world, director, _ = run_scenario("A", seed=4, config=config)
    summary = director.summary()
    assert summary["ticks"] == world.tick
    assert set(summary["squads"]) == set(world.squads)
    for data in summary["squads"].values():
        assert data["decisions"] > 0
        assert "forced_revisions" in data


def test_director_revises_immediately_on_new_contact(config):
    """Новый контакт должен вызывать немедленный пересмотр решения."""
    world = build_scenario("A", seed=1, config=config)
    director = Director(world, default_policies(world))
    interval = config.decision_interval

    # Прокручиваем пару тиков, чтобы расписание устоялось.
    for _ in range(2):
        director.tick()

    blue = world.squads["blue-1"]
    red = world.squads["red-1"]
    blue.position = [10.0, 25.0]
    red.position = [16.0, 25.0]

    runtime = director.runtimes["blue-1"]
    decisions_before = runtime.decisions_made
    forced_before = runtime.forced_revisions

    director.tick()

    assert "red-1" in blue.contacts
    assert runtime.decisions_made > decisions_before
    assert runtime.forced_revisions > forced_before


def test_scenario_module_imports_no_gui():
    root = pathlib.Path(__file__).resolve().parent.parent
    for package in ("simulation", "environment", "ai"):
        for path in (root / package).glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert alias.name.split(".")[0] != "pygame", f"{path.name} тянет pygame"
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert node.module.split(".")[0] != "pygame", f"{path.name} тянет pygame"


def test_cli_headless_exit_code(config):
    result = _run_cli("--headless", "--scenario", "A", "--seed", "5")
    assert result.returncode == 0, result.stderr
    assert "Итог:" in result.stdout


def test_cli_list_scenarios():
    result = _run_cli("--list-scenarios")
    assert result.returncode == 0
    assert "Открытая местность" in result.stdout
