"""Тесты приказов: приказ отделён от решения и действия."""

from __future__ import annotations

import pytest

from simulation.orders import Order, OrderKind
from simulation.units import Side, Squad


def test_order_requires_objective_for_seize():
    with pytest.raises(ValueError):
        Order(OrderKind.SEIZE)


def test_hold_order_needs_no_objective():
    order = Order(OrderKind.HOLD)
    assert order.objective is None
    assert order.objective_pos is None


def test_order_is_immutable():
    order = Order(OrderKind.SEIZE, objective=(10.0, 20.0))
    with pytest.raises(Exception):
        order.kind = OrderKind.HOLD


def test_order_expiry():
    order = Order(OrderKind.SEIZE, objective=(1.0, 1.0), expires_tick=10)
    assert not order.is_expired(10)
    assert order.is_expired(11)


def test_order_negative_hold_ticks_rejected():
    with pytest.raises(ValueError):
        Order(OrderKind.HOLD, hold_ticks=-1)


def test_set_order_resets_path(config):
    squad = Squad.create("blue-1", Side.FRIENDLY, "1-е", (5.0, 5.0), 10, config)
    squad.path = [(6, 5), (7, 5)]
    squad.set_order(Order(OrderKind.SEIZE, objective=(20.0, 20.0)), tick=1)
    assert squad.path == []
    assert squad.current_order is not None
    assert squad.order_history[-1].kind is OrderKind.SEIZE


def test_simulation_does_not_import_ai():
    """Симуляция не должна зависеть от тактического уровня."""
    import ast
    import pathlib

    simulation_dir = pathlib.Path(__file__).resolve().parent.parent / "simulation"
    forbidden = {"ai", "environment", "visualization", "pygame"}
    for path in simulation_dir.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in forbidden, f"{path.name} импортирует {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in forbidden, f"{path.name} импортирует из {node.module}"


def test_ai_does_not_import_scenarios():
    """Политика не должна знать о сценариях и картах."""
    import ast
    import pathlib

    ai_dir = pathlib.Path(__file__).resolve().parent.parent / "ai"
    for path in ai_dir.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert "scenarios" not in node.module, f"{path.name} импортирует {node.module}"
