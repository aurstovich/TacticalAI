"""Цикл pygame: ввод, тайминг, панель состояния."""

from __future__ import annotations

import pygame

from ai.director import Director, default_policies
from simulation.scenarios import build_scenario
from visualization.renderer import MARGIN, MAP_PIXELS, PANEL_WIDTH, Renderer

SPEEDS = (1.0, 2.0, 4.0)
BASE_TICK_SECONDS = 0.35


def window_size() -> tuple[int, int]:
    return (MAP_PIXELS + PANEL_WIDTH + MARGIN * 2, MAP_PIXELS + 4)


def run_gui(
    scenario_id: str = "A",
    seed: int | None = None,
    speed_index: int = 0,
    config=None,
) -> None:
    """Запустить интерактивную визуализацию."""
    pygame.init()
    pygame.display.set_caption("Tactical AI — Phase 1")
    screen = pygame.display.set_mode(window_size())
    clock = pygame.time.Clock()
    renderer = Renderer(screen)

    state = {"scenario": scenario_id, "seed": seed}

    def new_world() -> tuple:
        world = build_scenario(state["scenario"], seed=state["seed"], config=config)
        director = Director(world, default_policies(world))
        return world, director

    world, director = new_world()
    paused = False
    speed = SPEEDS[speed_index % len(SPEEDS)]
    accumulator = 0.0
    last_events: list[str] = []
    running = True

    while running:
        delta = clock.tick(60) / 1000.0
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    world, director = new_world()
                    last_events = []
                    accumulator = 0.0
                elif event.key in (pygame.K_1, pygame.K_2, pygame.K_3):
                    speed = SPEEDS[event.key - pygame.K_1]
                elif event.key == pygame.K_n:
                    order = ["A", "B", "C"]
                    current = state["scenario"].upper()
                    index = order.index(current) if current in order else 0
                    state["scenario"] = order[(index + 1) % len(order)]
                    world, director = new_world()
                    last_events = []
                    accumulator = 0.0
                elif event.key == pygame.K_t:
                    current_seed = state["seed"] or 0
                    state["seed"] = current_seed + 1
                    world, director = new_world()
                    last_events = []
                    accumulator = 0.0

        if not paused and world.outcome.name == "ONGOING":
            accumulator += delta * speed
            while accumulator >= BASE_TICK_SECONDS:
                accumulator -= BASE_TICK_SECONDS
                result = director.tick()
                if result.events:
                    last_events.extend(result.events)
                    last_events = last_events[-20:]
                if result.done:
                    break

        renderer.draw(world, director, last_events, paused=paused, speed=speed)
        pygame.display.flip()

    pygame.quit()
