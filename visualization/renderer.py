"""Отрисовка карты и подразделений. Только чтение состояния, никакой логики."""

from __future__ import annotations

import pygame

from simulation.terrain import TerrainType, properties
from simulation.units import Side, SquadState

CELL = 14
MAP_PIXELS = 50 * CELL
PANEL_WIDTH = 320
MARGIN = 10
HUD_HEIGHT = 74

COLOR_BG = (24, 26, 28)
COLOR_GRID = (60, 62, 64)
COLOR_PANEL = (32, 34, 38)
COLOR_TEXT = (226, 228, 232)
COLOR_MUTED = (150, 154, 160)
COLOR_FRIENDLY = (74, 144, 226)
COLOR_ENEMY = (214, 78, 78)
COLOR_OBJECTIVE = (232, 196, 74)
COLOR_PATH = (120, 180, 240)
COLOR_SUPPRESSED = (232, 196, 74)
COLOR_ROUTED = (222, 138, 60)
COLOR_DESTROYED = (110, 110, 110)
COLOR_WOUNDED = (170, 120, 120)


class Renderer:
    """Рисует мир в окно pygame."""

    def __init__(self, screen: pygame.Surface) -> None:
        self.screen = screen
        self.font_small = pygame.font.SysFont("consolas", 12)
        self.font_body = pygame.font.SysFont("consolas", 14)
        self.font_title = pygame.font.SysFont("consolas", 16, bold=True)

    # --- карта -------------------------------------------------------------

    def draw(self, world, director=None, events=None, paused=False, speed=1.0) -> None:
        self.screen.fill(COLOR_BG)
        self._draw_map(world)
        self._draw_objectives(world)
        self._draw_paths(world)
        self._draw_squads(world)
        self._draw_panel(world, director, events, paused, speed)

    def _draw_map(self, world) -> None:
        grid = world.map.grid
        size = world.map.size
        for y in range(size):
            for x in range(size):
                props = properties(TerrainType(int(grid[y, x])))
                rect = pygame.Rect(x * CELL, y * CELL, CELL, CELL)
                pygame.draw.rect(self.screen, props.color, rect)
        for step in range(size + 1):
            offset = step * CELL
            pygame.draw.line(self.screen, COLOR_GRID, (offset, 0), (offset, size * CELL), 1)
            pygame.draw.line(self.screen, COLOR_GRID, (0, offset), (size * CELL, offset), 1)

    def _draw_objectives(self, world) -> None:
        for ox, oy in world.objectives:
            radius = int(world.victory.objective_radius * CELL)
            center = (int(ox * CELL + CELL / 2), int(oy * CELL + CELL / 2))
            pygame.draw.circle(self.screen, COLOR_OBJECTIVE, center, max(radius, 6), 2)
            pygame.draw.line(self.screen, COLOR_OBJECTIVE, (center[0] - 5, center[1]), (center[0] + 5, center[1]), 2)
            pygame.draw.line(self.screen, COLOR_OBJECTIVE, (center[0], center[1] - 5), (center[0], center[1] + 5), 2)

    def _draw_paths(self, world) -> None:
        for squad in world.squads.values():
            if not squad.path or squad.state is SquadState.DESTROYED:
                continue
            color = COLOR_PATH if squad.side is Side.FRIENDLY else (200, 140, 140)
            points = [
                (int(squad.position[0] * CELL + CELL / 2), int(squad.position[1] * CELL + CELL / 2))
            ]
            points.extend(
                (int(cell[0] * CELL + CELL / 2), int(cell[1] * CELL + CELL / 2))
                for cell in squad.path
            )
            if len(points) > 1:
                pygame.draw.lines(self.screen, color, False, points, 1)

    def _draw_squads(self, world) -> None:
        for squad in world.squads.values():
            # Туман: рисуем противника только если он есть в контактах синих.
            if squad.side is Side.ENEMY:
                observer = next(
                    (s for s in world.squads.values() if s.side is Side.FRIENDLY), None
                )
                if observer is None or squad.id not in observer.contacts:
                    continue
                contact = observer.contacts[squad.id]
                if contact.is_stale:
                    continue

            center = (
                int(squad.position[0] * CELL + CELL / 2),
                int(squad.position[1] * CELL + CELL / 2),
            )
            base = COLOR_FRIENDLY if squad.side is Side.FRIENDLY else COLOR_ENEMY
            if squad.state is SquadState.DESTROYED:
                base = COLOR_DESTROYED
            elif squad.state is SquadState.ROUTED:
                base = COLOR_ROUTED
            elif squad.state is SquadState.SUPPRESSED:
                base = COLOR_SUPPRESSED

            radius = 4 + squad.strength
            pygame.draw.circle(self.screen, base, center, min(radius, 16))
            pygame.draw.circle(self.screen, (250, 250, 250), center, min(radius, 16), 1)

            # Точки бойцов по слотам строя: серые — раненые.
            for soldier in squad.soldiers:
                if soldier.status.name == "KILLED":
                    continue
                point = soldier.position(squad.position)
                pixel = (int(point[0] * CELL + CELL / 2), int(point[1] * CELL + CELL / 2))
                color = base if soldier.status.name == "ACTIVE" else COLOR_WOUNDED
                pygame.draw.circle(self.screen, color, pixel, 2)

            label = f"{squad.strength}/{squad.max_size}"
            text = self.font_small.render(label, True, (245, 245, 245))
            self.screen.blit(text, (center[0] + 10, center[1] - 7))

    # --- панель ------------------------------------------------------------

    def _draw_panel(self, world, director, events, paused, speed) -> None:
        left = MAP_PIXELS + MARGIN
        panel = pygame.Rect(left - MARGIN, 0, PANEL_WIDTH + MARGIN, self.screen.get_height())
        pygame.draw.rect(self.screen, COLOR_PANEL, panel)

        y = 8
        title = getattr(world, "scenario_title", "сценарий")
        self._text(f"Сценарий {getattr(world, 'scenario_id', '?')}: {title}", left, y, self.font_title)
        y += 22
        self._text(f"seed={world.seed}  тик {world.tick}/{world.max_ticks}", left, y, self.font_body, COLOR_MUTED)
        y += 18
        status = "ПАУЗА" if paused else f"скорость x{speed:g}"
        self._text(f"{status}   {world.outcome.label}", left, y, self.font_body, COLOR_MUTED)
        y += 24

        for side in (Side.FRIENDLY, Side.ENEMY):
            squads = world.squads_of(side)
            if not squads:
                continue
            squad = squads[0]
            color = COLOR_FRIENDLY if side is Side.FRIENDLY else COLOR_ENEMY
            self._text(squad.name, left, y, self.font_title, color)
            y += 20
            rows = [
                f"сила {squad.strength}/{squad.max_size}",
                f"потери {squad.casualty_count} (ранен {squad.wounded_count}, убит {squad.killed_count})",
                f"БК {squad.ammo:.0f} ({squad.ammo_ratio(world.config) * 100:.0f}%)",
                f"мораль {squad.morale:.2f}  усталость {squad.fatigue:.2f}",
                f"состояние {squad.state.name}",
                f"контактов {len([c for c in squad.contacts.values() if not c.is_stale])}",
            ]
            if squad.current_order is not None:
                order = squad.current_order
                rows.append(f"приказ {order.kind.name}")
            if director is not None:
                runtime = director.runtimes.get(squad.id)
                if runtime and runtime.last_decision:
                    rows.append(f"решение {runtime.last_decision.kind.name}")
            for row in rows:
                self._text(row, left, y, self.font_small, COLOR_TEXT)
                y += 15
            y += 10

        if events:
            y += 4
            self._text("события:", left, y, self.font_small, COLOR_MUTED)
            y += 15
            for event in events[-6:]:
                self._text(event, left, y, self.font_small, COLOR_TEXT)
                y += 14

        y = self.screen.get_height() - HUD_HEIGHT
        pygame.draw.line(self.screen, COLOR_GRID, (left, y - 8), (self.screen.get_width() - MARGIN, y - 8), 1)
        self._text("Space пауза  R рестарт  1/2/3 скорость", left, y, self.font_small, COLOR_MUTED)
        self._text("N сценарий  T сменить seed  Esc выход", left, y + 15, self.font_small, COLOR_MUTED)

    def _text(self, text, x, y, font, color=COLOR_TEXT) -> None:
        surface = font.render(text, True, color)
        self.screen.blit(surface, (x, y))
