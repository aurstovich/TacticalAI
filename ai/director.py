"""Director: связывает политики с миром.

Единственное место, где встречаются ai и simulation.world. Он опрашивает
политики по расписанию decision_interval, но обязан пересмотреть решение
немедленно, если у отделения появился новый контакт.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ai.base import CommanderPolicy, Decision
from environment.actions import decision_to_action
from simulation.actions import Action, ActionType
from simulation.units import SquadState
from simulation.world import StepResult, World

# Сентинел «решение ещё ни разу не принималось».
NEVER_TICK = -10_000


@dataclass
class SquadRuntime:
    """Состояние управления одного отделения."""

    squad_id: str
    policy: CommanderPolicy
    last_decision_tick: int = NEVER_TICK
    last_decision: Decision | None = None
    last_action: Action | None = None
    known_contacts: set[str] = field(default_factory=set)
    decisions_made: int = 0
    forced_revisions: int = 0

    def reset(self) -> None:
        """Сбросить всё состояние эпизода, не трогая саму политику.

        Список полей намеренно совпадает с полями dataclass: если появится
        новое поле эпизодного состояния, его забыть здесь не даст тест
        test_director_reset_clears_all_runtime_state.
        """
        self.last_decision_tick = NEVER_TICK
        self.last_decision = None
        self.last_action = None
        self.known_contacts.clear()
        self.decisions_made = 0
        self.forced_revisions = 0


class Director:
    """Ведёт бой, выдавая каждому отделению действия на каждом тике."""

    def __init__(
        self,
        world: World,
        policies: dict[str, CommanderPolicy],
        seed: int | None = None,
        history_limit: int | None = None,
    ) -> None:
        """Создать Director.

        history_limit:
          * None (по умолчанию) — история не ограничена, удобно для GUI/отладки;
          * 0 — история отключена (режим обучения);
          * N > 0 — хранится только N последних тиков.
        """
        if history_limit is not None and history_limit < 0:
            raise ValueError("history_limit должен быть None или >= 0")
        self.world = world
        self.seed = world.seed if seed is None else seed
        self.history_limit = history_limit
        self.runtimes: dict[str, SquadRuntime] = {}
        for squad in world.squads.values():
            policy = policies.get(squad.id)
            if policy is None:
                raise ValueError(f"нет политики для отделения {squad.id}")
            policy.reset(seed=self.seed)
            self.runtimes[squad.id] = SquadRuntime(squad_id=squad.id, policy=policy)
        self.history: list[tuple[int, dict[str, Decision]]] = []

    # --- сброс -------------------------------------------------------------

    def reset(self, seed: int | None = None) -> None:
        """Сбросить состояние эпизода, сохранив привязку к миру и политики.

        Мир сбрасывается отдельно (World.reset): Director не владеет картой и
        начальными условиями. После reset() первый же тик принимает решения,
        как в начале первого эпизода, — состояние прошлого боя не протекает.
        """
        self.seed = self.world.seed if seed is None else seed
        for runtime in self.runtimes.values():
            runtime.reset()
            runtime.policy.reset(seed=self.seed)
        self.history.clear()

    # --- основной цикл -----------------------------------------------------

    def tick(self) -> StepResult:
        """Один тик боя: решения принимаются сразу после обнаружения."""
        return self.world.step(actions_provider=self._actions_for_world)

    def _actions_for_world(self, world: World) -> dict[str, Action]:
        """Провайдер действий: вызывается миром после фазы обнаружения."""
        return self.build_actions()

    def build_actions(self) -> dict[str, Action]:
        """Собрать действия на текущий тик, при необходимости пересмотрев решения."""
        tick = self.world.tick
        interval = self.world.config.decision_interval
        actions: dict[str, Action] = {}
        decisions: dict[str, Decision] = {}

        for squad_id in sorted(self.world.squads):
            squad = self.world.squads[squad_id]
            if squad.state is SquadState.DESTROYED or squad.strength <= 0:
                continue
            runtime = self.runtimes[squad_id]
            view = self.world.view_for(squad)
            current_contacts = {contact.squad_id for contact in view.visible_contacts()}
            new_contact = bool(current_contacts - runtime.known_contacts)

            due = tick - runtime.last_decision_tick >= interval
            # Новый контакт — законный повод пересмотреть решение немедленно.
            must_revise = new_contact or runtime.last_decision is None

            if due or must_revise:
                if must_revise and not due and runtime.last_decision is not None:
                    runtime.forced_revisions += 1
                decision = runtime.policy.decide(view, squad.current_order)
                runtime.last_decision = decision
                runtime.last_decision_tick = tick
                runtime.decisions_made += 1
                runtime.known_contacts = current_contacts
                action = decision_to_action(decision, view, squad.current_order)
                runtime.last_action = action
            else:
                decision = runtime.last_decision
                action = self._refresh_action(runtime, view)

            decisions[squad_id] = decision
            actions[squad_id] = action

        self._record_history(tick, decisions)
        return actions

    def _record_history(self, tick: int, decisions: dict[str, Decision]) -> None:
        """Сохранить решения тика с учётом настроенного лимита."""
        if self.history_limit == 0:
            return
        self.history.append((tick, decisions))
        if self.history_limit is not None and len(self.history) > self.history_limit:
            del self.history[: len(self.history) - self.history_limit]

    def _refresh_action(self, runtime: SquadRuntime, view) -> Action:
        """Между решениями действие обновляется по свежему снимку.

        Например, если цель ушла за пределы известных контактов, огонь
        заменяется удержанием, а не продолжается по устаревшим данным.
        """
        if runtime.last_action is None:
            return decision_to_action(runtime.last_decision, view, view.order)
        action = runtime.last_action
        if action.kind is ActionType.FIRE_AT:
            contact = view.contact_for(action.target_squad or "")
            if contact is None:
                return decision_to_action(runtime.last_decision, view, view.order)
        return action

    def run(self, max_ticks: int | None = None) -> StepResult:
        """Прокрутить бой до завершения (headless)."""
        limit = max_ticks if max_ticks is not None else self.world.max_ticks
        result = StepResult(0, False, self.world.outcome, [])
        while not result.done and self.world.tick < limit:
            result = self.tick()
        return result

    def summary(self) -> dict:
        """Сводка по управлению для отчёта."""
        return {
            "ticks": self.world.tick,
            "outcome": self.world.outcome.label,
            "squads": {
                squad_id: {
                    "decisions": runtime.decisions_made,
                    "forced_revisions": runtime.forced_revisions,
                    "last_decision": (
                        runtime.last_decision.kind.name if runtime.last_decision else None
                    ),
                    "last_reason": (
                        runtime.last_decision.reason if runtime.last_decision else None
                    ),
                }
                for squad_id, runtime in self.runtimes.items()
            },
        }


def default_policies(world: World) -> dict[str, CommanderPolicy]:
    """Обе стороны управляются скриптовым командиром (симметрично)."""
    from ai.scripted import ScriptedCommander

    return {squad.id: ScriptedCommander() for squad in world.squads.values()}

