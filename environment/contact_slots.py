"""Стабильная таблица слотов контактов для TacticalEnv (CP6).

Слоты 0..3 принадлежат эпизоду и закрепляются за `squad_id` контакта при
первом появлении. Дистанция и порядок `visible_contacts()` (сортировка по
дистанции) на назначение слотов не влияют. Слот освобождается только когда
контакт перестаёт быть видимым, то есть при `age > contact_memory`.

Правила детерминированы:

* существующие слоты никогда не переставляются;
* освободившиеся слоты (по возрастанию индекса) занимает очередь ожидания
  в порядке FIFO;
* новые контакты, не получившие слот, дописываются в очередь ожидания в
  порядке возрастания `squad_id` (если несколько появились за один шаг);
* контакт, выпавший из очереди (стал невидимым), при повторном появлении
  считается новым и встаёт в конец очереди.

Таблица принадлежит среде (`TacticalEnv`), а не неизменяемому `SquadView`.
Снимок `slot_contacts(view)` — упорядоченный кортеж длины `capacity`
(`ContactView | None`), который передаётся в `observe`, `action_mask`,
`decode_index`, `encode_index` как единый порядок слотов.
"""

from __future__ import annotations

from environment.actions import MAX_CONTACT_SLOTS
from simulation.view import ContactView, SquadView


class ContactSlotTable:
    """Стабильные слоты контактов 0..capacity-1 на один эпизод."""

    def __init__(self, capacity: int = MAX_CONTACT_SLOTS) -> None:
        if int(capacity) < 1:
            raise ValueError("capacity должен быть >= 1")
        self.capacity = int(capacity)
        self._slots: list[str | None] = [None] * self.capacity
        self._waiting: list[str] = []

    # --- состояние ---------------------------------------------------------

    @property
    def slots(self) -> tuple[str | None, ...]:
        """Закреплённые squad_id по слотам (None — слот свободен)."""
        return tuple(self._slots)

    @property
    def waiting(self) -> tuple[str, ...]:
        """Детерминированная очередь ожидания (FIFO) для контактов без слота."""
        return tuple(self._waiting)

    def slot_of(self, squad_id: str) -> int | None:
        try:
            return self._slots.index(squad_id)
        except ValueError:
            return None

    def is_waiting(self, squad_id: str) -> bool:
        return squad_id in self._waiting

    def reset(self) -> None:
        """Очистить слоты и очередь (начало эпизода)."""
        self._slots = [None] * self.capacity
        self._waiting = []

    # --- синхронизация -----------------------------------------------------

    def update(self, view: SquadView) -> None:
        """Синхронизировать таблицу с видимыми контактами снимка.

        Видимыми считаются контакты из `view.visible_contacts()` (age <=
        contact_memory). Слот освобождается, только если его squad_id больше
        не виден. Слоты не переставляются; освободившиеся слоты занимает
        очередь ожидания; новые контакты добавляются в очередь по squad_id.
        """
        visible = {contact.squad_id: contact for contact in view.visible_contacts()}

        for index, squad_id in enumerate(self._slots):
            if squad_id is not None and squad_id not in visible:
                self._slots[index] = None

        slotted = {squad_id for squad_id in self._slots if squad_id is not None}
        queue = [
            squad_id
            for squad_id in self._waiting
            if squad_id in visible and squad_id not in slotted
        ]
        known = slotted | set(queue)
        queue.extend(
            sorted(
                squad_id
                for squad_id in visible
                if squad_id not in known
            )
        )

        for index in range(self.capacity):
            if self._slots[index] is None and queue:
                self._slots[index] = queue.pop(0)

        self._waiting = queue

    def slot_contacts(self, view: SquadView) -> tuple[ContactView | None, ...]:
        """Упорядоченные по слотам контакты снимка (None для пустых слотов)."""
        visible = {contact.squad_id: contact for contact in view.visible_contacts()}
        return tuple(
            visible.get(squad_id) if squad_id is not None else None
            for squad_id in self._slots
        )
