"""One transaction across writers that commit on their own (PRD-289 Wave 2, §5.5).

An ask is saved whole or not at all: its message, its inbox row, its audit row, the room's event and its jobs
(``services.rooms.ask_store``). Two of those writers commit on their own: ``ChatService.save_message`` (under
``services.rooms.messages.save_room_message``) and ``AuditService.save``. ``HeldOpen`` hands them the caller's
session with ``commit`` made a ``flush``: their rows are written in the caller's transaction, and the caller's
own ``commit`` saves them all, or its ``rollback`` none. A writer's own ``rollback`` (``AuditService.save`` on a
failure) still rolls the whole transaction back, which the caller then reports.
"""
from __future__ import annotations

from typing import Any


class HeldOpen:
    """The caller's session, except that ``commit`` only flushes: the caller commits once, for everything."""

    def __init__(self, db: Any) -> None:
        self._db = db

    def __getattr__(self, name: str) -> Any:
        return getattr(self._db, name)

    def commit(self) -> None:
        self._db.flush()


__all__ = ["HeldOpen"]
