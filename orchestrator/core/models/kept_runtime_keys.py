"""Server-owned ``BoardTask.runtime_ref`` keys (``pull_request`` and ``linked_room_id``) that survive
whole-document ORM writes.

``BoardTask.runtime_ref`` has many writers that rebuild the whole document from a copy read
earlier in their request and assign it back. Both ``pull_request`` (``services/ticket_pull_request.py``)
and ``linked_room_id`` (``services/rooms/ticket_rooms.py``, PRD-297 W5) are written by single-key JSONB
statements, so just before any ORM UPDATE that writes ``runtime_ref``, this listener takes one
``FOR NO KEY UPDATE`` row lock, reads both stored keys in a single statement, and puts them back into
the document being written (or drops stale copies when cleared). Postgres only; other dialects untouched.
"""
from __future__ import annotations

from typing import Any

from sqlalchemy import event, inspect, text

from core.models.core import BoardTask

PULL_REQUEST_KEY = "pull_request"
# PRD-297 Wave 5 (US-501): the room opened from this ticket, written by services.rooms.ticket_rooms.
LINKED_ROOM_KEY = "linked_room_id"
# The keys whose stored value wins over a whole-document write: each has one writer, a single statement.
KEPT_KEYS = (PULL_REQUEST_KEY, LINKED_ROOM_KEY)
POSTGRES = "postgresql"

_STORED_UNDER_LOCK = text(
    "SELECT runtime_ref -> 'pull_request', runtime_ref -> 'linked_room_id' "
    "FROM board_tasks WHERE id = :task_id FOR NO KEY UPDATE"
)


def with_stored_keys(ref: Any, stored: dict) -> Any:
    """``ref`` with each kept key as the row holds it (a new dict): the stored value, or no key at
    all when the row holds none. ``ref`` itself when it already agrees. Pure."""
    current = ref if isinstance(ref, dict) else {}
    if all(current.get(key) == value for key, value in stored.items()):
        return ref
    kept = {key: value for key, value in current.items() if key not in stored or stored[key] is not None}
    return {**kept, **{key: value for key, value in stored.items() if value is not None}}


@event.listens_for(BoardTask, "before_update")
def _keep_stored_keys(mapper: Any, connection: Any, task: BoardTask) -> None:
    """Put each kept key's stored value back into a ``runtime_ref`` this flush rewrites."""
    if connection.dialect.name != POSTGRES or task.id is None:
        return
    if not inspect(task).attrs.runtime_ref.history.has_changes():
        return
    row = connection.execute(_STORED_UNDER_LOCK, {"task_id": task.id}).first()
    if row is None:
        return
    stored = {PULL_REQUEST_KEY: row[0], LINKED_ROOM_KEY: row[1]}
    kept = with_stored_keys(task.runtime_ref, stored)
    if kept is not task.runtime_ref:
        task.runtime_ref = kept
