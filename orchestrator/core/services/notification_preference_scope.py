"""PRD-293 US-113: where a saved notification preference is written, by its event's scope.

A ``workspace`` event (``notification_catalogue.WORKSPACE_EVENT_TYPES``) is dispatched with no person, so the
dispatcher reads only the workspace's rows (``user_id IS NULL``) for it. Its destination rows are written as the
workspace's, and changing them is an owner's or admin's (``workspace:manage``). Every other row, and every
``push`` row (a phone's switch is always the person's own), is the caller's.

A request may send a workspace event's rows back exactly as stored (the phone app sends every row the read
gave it with each switch it changes): that is no change, needs no permission and writes nothing.

All SQL is bound; every statement is scoped to the workspace.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

from sqlalchemy import text

from core.services.notification_catalogue import WORKSPACE_EVENT_TYPES

PUSH = "push"
# Who may change where a workspace event goes.
WORKSPACE_EVENTS_PERMISSION = "workspace:manage"
WORKSPACE_EVENTS_REFUSED = (
    "Only an owner or admin can change where events for the whole workspace go. Nothing was saved."
)

_STORED_WORKSPACE_ROWS = text(
    "SELECT event_type, destination, enabled, channel_connection_id FROM notification_preferences "
    "WHERE workspace_id = :ws_id AND user_id IS NULL AND destination <> :push "
    "AND event_type = ANY(:event_types)"
)
_DELETE_WORKSPACE_ROWS = text(
    "DELETE FROM notification_preferences "
    "WHERE workspace_id = :ws_id AND user_id IS NULL AND destination <> :push "
    "AND event_type = ANY(:event_types)"
)
_INSERT_WORKSPACE_ROW = text(
    "INSERT INTO notification_preferences "
    "(workspace_id, user_id, event_type, destination, channel_connection_id, enabled) "
    "VALUES (:ws_id, NULL, :event_type, :destination, :channel_connection_id, :enabled)"
)


def is_workspace_row(row: Any) -> bool:
    """A destination row for a workspace event: the workspace's, never the caller's."""
    return row.destination != PUSH and row.event_type in WORKSPACE_EVENT_TYPES


def split_by_scope(rows: Sequence[Any]) -> tuple[list[Any], list[Any]]:
    """``(the caller's own rows, the workspace's rows)``, each in the request's order; new lists."""
    return [r for r in rows if not is_workspace_row(r)], [r for r in rows if is_workspace_row(r)]


def _key(event_type: str, destination: str, enabled: Any, connection: Optional[Any]) -> tuple[str, str, bool, str]:
    """A row as a comparable value (no connection reads as "", so keys always sort)."""
    return (event_type, destination, bool(enabled), str(connection) if connection is not None else "")


def workspace_rows_changed(db: Any, workspace_id: str, rows: Sequence[Any]) -> bool:
    """Whether ``rows`` differ from the workspace's stored rows for the events they name."""
    if not rows:
        return False
    stored = db.execute(_STORED_WORKSPACE_ROWS, {
        "ws_id": workspace_id, "push": PUSH, "event_types": sorted({r.event_type for r in rows}),
    }).fetchall()
    asked = sorted(_key(r.event_type, r.destination, r.enabled, r.channel_connection_id) for r in rows)
    return asked != sorted(_key(*tuple(s)) for s in stored)


def write_workspace_rows(db: Any, workspace_id: str, rows: Sequence[Any]) -> int:
    """Replace the workspace's destination rows for the events ``rows`` name; its push rows stay. Never commits."""
    if not rows:
        return 0
    db.execute(_DELETE_WORKSPACE_ROWS, {
        "ws_id": workspace_id, "push": PUSH, "event_types": sorted({r.event_type for r in rows}),
    })
    for row in rows:
        db.execute(_INSERT_WORKSPACE_ROW, {
            "ws_id": workspace_id,
            "event_type": row.event_type,
            "destination": row.destination,
            "channel_connection_id": row.channel_connection_id,
            "enabled": row.enabled,
        })
    return len(rows)


__all__ = [
    "WORKSPACE_EVENTS_PERMISSION",
    "WORKSPACE_EVENTS_REFUSED",
    "is_workspace_row",
    "split_by_scope",
    "workspace_rows_changed",
    "write_workspace_rows",
]
