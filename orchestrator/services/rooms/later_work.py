"""Who reads and changes a room's later work: its scheduled tasks and its Watches (PRD-289 §5.11). One rule.

**A room's row.** A scheduled task or a Watch is a room's when the server marked it so when it was set (the task's
payload key, ``services.rooms.schedules.ROOM_KEY``; the Watch's first lineage entry,
``services.rooms.watches.marked_as_the_rooms``), or when its origin chat is a room of its workspace. The mark keeps
a row the room's after its room is gone, when nobody reads it any more.

**Who reads it** (``RoomReach.reads``): an active member of the room, in any room role, who is still active in the
workspace (its owner, or an active member of it; on an edition with one person, that person). **Who changes it**:
the same people cancel it; pausing or resuming it also needs a room role that may post there, owner or member
(``RoomReach.runs``), the roles that may ask the room's agents for work.

**Where it is read** (``kept_rows``):

* in a room's turn, live or later, a platform tool lists the rows of THAT room alone;
* on a route, a room's rows are listed for a person who reads them (``reader_id``), and left out for anyone else;
* anywhere else (a tool outside a room's turn, a reader with no person: the calendar, the analytics snapshot, the
  owner's check-in), a room's rows are left out.

A row that is no room's is listed as before. One read answers for a whole page (``reach_of``), whatever its size;
none when no row on it names an origin chat. The scheduled task and Watch lists carry this same rule in their
query (``services.rooms.listed``), so their pages are full and their totals count what the reader is shown.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, List, Mapping, Optional, Sequence

from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import UUID as PG_UUID

from core import editions
from core.models.rooms import CHAT_KIND_ROOM
from core.security.room_turn import current_room_turn
from services.rooms.roster import ASKERS_ROLES

# Of the chats ``:ids``, the rooms of workspace ``:ws``, each with the reader's room role when they are an active
# member of it and still active in the workspace (``core.auth.person._WHO_MAY_OPEN_SQL``'s rule); NULL otherwise.
_REACH_SQL = text("""
    SELECT c.id AS room_id, m.role AS role
      FROM chats c
      LEFT JOIN chat_members m
        ON m.chat_id = c.id AND m.user_id = :reader AND m.left_at IS NULL
       AND (CAST(:one_person AS BOOLEAN)
            OR EXISTS (SELECT 1 FROM workspaces w WHERE w.id = c.workspace_id AND w.owner_id = :reader)
            OR EXISTS (SELECT 1 FROM workspace_members wm WHERE wm.workspace_id = c.workspace_id
                         AND wm.user_id = :reader AND wm.is_active = true))
     WHERE c.workspace_id = CAST(:ws AS uuid) AND c.kind = :room AND c.id IN :ids
""").bindparams(bindparam("ids", expanding=True, type_=PG_UUID(as_uuid=True)))


def _key(chat_id: Any) -> Optional[str]:
    """A chat id in its canonical text (the column's own form), or None when it names no chat."""
    try:
        return str(chat_id if isinstance(chat_id, uuid.UUID) else uuid.UUID(str(chat_id)))
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class RoomReach:
    """Of the chats a page names, the rooms, each with the reader's room role there (None: they do not read it)."""

    roles: Mapping[str, Optional[str]] = field(default_factory=dict)

    def holds_room(self, chat_id: Any) -> bool:
        return chat_id is not None and _key(chat_id) in self.roles

    def reads(self, chat_id: Any) -> bool:
        return chat_id is not None and self.roles.get(_key(chat_id)) is not None

    def runs(self, chat_id: Any) -> bool:
        return chat_id is not None and self.roles.get(_key(chat_id)) in ASKERS_ROLES


def reach_of(db: Any, workspace_id: Any, reader_id: Optional[int], chat_ids: Iterable[Any]) -> RoomReach:
    """The rooms among ``chat_ids`` and ``reader_id``'s role in each, in one read; no read when none is named. The
    ids are bound as uuids and compared to the column itself, in whatever case they were written."""
    ids = sorted({uuid.UUID(key) for key in (_key(chat_id) for chat_id in chat_ids if chat_id) if key})
    if not ids:
        return RoomReach()
    rows = db.execute(_REACH_SQL, {"reader": int(reader_id) if reader_id else None, "ws": str(workspace_id),
                                   "one_person": not editions.current().multi_person, "room": CHAT_KIND_ROOM,
                                   "ids": ids}).fetchall()
    return RoomReach(roles={_key(row.room_id): row.role for row in rows})


def is_a_rooms(reach: RoomReach, origin: Any, marked: bool) -> bool:
    """Whether a row with ``origin`` (its origin chat) and the server's room ``marked`` is a room's."""
    return bool(marked) or reach.holds_room(origin)


def kept_from_the_reader(reach: RoomReach, origin: Any, marked: bool) -> bool:
    """Whether a row is a room's the reader does not read."""
    return is_a_rooms(reach, origin, marked) and not reach.reads(origin)


def origin_chat(row: Any) -> Any:
    """A row's origin chat (``origin_chat_id``), None when it names none (or carries no such column)."""
    return getattr(row, "origin_chat_id", None)


def kept_rows(db: Any, workspace_id: Any, rows: Sequence[Any], *, reader_id: Optional[int],
              marked_of: Callable[[Any], bool], origin_of: Callable[[Any], Any] = origin_chat) -> List[Any]:
    """``rows`` as this reader may see them, in their order (see the module's docstring): in a room's turn that
    room's rows alone; elsewhere every row but a room's the reader does not read (all of a room's for no
    reader)."""
    turn = current_room_turn()
    if turn is not None:
        return [row for row in rows if origin_of(row) is not None and _key(origin_of(row)) == _key(turn.room_id)]
    if not any(origin_of(row) or marked_of(row) for row in rows):  # a marked row is a room's with no origin too
        return list(rows)
    reach = reach_of(db, workspace_id, reader_id, (origin_of(row) for row in rows))
    return [row for row in rows if not kept_from_the_reader(reach, origin_of(row), marked_of(row))]


__all__ = ["RoomReach", "is_a_rooms", "kept_from_the_reader", "kept_rows", "origin_chat", "reach_of"]
