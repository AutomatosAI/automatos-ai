"""PRD-312 US-312-02: the room a record is made in, when the call names one.

A type's ``room`` field is core's to fill (``written``: data that names it is refused). In a room's turn core
fills it with that room. In a person's own chat there is no room, so a call may name one beside the data
(``room_id``), and core checks it here before it becomes the writer's room:

* it is a room of the call's workspace, and not a product's room;
* the person the call is made for is an active member of it now;
* when the module brings room kinds, the room is of one of them.

A room that fails the first two is said not to be found, one sentence for all of them, so a call learns nothing of a
room its person is not in. In a room's turn that room always wins: naming another is refused.
"""
from __future__ import annotations

from typing import Any, Optional

from sqlalchemy.orm import Session

from services.module_host.records.access import CONFLICT
from services.module_host.records.declared import RecordType
from services.module_host.records.fields import FIELD_ROOM
from services.module_host.records.reach import RecordsProblem, Target

NOT_FOUND, UNPROCESSABLE = 404, 422
NO_SUCH_ROOM = ("There is no such room for the person who asked: room_id must be the id of a room of this workspace "
                "they are in. Nothing was made.")
ANOTHER_ROOM = ("This turn is in a room, and a record made here is kept with this room: leave room_id out. Nothing was "
                "made.")
WRONG_KIND = ("That room is not one of the module's own rooms: use a room of the kind {kinds}, made with "
              "platform_create_room. Nothing was made.")
NO_ROOM_FIELD = "The type {type} keeps no room: leave room_id out. Nothing was made."


def _named(asked: Any) -> Optional[str]:
    """The room a call names; None when it names none (left out, null or empty text)."""
    return None if asked is None or (isinstance(asked, str) and not asked.strip()) else str(asked).strip()


def _module_kinds(db: Session, target: Target) -> tuple:
    """The full names of the room kinds the target's module brings in this workspace."""
    from services.module_host.room_kinds import stored_room_kinds

    state = target.state
    if state is None:
        return ()
    left_out = tuple(part for part, _absent in state.left_out)
    return tuple(kind.kind for kind in stored_room_kinds(db, state.package, state.manifest, left_out))


def _persons_room(db: Session, workspace_id: Any, user_id: int, room_id: str) -> Any:
    """The room of the workspace ``room_id`` names that the person is in now; ``RecordsProblem`` otherwise."""
    from services.rooms.access import people_room_in_workspace
    from services.rooms.members import person_membership

    room = people_room_in_workspace(db, workspace_id, room_id)
    if room is None or person_membership(db, room.id, user_id) is None:
        raise RecordsProblem(NOT_FOUND, NO_SUCH_ROOM)
    return room


def record_room_id(db: Session, target: Target, record_type: RecordType, *, user_id: int,
                   turn_room: Optional[str], asked: Any) -> Optional[str]:
    """The room the record is made in: the turn's own room, else the one the call names once it is checked, else
    None. ``RecordsProblem`` when the call names a room it may not use (module docstring)."""
    named = _named(asked)
    if named is None:
        return turn_room
    if turn_room is not None:
        if named.lower() != str(turn_room).lower():
            raise RecordsProblem(CONFLICT, ANOTHER_ROOM)
        return turn_room
    if not any(field.type == FIELD_ROOM for field in record_type.fields):
        raise RecordsProblem(UNPROCESSABLE, NO_ROOM_FIELD.format(type=record_type.label))
    room = _persons_room(db, target.workspace_id, user_id, named)
    kinds = _module_kinds(db, target)
    if kinds and room.room_kind not in kinds:
        raise RecordsProblem(UNPROCESSABLE, WRONG_KIND.format(kinds=" or ".join(kinds)))
    return str(room.id)


__all__ = ["ANOTHER_ROOM", "NO_ROOM_FIELD", "NO_SUCH_ROOM", "WRONG_KIND", "record_room_id"]
