"""PRD-297 §5.3 (US-103) — a ``room`` field's value as a viewer sees it.

A ``room`` field is stored in ``module_records.data`` as the room's canonical UUID string (so ``page_opens``
can verify membership for a page's ``open.room`` button). When the routes and record tools serve records,
``with_rooms`` turns each ``room`` field's stored UUID into:

* ``{"member": True, "title": <room title>}`` when the viewer is an active person member of that room in the
  record's workspace;
* ``{"member": False, "title": None}`` for anyone else (a non-member, a server key, or a deleted room).

Neither the room's raw id nor its title is ever revealed to a non-member, and no room id is served to an agent
through the record tools. Nothing is written; the stored value is never changed.
"""
from __future__ import annotations

import uuid
from typing import Any, Dict, List, Mapping, Optional, Sequence

from sqlalchemy.orm import Session

from config import config
from core import editions
from core.auth import person as people
from core.models.core import Chat
from core.models.rooms import CHAT_KIND_ROOM, ChatMember
from core.security.room_turn import current_room_turn
from services.module_host.records.declared import RecordType
from services.module_host.records.fields import FIELD_ROOM

DATA_KEY = "data"
MEMBER_KEY = "member"
TITLE_KEY = "title"


def _as_uuid(value: Any) -> Optional[uuid.UUID]:
    if isinstance(value, uuid.UUID):
        return value
    if not isinstance(value, str):
        return None
    try:
        return uuid.UUID(value)
    except ValueError:
        return None


def _active_in_workspace(db: Session, workspace_id: Any, viewer_user_id: int) -> bool:
    """Whether ``viewer_user_id`` is still active in ``workspace_id`` (same rule as ``maker_names``)."""
    if not editions.current().multi_person:
        return True
    return viewer_user_id in people.who_may_open_workspace(db, [viewer_user_id], workspace_id)


def _scoped_room_ids(workspace: uuid.UUID, room_ids: Sequence[uuid.UUID]) -> List[uuid.UUID]:
    """Inside a room turn, reveal titles only for the turn's own room (PRD-297 §5.3 / room_turn rule)."""
    turn = current_room_turn()
    if turn is None:
        return list(room_ids)
    if str(turn.workspace_id) != str(workspace):
        return []
    turn_room = _as_uuid(turn.room_id)
    if turn_room is None:
        return []
    return [rid for rid in room_ids if rid == turn_room]


def _member_titles(
    db: Session,
    workspace_id: Any,
    room_ids: Sequence[uuid.UUID],
    viewer_user_id: Optional[int],
) -> Dict[str, Optional[str]]:
    """Map of canonical room UUID string to its title for rooms ``viewer_user_id`` is an active member of."""
    if not bool(getattr(config, "ROOMS_ENABLED", True)):
        return {}
    if not room_ids or not isinstance(viewer_user_id, int) or isinstance(viewer_user_id, bool):
        return {}
    workspace = _as_uuid(workspace_id)
    if workspace is None or not _active_in_workspace(db, workspace, viewer_user_id):
        return {}
    scoped = _scoped_room_ids(workspace, room_ids)
    if not scoped:
        return {}
    rows = (
        db.query(Chat.id, Chat.title)
        .join(ChatMember, ChatMember.chat_id == Chat.id)
        .filter(
            Chat.id.in_(scoped),
            Chat.workspace_id == workspace,
            Chat.kind == CHAT_KIND_ROOM,
            ChatMember.user_id == viewer_user_id,
            ChatMember.left_at.is_(None),
        )
        .all()
    )
    return {str(row.id): row.title for row in rows}


def _shown_room(value: Any, titles: Mapping[str, Optional[str]]) -> Any:
    parsed = _as_uuid(value)
    if parsed is None:
        return value
    key = str(parsed)
    if key in titles:
        return {MEMBER_KEY: True, TITLE_KEY: titles[key]}
    return {MEMBER_KEY: False, TITLE_KEY: None}


def with_rooms(
    db: Session,
    workspace_id: Any,
    record_type: RecordType,
    answers: Sequence[Dict[str, Any]],
    viewer_user_id: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """``answers`` (served records) with each ``room`` field resolved for ``viewer_user_id`` (module docstring).
    A type with no ``room`` field, or answers holding none, reads nothing."""
    room_fields = frozenset(field.name for field in record_type.fields if field.type == FIELD_ROOM)
    if not room_fields:
        return list(answers)
    seen: List[uuid.UUID] = []
    seen_set = set()
    for answer in answers:
        data = answer.get(DATA_KEY) or {}
        for name in room_fields:
            parsed = _as_uuid(data.get(name))
            if parsed is not None and parsed not in seen_set:
                seen_set.add(parsed)
                seen.append(parsed)
    if not seen:
        return list(answers)
    titles = _member_titles(db, workspace_id, seen, viewer_user_id)
    return [
        {
            **answer,
            DATA_KEY: {
                name: _shown_room(value, titles) if name in room_fields else value
                for name, value in (answer.get(DATA_KEY) or {}).items()
            },
        }
        for answer in answers
    ]


__all__ = ["MEMBER_KEY", "TITLE_KEY", "with_rooms"]
