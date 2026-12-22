"""PRD-312 US-312-02 — handler for ``platform_create_room``.

Opens a Room for the signed-in driving human (RBAC-checked against ``rooms:create``, plus
``missions:read`` when ``link_task_id`` is supplied), optionally linking an existing Board Task
in the same workspace via ``services.rooms.ticket_rooms.open_room_from_ticket``.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Mapping, Optional, Sequence
from uuid import UUID

from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from config import config
from core.models.core import BoardTask
from core.models.rooms import ROOM_KIND_CHANNEL
from core.security.end_user_turn import current_end_user
from core.security.room_turn import in_a_room_turn, nobodys_authority
from core.security.surface import keyed_turn
from modules.policy.roles import workspace_has_permission
from modules.tools.discovery.actions_rooms import TITLE_MAX
from modules.tools.discovery.handlers_module_pages import role_of_user
from modules.tools.execution.owner_reasons import OWNER_REASON, SENT_WRONG
from services.rooms.audit import RoomNotSaved
from services.rooms.eligibility import JoinRefused
from services.rooms.kind_rooms import make_room
from services.rooms.kinds import KindRefused, LeftOut
from services.rooms.members import MemberRefused, active_members
from services.rooms.messages import RoomMessageRefused
from services.rooms.ticket_rooms import (
    TicketAlreadyHasRoom,
    TicketNotFound,
    open_room_from_ticket,
)
from services.ticket_numbers import (
    MAX_SEARCHED_DIGITS,
    is_bare_ref,
    is_number_ref,
    resolve_ticket_ref,
    ticket_label_for,
)

logger = logging.getLogger(__name__)

ID_MAX = 2**31 - 1
MEMBERS_IN_ONE_REQUEST_MAX = 200

ROOMS_OFF = "Rooms are not enabled on this install."
NEEDS_PERSON = "Only a signed-in person can open a room; automated or headless callers cannot."
NO_PERMISSION = "You do not have permission to create rooms in this workspace (requires rooms:create)."
NO_BOARD_READ = "You do not have permission to read board tasks in this workspace (requires missions:read)."
NEEDS_TITLE = "title is required and must be a non-empty string."
BAD_ROOM_KIND = "room_kind must be a string."
BAD_AGENT_IDS = f"agent_ids must be a list of at most {MEMBERS_IN_ONE_REQUEST_MAX} positive integer agent IDs."
BAD_INCLUDE_AUTO = "include_auto must be a boolean."
BAD_TASK_ID = "link_task_id must be a board ticket number (e.g. #0042) or positive integer task id."
TASK_NOT_FOUND = "That board task was not found in this workspace."
FAILED_CREATE = "Could not create the room just now. Try again in a moment."


def _refuse(error: str, reason: str) -> Dict[str, Any]:
    return {"success": False, "error": error, OWNER_REASON: reason}


def _safe_rollback(db: Session) -> None:
    try:
        db.rollback()
    except Exception:  # noqa: BLE001 — never hide the original error during cleanup
        logger.debug("[rooms] rollback after refusal/error failed", exc_info=True)


def _authorize_creator(
    db: Session, ws_uuid: UUID, params: Mapping[str, Any]
) -> tuple[Optional[int], Optional[str], Optional[Dict[str, Any]]]:
    """Verify rooms are enabled, a driving person is present, and their role holds ``rooms:create``."""
    if not bool(getattr(config, "ROOMS_ENABLED", False)):
        return None, None, _refuse(ROOMS_OFF, "rooms are switched off on this install")
    if keyed_turn() or nobodys_authority() or in_a_room_turn() or current_end_user() is not None:
        return None, None, _refuse(NEEDS_PERSON, "only a person in a live chat can open a room")
    raw_uid = params.get("_driving_user_id")
    if not isinstance(raw_uid, int) or isinstance(raw_uid, bool) or raw_uid <= 0 or raw_uid > ID_MAX:
        return None, None, _refuse(NEEDS_PERSON, "no signed-in person is present to open a room")
    is_super = params.get("_driving_super_admin") is True
    role = role_of_user(db, ws_uuid, raw_uid, is_super)
    if not role or not workspace_has_permission(role, "rooms:create"):
        return None, None, _refuse(NO_PERMISSION, "your role in this workspace doesn't allow creating rooms")
    return raw_uid, role, None


def _parse_title_and_kind(params: Mapping[str, Any]) -> tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]:
    raw_title = params.get("title")
    if not isinstance(raw_title, str) or not raw_title.strip():
        return None, None, _refuse(NEEDS_TITLE, SENT_WRONG)
    title = raw_title.strip()[:TITLE_MAX]

    raw_kind = params.get("room_kind")
    if raw_kind is not None and not isinstance(raw_kind, str):
        return None, None, _refuse(BAD_ROOM_KIND, SENT_WRONG)
    room_kind = (raw_kind.strip() if isinstance(raw_kind, str) else "") or ROOM_KIND_CHANNEL
    return title, room_kind, None


def _parse_optional_params(
    params: Mapping[str, Any],
) -> tuple[Optional[List[int]], Optional[bool], Optional[Dict[str, Any]]]:
    raw_agents = params.get("agent_ids")
    agent_ids: Optional[List[int]] = None
    if raw_agents is not None:
        if (
            not isinstance(raw_agents, list)
            or len(raw_agents) > MEMBERS_IN_ONE_REQUEST_MAX
            or any(not isinstance(a, int) or isinstance(a, bool) or a <= 0 or a > ID_MAX for a in raw_agents)
        ):
            return None, None, _refuse(BAD_AGENT_IDS, SENT_WRONG)
        agent_ids = list(raw_agents)
    raw_auto = params.get("include_auto")
    if raw_auto is not None and not isinstance(raw_auto, bool):
        return None, None, _refuse(BAD_INCLUDE_AUTO, SENT_WRONG)
    return agent_ids, raw_auto, None


def _parse_bare_task_num(raw_ref: Any) -> Optional[int]:
    if not is_bare_ref(raw_ref):
        return None
    digits = str(raw_ref).strip()
    if len(digits) > MAX_SEARCHED_DIGITS:
        return None
    num = int(digits)
    return num if 0 < num <= ID_MAX else None


def _number_ref_within_bounds(raw_ref: Any) -> bool:
    if not isinstance(raw_ref, str):
        return False
    body = raw_ref.strip().lstrip("#")
    parts = body.split(".")
    if not (1 <= len(parts) <= 2):
        return False
    return all(part.isascii() and part.isdigit() and 1 <= len(part) <= MAX_SEARCHED_DIGITS and 0 < int(part) <= ID_MAX for part in parts)


def _resolve_link_task_id(
    db: Session, ws_uuid: UUID, role: str, raw_ref: Any
) -> tuple[Optional[int], Optional[Dict[str, Any]]]:
    cleaned = raw_ref.strip() if isinstance(raw_ref, str) else raw_ref
    if cleaned in (None, ""):
        return None, None
    if not workspace_has_permission(role, "missions:read"):
        return None, _refuse(NO_BOARD_READ, "your role in this workspace doesn't allow reading board tasks")
    if isinstance(cleaned, bool):
        return None, _refuse(BAD_TASK_ID, SENT_WRONG)
    if is_number_ref(cleaned):
        if not _number_ref_within_bounds(cleaned):
            return None, _refuse(BAD_TASK_ID, SENT_WRONG)
        found = resolve_ticket_ref(db, ws_uuid, cleaned)
        if found is None:
            return None, _refuse(TASK_NOT_FOUND, "that board task wasn't found in this workspace")
        return int(found), None
    num = _parse_bare_task_num(cleaned)
    if num is None:
        return None, _refuse(BAD_TASK_ID, SENT_WRONG)
    by_seq = db.query(BoardTask).filter(BoardTask.workspace_id == ws_uuid, BoardTask.workspace_seq == num).first()
    if by_seq is not None:
        return int(by_seq.id), None
    by_id = db.query(BoardTask).filter(BoardTask.workspace_id == ws_uuid, BoardTask.id == num).first()
    if by_id is None:
        return None, _refuse(TASK_NOT_FOUND, "that board task wasn't found in this workspace")
    return int(by_id.id), None


def _serialize_members(db: Session, room_id: Any) -> List[Dict[str, Any]]:
    rows = active_members(db, room_id)
    out: List[Dict[str, Any]] = []
    for row in rows:
        if row.user_id is not None:
            out.append({"type": "user", "id": int(row.user_id), "role": row.role})
        elif row.agent_id is not None:
            out.append({"type": "agent", "id": int(row.agent_id), "role": row.role})
    return out


def _serialize_left_out(left_out: Sequence[LeftOut]) -> List[Dict[str, str]]:
    return [{"name": item.name, "reason": item.reason} for item in left_out]


def _open_room_or_refuse(
    db: Session,
    *,
    ws_uuid: UUID,
    creator_id: int,
    title: str,
    room_kind: str,
    task_id: Optional[int],
    agent_ids: Optional[List[int]],
    include_auto: Optional[bool],
) -> tuple[Optional[tuple[Any, Sequence[LeftOut], bool]], Optional[Dict[str, Any]]]:
    try:
        if task_id is not None:
            opened = open_room_from_ticket(
                db,
                workspace_id=ws_uuid,
                creator_id=creator_id,
                task_id=task_id,
                room_kind=room_kind,
                title=title,
                agent_ids=agent_ids,
                include_auto=include_auto,
            )
            return (opened.room, opened.left_out, opened.already_linked), None
        made = make_room(
            db,
            workspace_id=ws_uuid,
            creator_id=creator_id,
            title=title,
            room_kind=room_kind,
            members=(),
            agent_ids=agent_ids,
            include_auto=include_auto,
        )
        return (made.room, made.left_out, False), None
    except TicketNotFound as exc:
        _safe_rollback(db)
        return None, _refuse(str(exc), "that board task wasn't found in this workspace")
    except TicketAlreadyHasRoom as exc:
        _safe_rollback(db)
        return None, _refuse(str(exc), "that board task is already linked to another room")
    except (KindRefused, JoinRefused, MemberRefused, RoomMessageRefused) as exc:
        _safe_rollback(db)
        return None, _refuse(str(exc), str(exc))
    except RoomNotSaved as exc:
        _safe_rollback(db)
        return None, _refuse(str(exc), "the room couldn't be saved just now")


def _format_success_message(
    db: Session, ws_uuid: UUID, room: Any, url: str, task_id: Optional[int], already_linked: bool
) -> str:
    if task_id is None:
        return f"Opened room '{room.title}' ({room.room_kind}): {url}"
    label = ticket_label_for(db, ws_uuid, task_id)
    if already_linked:
        return f"That {label} is already linked to room '{room.title}' ({room.room_kind}): {url}"
    return f"Opened room '{room.title}' ({room.room_kind}) linked to {label}: {url}"


def _create_room_sync(db: Session, workspace_id: Any, params: Mapping[str, Any]) -> Dict[str, Any]:
    ws_uuid = workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))
    creator_id, role, auth_err = _authorize_creator(db, ws_uuid, params)
    if auth_err is not None or creator_id is None or role is None:
        return auth_err or _refuse(NEEDS_PERSON, "only a person in a live chat can open a room")

    title, room_kind, title_err = _parse_title_and_kind(params)
    if title_err is not None or title is None or room_kind is None:
        return title_err or _refuse(NEEDS_TITLE, SENT_WRONG)

    agent_ids, include_auto, opt_err = _parse_optional_params(params)
    if opt_err is not None:
        return opt_err

    task_id, task_err = _resolve_link_task_id(db, ws_uuid, role, params.get("link_task_id"))
    if task_err is not None:
        return task_err

    opened, open_err = _open_room_or_refuse(
        db,
        ws_uuid=ws_uuid,
        creator_id=creator_id,
        title=title,
        room_kind=room_kind,
        task_id=task_id,
        agent_ids=agent_ids,
        include_auto=include_auto,
    )
    if open_err is not None or opened is None:
        return open_err or _refuse(FAILED_CREATE, "the room couldn't be created just now")
    room, left_out, already_linked = opened

    url = f"/rooms?room={room.id}"
    payload: Dict[str, Any] = {
        "success": True,
        "room_id": str(room.id),
        "title": room.title,
        "room_kind": room.room_kind,
        "url": url,
        "members": _serialize_members(db, room.id),
        "left_out": _serialize_left_out(left_out),
        "message": _format_success_message(db, ws_uuid, room, url, task_id, already_linked),
    }
    if task_id is not None:
        payload["linked_task_id"] = task_id
        payload["already_linked"] = already_linked
    return payload


async def create_room_action(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Async entrypoint for ``platform_create_room``."""
    try:
        return await run_in_threadpool(_create_room_sync, db, workspace_id, params or {})
    except Exception as exc:  # noqa: BLE001 — never crash tool loop; surface plain refusal
        logger.error("[rooms] platform_create_room failed: %s", exc, exc_info=True)
        await run_in_threadpool(_safe_rollback, db)
        return _refuse(FAILED_CREATE, "the room couldn't be created just now")


HANDLERS = {"platform_create_room": create_room_action}

__all__ = ["HANDLERS", "create_room_action"]
