"""Find the reported content in the caller's workspace (PRD-266 US-016a, K8).

Each resolver answers the target's excerpt (at most ``EXCERPT_MAX_CHARS``
characters) or ``None``. ``None`` covers every way the target is not the
reporter's to report: a malformed id, another workspace's row, a user's own
message, another member's private chat, a deleted Deliverable. The route maps
all of them to one 404, so a reporter learns nothing about content they cannot
see (never a 403, never a 500).

* A **message** is an assistant message of this workspace, in a chat of this
  workspace that the reporter owns or that is public. For a server key it is a
  chat its own service user holds, tagged with the end user the key names, and
  never a public one (``reporter``).
* A **room's** message (PRD-289, US-109) is the room's members', not its creator's: a person
  with an ACTIVE membership of the room may report an assistant reply in it, and nobody else, its
  creator included once they left; a server key never. A room's ``chats.user_id`` and
  ``visibility`` are never read as reaching it. "Still active in the workspace" is the route's own
  gate (``api/content_reports.REPORT_PERMISSION`` is ``services.rooms.access.ACTIVE_IN_WORKSPACE``).
* A **Deliverable** is one ``DeliverableService.get_deliverable`` finds in this
  workspace (it already leaves out deleted ones). A server key reports none.
"""

from __future__ import annotations

from typing import Any, Optional
from uuid import UUID

from sqlalchemy import and_, or_

from core.models.core import Chat, Message
from core.models.rooms import CHAT_KIND_ROOM
from modules.memory.thread_checkpoint import extract_message_text
from services.content_reports import EXCERPT_MAX_CHARS
from services.content_reports.reporter import Reporter
from services.deliverable_service import DeliverableService
from services.rooms.members import is_active_person

ASSISTANT_ROLE = "assistant"
PUBLIC_VISIBILITY = "public"
# Between a Deliverable's title and its summary in the excerpt.
TITLE_SUMMARY_SEPARATOR = " — "


def canonical_target_id(raw: str) -> Optional[str]:
    """The target id in its one canonical form (a lower-case UUID), or ``None``.

    Both target kinds are keyed by UUID. Parsing first keeps a malformed id away
    from Postgres (a failed cast would abort the request's transaction) and makes
    two spellings of one id the same report for the duplicate check.
    """
    try:
        return str(UUID(str(raw).strip()))
    except (TypeError, ValueError, AttributeError):
        return None


def clip_excerpt(text: str) -> str:
    """``text`` on one line, cut to ``EXCERPT_MAX_CHARS`` characters."""
    return " ".join((text or "").split())[:EXCERPT_MAX_CHARS]


def chats_it_may_report(reporter: Reporter) -> Any:
    """The personal chats whose replies ``reporter`` may report, as a filter on ``Chat``.

    A person: their own chats and the workspace's public ones. A server key: the chats its
    service user holds for the end user it names (or for none, when it names none). Never a room
    (``_room_reply`` decides a room by its members).
    """
    personal = Chat.kind != CHAT_KIND_ROOM
    if not reporter.is_key:
        return and_(personal, or_(Chat.user_id == reporter.pk, Chat.visibility == PUBLIC_VISIBILITY))
    if reporter.end_user_id is None:
        return and_(personal, Chat.user_id == reporter.pk, Chat.end_user_id.is_(None))
    return and_(personal, Chat.user_id == reporter.pk, Chat.end_user_id == reporter.end_user_id)


def _assistant_reply(db: Any, workspace_id: UUID, message_id: str, *where: Any) -> Optional[Any]:
    """The assistant message ``message_id`` of this workspace, in a chat of it matching ``where``."""
    return (
        db.query(Message.parts, Message.chat_id)
        .join(Chat, Chat.id == Message.chat_id)
        .filter(
            Message.id == UUID(message_id),
            Message.workspace_id == workspace_id,
            Message.role == ASSISTANT_ROLE,
            Chat.workspace_id == workspace_id,
            *where,
        )
        .first()
    )


def _room_reply(db: Any, workspace_id: UUID, reporter: Reporter, message_id: str) -> Optional[Any]:
    """The assistant message in a room the reporter is an active member of; None for anyone else,
    and always for a server key."""
    if reporter.is_key or reporter.pk is None:
        return None
    row = _assistant_reply(db, workspace_id, message_id, Chat.kind == CHAT_KIND_ROOM)
    return row if row is not None and is_active_person(db, row.chat_id, int(reporter.pk)) else None


def message_excerpt(
    db: Any, *, workspace_id: UUID, reporter: Reporter, message_id: str
) -> Optional[str]:
    """The excerpt of an assistant message the reporter may see, or ``None``."""
    row = _assistant_reply(db, workspace_id, message_id, chats_it_may_report(reporter))
    if row is None:
        row = _room_reply(db, workspace_id, reporter, message_id)
    if row is None:
        return None
    return clip_excerpt(extract_message_text(row.parts))


async def deliverable_excerpt(db: Any, *, workspace_id: UUID, deliverable_id: str) -> Optional[str]:
    """The excerpt of a live Deliverable of this workspace (title, then summary), or ``None``."""
    found = await DeliverableService(db, workspace_id).get_deliverable(deliverable_id)
    deliverable = found.get("deliverable") if found.get("success") else None
    if not deliverable:
        return None
    parts = [deliverable.get("title"), deliverable.get("summary")]
    return clip_excerpt(TITLE_SUMMARY_SEPARATOR.join(str(p) for p in parts if p))


async def resolve_target(
    db: Any, *, workspace_id: UUID, reporter: Reporter, target_type: str, target_id: str
) -> Optional[str]:
    """The excerpt of the reported content, or ``None`` when it is not the reporter's to report.

    ``target_id`` must already be canonical (``canonical_target_id``). A server key reports a
    message only.
    """
    if target_type == "message":
        return message_excerpt(
            db, workspace_id=workspace_id, reporter=reporter, message_id=target_id
        )
    if target_type == "deliverable" and not reporter.is_key:
        return await deliverable_excerpt(db, workspace_id=workspace_id, deliverable_id=target_id)
    return None


__all__ = [
    "canonical_target_id",
    "chats_it_may_report",
    "clip_excerpt",
    "deliverable_excerpt",
    "message_excerpt",
    "resolve_target",
]
