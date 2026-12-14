"""Workspace-scoped @mentions for board tasks (PRD-304 Wave 2).

Parses ``@<handle>`` tokens from board descriptions, notes, and review feedback,
resolves them strictly against active ``workspace_members`` in the task's own
workspace (matching ``LOWER(users.username)`` or ``LOWER(SPLIT_PART(users.email, '@', 1))``),
and inserts one user-scoped in-app ``notifications`` row per mentioned teammate
(excluding the author, deduplicated, never leaking cross-workspace users).
"""
from __future__ import annotations

import logging
import re
from typing import Iterable, List, Optional, Tuple
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.orm import Session

from core.services.notification_columns import fit_columns

logger = logging.getLogger(__name__)

_MENTION_RE = re.compile(r"(?<![A-Za-z0-9._+-])@([A-Za-z0-9][A-Za-z0-9._-]{1,63})")
MAX_HANDLES_PER_UPDATE = 20
BOARD_MENTION_EVENT = "board_mention"
BOARD_LINK_TYPE = "board_task"

_RESOLVE_MEMBERS_SQL = text(
    "SELECT DISTINCT u.id "
    "FROM workspace_members wm "
    "JOIN users u ON u.id = wm.user_id "
    "WHERE wm.workspace_id = CAST(:ws_id AS uuid) "
    "  AND wm.is_active = TRUE "
    "  AND u.is_active IS NOT FALSE "
    "  AND ("
    "    LOWER(COALESCE(u.username, '')) = ANY(:handles) "
    "    OR LOWER(SPLIT_PART(COALESCE(u.email, ''), '@', 1)) = ANY(:handles)"
    "  ) "
    "ORDER BY u.id"
)

_INSERT_NOTIFICATION_SQL = text(
    "INSERT INTO notifications "
    "(workspace_id, user_id, event_type, title, message, "
    " link_type, link_id, agent_id, agent_name, status, created_at) "
    "VALUES (CAST(:ws_id AS uuid), :user_id, :event_type, :title, :message, "
    " :link_type, :link_id, NULL, NULL, 'unread', clock_timestamp())"
)


def extract_mention_handles(texts: Iterable[Optional[str]]) -> Tuple[str, ...]:
    """Return unique lowercase ``@handle`` tokens in order of appearance, capped."""
    seen: dict[str, None] = {}
    for chunk in texts:
        if not isinstance(chunk, str) or "@" not in chunk:
            continue
        for match in _MENTION_RE.finditer(chunk):
            handle = match.group(1).rstrip(".-_").lower()
            if len(handle) >= 2 and handle not in seen:
                seen[handle] = None
                if len(seen) >= MAX_HANDLES_PER_UPDATE:
                    return tuple(seen.keys())
    return tuple(seen.keys())


def resolve_mentioned_user_ids(
    db: Session,
    workspace_id: UUID | str,
    handles: Tuple[str, ...],
    *,
    exclude_user_id: Optional[int] = None,
) -> List[int]:
    """Resolve ``handles`` strictly against active members of ``workspace_id``."""
    if not handles:
        return []
    rows = db.execute(
        _RESOLVE_MEMBERS_SQL,
        {"ws_id": str(workspace_id), "handles": list(handles)},
    ).fetchall()
    return [int(r[0]) for r in rows if exclude_user_id is None or int(r[0]) != int(exclude_user_id)]


def notify_board_mentions(
    db: Session,
    workspace_id: UUID | str,
    task_id: int,
    task_title: str,
    texts: Iterable[Optional[str]],
    *,
    author_user_id: Optional[int] = None,
) -> List[int]:
    """Emit user-scoped in-app bell notifications for ``@mentions`` in board task text.

    Runs inside the caller's transaction as a best-effort courtesy (uses a SAVEPOINT
    so a notification failure never aborts a board update). Returns notified user IDs.
    """
    chunks = tuple(texts)
    handles = extract_mention_handles(chunks)
    if not handles:
        return []
    notified: List[int] = []
    try:
        with db.begin_nested():
            user_ids = resolve_mentioned_user_ids(
                db, workspace_id, handles, exclude_user_id=author_user_id,
            )
            if not user_ids:
                return []
            excerpt = next((t.strip()[:200] for t in chunks if isinstance(t, str) and t.strip()), task_title)
            for uid in user_ids:
                params = fit_columns({
                    "ws_id": str(workspace_id),
                    "user_id": uid,
                    "event_type": BOARD_MENTION_EVENT,
                    "title": f"Mentioned on task: {task_title}",
                    "message": excerpt,
                    "link_type": BOARD_LINK_TYPE,
                    "link_id": str(task_id),
                })
                db.execute(_INSERT_NOTIFICATION_SQL, params)
                notified.append(uid)
    except Exception:
        logger.warning(
            "[BoardMentions] failed to record mentions (workspace=%s task=%s)",
            workspace_id, task_id, exc_info=True,
        )
        return []
    return notified
