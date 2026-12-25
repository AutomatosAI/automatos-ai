"""platform_list_tasks: the board, one page at a time, with one total (F424).

Night 15: the action took no offset, so a board bigger than one page could not
be read in full, and the page's own length went out as ``total`` next to the
filter's count. Six identical asks in one second counted the review column as
66, 66, 66, 31, 66 and 13. Now ``total`` is the count for the filter on every
page, ``offset``/``next_offset`` walk the rest, and the order is total
(created_at, then id: Postgres stamps one transaction's rows with one
created_at), so consecutive pages never repeat or skip a card.

F426 (night 15): Auto could not find "the Guji blog draft" waiting in Review
without its number: the action had no search. ``search`` keeps the cards whose
title, or a Deliverable on them (its title or file name), holds every word that
names the work (services/named_work.py).

F460 (night 18): "Close the done cards from last week" never reached the bulk update: the list had
no completed-date filter, so Auto could not list last week's done cards. ``completed_after`` and
``completed_before`` (ISO dates, UTC) keep the cards finished on or after the one day and before
the other.
"""

from datetime import date, datetime, time, timezone
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

from sqlalchemy import String, and_, cast, column, exists, or_, table
from sqlalchemy.orm import Session

from modules.tools.discovery.handlers_board_tasks import _visitor_view, _widget_turn, task_visitor_view
from services.deliverable_tags import CARD_SOURCE_TYPE
from services.mission_card_key_view import stop_fields_this_turn_reads
from services.named_work import search_patterns
from services.ticket_refs import by_ticket_number

# The page size the model may ask for. "Close all the blocked tasks" needs to
# SEE them all; 50 hid 121 blocked tasks behind a page (2026-09-02).
MAX_LIST_TASKS_LIMIT = 200
DEFAULT_LIST_TASKS_LIMIT = 20
# F460: the completed-date window, ISO dates (UTC): on or after the one, before the other.
COMPLETED_AFTER, COMPLETED_BEFORE = "completed_after", "completed_before"
BAD_DATE = "{key} must be a date as YYYY-MM-DD, e.g. 2026-10-12; got {value!r}."
# The Deliverables registered on a card (source_type 'task', the card's id): what search reads.
CARD_DELIVERABLES = table(
    "deliverables", column("workspace_id"), column("source_type"), column("source_id"),
    column("title"), column("file_path"), column("deleted_at"),
)


def _page(params: Dict[str, Any]) -> Tuple[int, int]:
    """(offset, limit) from the call: offset never negative, limit 1..MAX."""
    limit = min(max(int(params.get("limit") or DEFAULT_LIST_TASKS_LIMIT), 1), MAX_LIST_TASKS_LIMIT)
    offset = max(int(params.get("offset") or 0), 0)
    return offset, limit


def _envelope(rows: List[Dict[str, Any]], total: int, offset: int, limit: int) -> Dict[str, Any]:
    """One page and where it sits: ``total`` is the filter's, never the page's."""
    after = offset + len(rows)
    # F442: where the page sits before its rows, so a cut answer never loses total and next_offset.
    return {"success": True, "total": total, "offset": offset, "limit": limit, "returned": len(rows),
            "next_offset": after if after < total else None, "tasks": rows}


def _agent_ids_named(db: Session, workspace_id: UUID, name: str) -> List[int]:
    """The ids of the workspace's agents called ``name`` (any case). Two agents may share a name, and one that is
    switched off still has its cards: the list covers them all, so its total is never one namesake's alone."""
    from sqlalchemy import func as sa_func

    from core.models import Agent

    return [agent_id for (agent_id,) in db.query(Agent.id).filter(
        Agent.workspace_id == workspace_id,
        sa_func.lower(Agent.name) == name.lower(),
    ).all()]


def _filtered(query: Any, params: Dict[str, Any]) -> Any:
    """Status, priority, tags, completed-date and search filters. BoardTask.tags is JSONB, so .contains([...])
    compiles to ``tags @> [...]``: a task carrying ALL the tags. HARNESS finds its
    own '[HARNESS]' tasks (tagged 'harness' + 'rx:{id}') this way."""
    from core.models.core import BoardTask

    if params.get("status"):
        query = query.filter(BoardTask.status == params["status"])
    if params.get("priority"):
        query = query.filter(BoardTask.priority == params["priority"])
    tags = params.get("tags")
    tags = [tags] if isinstance(tags, str) else tags
    if isinstance(tags, list) and tags:
        query = query.filter(BoardTask.tags.contains(tags))
    return named_filter(_completed_window(query, params), params.get("search"))


def _day_start(value: Any) -> datetime:
    """The start (00:00 UTC) of the ISO date ``value`` ("2026-10-12", or a datetime's day); ValueError
    when it is no date."""
    day = date.fromisoformat(str(value).strip()[:10])
    return datetime.combine(day, time.min, tzinfo=timezone.utc)


def completed_window_error(params: Dict[str, Any]) -> Optional[str]:
    """Why the completed-date window can't be read (F460), or None."""
    for key in (COMPLETED_AFTER, COMPLETED_BEFORE):
        if params.get(key):
            try:
                _day_start(params[key])
            except ValueError:
                return BAD_DATE.format(key=key, value=params[key])
    return None


def _completed_window(query: Any, params: Dict[str, Any]) -> Any:
    """F460: the cards finished on or after ``completed_after`` and before ``completed_before``."""
    from core.models.core import BoardTask

    if params.get(COMPLETED_AFTER):
        query = query.filter(BoardTask.completed_at >= _day_start(params[COMPLETED_AFTER]))
    if params.get(COMPLETED_BEFORE):
        query = query.filter(BoardTask.completed_at < _day_start(params[COMPLETED_BEFORE]))
    return query


def _on_card(pattern: str) -> Any:
    """A Deliverable on the card whose title or file name holds ``pattern``."""
    from core.models.core import BoardTask

    d = CARD_DELIVERABLES.c
    return exists().where(and_(
        d.workspace_id == BoardTask.workspace_id, d.source_type == CARD_SOURCE_TYPE,
        d.source_id == cast(BoardTask.id, String), d.deleted_at.is_(None),
        or_(d.title.ilike(pattern), d.file_path.ilike(pattern)),
    ))


def named_filter(query: Any, raw: Any) -> Any:
    """F426: the cards whose title, or a Deliverable on them, holds every word of ``raw``.
    A widget turn holds tasks:read, not the Deliverables: it searches titles only. P256-FIX-N17-10
    (F449): the work the owner describes is found by this same search (``described_work``)."""
    from core.models.core import BoardTask

    titles_only = _widget_turn()
    for pattern in search_patterns(raw):
        on_title = BoardTask.title.ilike(pattern)
        query = query.filter(on_title if titles_only else or_(on_title, _on_card(pattern)))
    return query


def agent_names(db: Session, tasks: List[Any]) -> Dict[int, str]:
    """The name of each card's agent, by the agent's id."""
    agent_ids = {t.assigned_agent_id for t in tasks if t.assigned_agent_id}
    if not agent_ids:
        return {}
    from core.models import Agent

    return {a.id: a.name for a in db.query(Agent).filter(Agent.id.in_(agent_ids)).all()}


def _owner_row(task: Any, agents: Dict[int, str]) -> Dict[str, Any]:
    return {
        "id": task.id,
        "title": task.title,
        "description": task.description,
        "status": task.status,
        "priority": task.priority,
        "tags": task.tags or [],
        "assigned_agent": agents.get(task.assigned_agent_id, "unassigned"),
        "created_at": str(task.created_at) if task.created_at else None,
        "started_at": str(task.started_at) if task.started_at else None,
        "completed_at": str(task.completed_at) if task.completed_at else None,
        "error_message": task.error_message,
    }


@by_ticket_number  # PRD-252 R4: takes #0042, answers with numbers
async def list_board_tasks(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """One page of the workspace's board tasks, newest first, with the filter's total."""
    from core.models.core import BoardTask

    offset, limit = _page(params)
    if (bad_date := completed_window_error(params)) is not None:
        return {"success": False, "error": bad_date}
    query = _filtered(db.query(BoardTask).filter(BoardTask.workspace_id == workspace_id), params)
    agent_name = params.get("assigned_agent_name")
    if agent_name:
        agent_ids = _agent_ids_named(db, workspace_id, agent_name)
        if not agent_ids and _widget_turn():
            # F155: a widget turn cannot tell a name no agent has from an agent
            # with no tickets: who the agents are is agents:read's, not tasks:read's.
            return _envelope([], 0, offset, limit)
        if not agent_ids:
            return {**_envelope([], 0, offset, limit), "note": f"No agent named '{agent_name}' found"}
        query = query.filter(BoardTask.assigned_agent_id.in_(agent_ids))

    total = int(query.count())
    tasks = query.order_by(BoardTask.created_at.desc(), BoardTask.id.desc()).offset(offset).limit(limit).all()
    if _visitor_view():  # PRD-299 US-103: a server key holding tasks:read reads the owner's rows
        return _envelope([task_visitor_view(t) for t in tasks], total, offset, limit)
    # A server key reads why a Mission stopped as one fixed sentence, as GET /api/v1/tasks gives it;
    # a card that waits says what for (blocked_reason), on a row that has one.
    agents, stops = agent_names(db, tasks), stop_fields_this_turn_reads(db, workspace_id, tasks)
    rows = [{**_owner_row(t, agents), **stops[t.id]} for t in tasks]
    return _envelope(rows, total, offset, limit)
