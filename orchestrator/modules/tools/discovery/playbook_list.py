"""platform_list_playbooks: the workspace's Playbooks, under the filters the Playbook list routes take.

The list routes (``GET /api/workflow-recipes``, its featured list and its tag counts, and the older
``GET /api/workflow-templates`` with its featured list) read the workspace's Playbooks with these filters. The
action takes the same ones (PRD-299 wave 4):

- ``featured``: only featured Playbooks (``is_featured``); ``public_only``: only public ones (``is_public``);
- ``search``: words in the name or the description (at most ``SEARCH_CHARS`` characters, read as text: a ``%``
  or ``_`` in it is matched as itself);
- ``sort_by``: popularity, created_at, use_count, average_rating or name;
- ``limit`` (1 to ``MOST_LISTED``) and ``offset`` (0 to ``FURTHEST_OFFSET``);
- ``with_tag_counts``: ``tag_counts``, ``[{name, count}]`` over every row the filters select before paging, most
  used first.

With any of these sent, the answer also gives ``total``: the rows the filters select. With none sent, the answer is
the one the action gave before: every Playbook of the workspace, by id. A turn that reads a Playbook as a visitor
(a widget's, or a server key's without playbooks:read) gets each row's visitor view under ``search``, ``limit`` and
``offset`` alone, by id: ``featured``, ``public_only`` and ``sort_by`` are ignored there, as the order or the
selection they make would show what that view hides (how often each Playbook ran, its rating, its flags), and the
tag counts are never given: that view shows no tags. No row names a person.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, NamedTuple, Optional, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from modules.tools.discovery.playbook_schedule_view import adds_each_timer

logger = logging.getLogger(__name__)

SEARCH_CHARS = 200
MOST_LISTED = 100
FURTHEST_OFFSET = 10_000
DESCRIPTION_CHARS = 200
SORTS = ("popularity", "created_at", "use_count", "average_rating", "name")
NEW_FILTERS = ("featured", "public_only", "search", "sort_by", "limit", "offset", "with_tag_counts")
NOT_TRUE_OR_FALSE = "{field} must be true or false."
SEARCH_TOO_LONG = f"search is at most {SEARCH_CHARS} characters."
SORT_UNKNOWN = "sort_by is one of: " + ", ".join(SORTS) + "."
LIMIT_OUT_OF_RANGE = f"limit is a whole number from 1 to {MOST_LISTED}."
OFFSET_OUT_OF_RANGE = f"offset is a whole number from 0 to {FURTHEST_OFFSET:,}."
LIST_FAILED = "The Playbooks could not be listed just now. Try again."
_LIKE_ESCAPE = "\\"


class Filters(NamedTuple):
    """What a call asks of the list, read and bounded."""

    featured: bool = False
    public_only: bool = False
    search: str = ""
    sort_by: Optional[str] = None
    limit: Optional[int] = None
    offset: int = 0
    with_tag_counts: bool = False
    asked: bool = False  # any of NEW_FILTERS was sent


def _whole(value: Any) -> Optional[int]:
    return value if type(value) is int else None


def _flag(params: Dict[str, Any], field: str) -> Tuple[bool, Optional[str]]:
    value = params.get(field)
    if value is None:
        return False, None
    return (value, None) if isinstance(value, bool) else (False, NOT_TRUE_OR_FALSE.format(field=field))


def _paging(params: Dict[str, Any]) -> Tuple[Optional[int], int, Optional[str]]:
    limit, offset = params.get("limit"), params.get("offset")
    if limit is not None and not (_whole(limit) is not None and 1 <= limit <= MOST_LISTED):
        return None, 0, LIMIT_OUT_OF_RANGE
    if offset is not None and not (_whole(offset) is not None and 0 <= offset <= FURTHEST_OFFSET):
        return None, 0, OFFSET_OUT_OF_RANGE
    return limit, offset or 0, None


def read_filters(params: Dict[str, Any]) -> Tuple[Filters, Optional[str]]:
    """The call's filters, or the sentence saying which one is out of bounds."""
    flags = {}
    for field in ("featured", "public_only", "with_tag_counts"):
        flags[field], said = _flag(params, field)
        if said:
            return Filters(), said
    search = params.get("search")
    if search is not None and (not isinstance(search, str) or len(search) > SEARCH_CHARS):
        return Filters(), SEARCH_TOO_LONG
    sort_by = params.get("sort_by")
    if sort_by is not None and sort_by not in SORTS:
        return Filters(), SORT_UNKNOWN
    limit, offset, said = _paging(params)
    if said:
        return Filters(), said
    asked = any(params.get(field) is not None for field in NEW_FILTERS)
    return Filters(flags["featured"], flags["public_only"], (search or "").strip(), sort_by, limit, offset,
                   flags["with_tag_counts"], asked), None


def _escaped(words: str) -> str:
    for char in (_LIKE_ESCAPE, "%", "_"):
        words = words.replace(char, _LIKE_ESCAPE + char)
    return f"%{words}%"


def filtered(db: Session, workspace_id: Any, filters: Filters) -> Any:
    """The workspace's Playbooks the filters select, unsorted and unpaged."""
    from sqlalchemy import or_

    from core.models.core import WorkflowTemplate

    query = db.query(WorkflowTemplate).filter(WorkflowTemplate.workspace_id == workspace_id)
    if filters.featured:
        query = query.filter(WorkflowTemplate.is_featured.is_(True))
    if filters.public_only:
        query = query.filter(WorkflowTemplate.is_public.is_(True))
    if filters.search:
        pattern = _escaped(filters.search)
        query = query.filter(or_(WorkflowTemplate.name.ilike(pattern, escape=_LIKE_ESCAPE),
                                 WorkflowTemplate.description.ilike(pattern, escape=_LIKE_ESCAPE)))
    return query


def ordered(query: Any, sort_by: Optional[str]) -> Any:
    """``query`` in the order ``sort_by`` names, then by id; by id alone when it names none (the list's order
    before these filters)."""
    from core.models.core import WorkflowTemplate

    column = {"popularity": WorkflowTemplate.popularity.desc(), "created_at": WorkflowTemplate.created_at.desc(),
              "use_count": WorkflowTemplate.use_count.desc(), "average_rating": WorkflowTemplate.average_rating.desc(),
              "name": WorkflowTemplate.name.asc()}.get(sort_by or "")
    return query.order_by(column, WorkflowTemplate.id) if column is not None else query.order_by(WorkflowTemplate.id)


def tag_counts(query: Any) -> List[Dict[str, Any]]:
    """``[{name, count}]`` over the tags of every row ``query`` selects, most used first (then by name)."""
    from core.models.core import WorkflowTemplate

    counts: Dict[str, int] = {}
    for (tags,) in query.with_entities(WorkflowTemplate.tags).all():
        for tag in tags if isinstance(tags, list) else []:
            if isinstance(tag, str):
                counts[tag] = counts.get(tag, 0) + 1
    return [{"name": name, "count": count}
            for name, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))]


def _owners_row(playbook: Any) -> Dict[str, Any]:
    created_at = getattr(playbook, "created_at", None)
    return {"id": playbook.id, "name": playbook.name, "template_id": playbook.template_id,
            "description": (playbook.description or "")[:DESCRIPTION_CHARS], "tags": playbook.tags or [],
            "created_at": created_at.isoformat() if created_at else None}


def _rows_view(rows: List[Any], visitor: bool) -> List[Dict[str, Any]]:
    from modules.tools.discovery.handlers_playbooks import _playbook_visitor_view

    return [_playbook_visitor_view(row) if visitor else _owners_row(row) for row in rows]


def as_a_visitor_asks(filters: Filters) -> Filters:
    """``filters`` as a visitor's view takes them: without ``featured``, ``public_only`` and ``sort_by`` (see the
    module)."""
    return filters._replace(featured=False, public_only=False, sort_by=None)


def listed(db: Session, workspace_id: Any, filters: Filters, visitor: bool) -> Dict[str, Any]:
    """The answer for ``filters``: the rows, their count, and with any filter sent the total (and the tag counts
    when asked, off a visitor's view)."""
    filters = as_a_visitor_asks(filters) if visitor else filters
    query = filtered(db, workspace_id, filters)
    page = ordered(query, filters.sort_by)
    if filters.offset:
        page = page.offset(filters.offset)
    if filters.limit is not None:
        page = page.limit(filters.limit)
    rows = page.all()
    answer: Dict[str, Any] = {"success": True, "playbooks": _rows_view(rows, visitor), "count": len(rows)}
    if filters.asked:
        answer["total"] = query.count()
    if filters.with_tag_counts and not visitor:
        answer["tag_counts"] = tag_counts(query)
    return answer


@adds_each_timer  # F290 (night 8): each playbook's timer, and its step count
async def list_playbooks(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """platform_list_playbooks (see the module)."""
    from modules.tools.discovery.playbook_key_reads import seen_as_a_visitor

    filters, said = read_filters(params or {})
    if said:
        return {"success": False, "error": said}
    try:
        return listed(db, workspace_id, filters, seen_as_a_visitor())
    except Exception:  # noqa: BLE001 — logged; the caller reads a plain sentence
        logger.exception("[playbooks] the Playbook list could not be read")
        return {"success": False, "error": LIST_FAILED}


__all__ = ["Filters", "LIST_FAILED", "MOST_LISTED", "NEW_FILTERS", "SEARCH_CHARS", "SORTS", "as_a_visitor_asks",
           "filtered", "list_playbooks", "listed", "ordered", "read_filters", "tag_counts"]
