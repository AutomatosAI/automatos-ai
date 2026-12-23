"""PRD-300 §5.3, §5.5, §5.7 (US-108, US-109): the checks a dashboard's version passes before it is stored.

In this order, the first problem answers 422 with its sentence (``checked_version``):

1. the note is at most ``NOTE_MAX`` characters;
2. the document is a dashboard page in A2UI 1.0 (``a2ui_pages.document.checked_page``, kind ``DASHBOARD``, with
   core's surface id for this dashboard): its envelope, components, tree, the A2UI library, and its bindings;
3. each feed's definition has the structure of a feed (``feeds.definition.checked_feeds``);
3b. each chart of a new kind and each figure's trend fit the feeds they read (``chart_fit.check_chart_fits``, more
   chart kinds, 14 Dec 2026);
4. the workspace may have each feed now (``feeds.allowed.check_allowed``): the app connected, the action a read
   and off the deny list, the module on, the read one of core's;
5. the workspace's limit (§5.7): the tool feeds of this version and those of every OTHER dashboard's shown
   version in the workspace are at most ``config.DASHBOARD_TOOL_FEEDS_PER_WORKSPACE``.

The same checks run again when a waiting version is approved, because a connection, the deny list or another
dashboard may have changed while it waited. A draft (PRD-300 W2, US-202) runs steps 2 to 4 alone
(``checked_document``), on the surface id it is given: it has no note and is not stored, so the workspace's
limit is not its. Nothing here writes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, Mapping, Optional, Sequence, Tuple

from sqlalchemy.orm import Session

from config import config
from core.models.module_host import PAGE_OWNER_DASHBOARD, PAGE_SHOWN, PageDocument
from services.a2ui_pages.catalogue import DASHBOARD
from services.a2ui_pages.document import PageRefused, checked_page, components_of, dashboard_surface_id, feeds_of
from services.dashboards.access import DASHBOARD_PAGE
from services.dashboards.chart_fit import check_chart_fits
from services.dashboards.feeds.allowed import check_allowed
from services.dashboards.feeds.definition import (
    KIND_DATASOURCE, KIND_TOOL, Feed, check_new_alerts, checked_feeds, where_of,
)
from services.dashboards.feeds.errors import FeedRefused
from services.dashboards.locks import TOOL_FEEDS_LOCK_NAMESPACE, hold_workspace
from services.dashboards.shapes.positions import makers_position_problem
from services.dashboards.shown import shown_digests
from services.module_host.module_pages import NOTE_MAX, UNFIT, PageProblem

DOCUMENT_WHERE = "the document"
SOURCE_KEY, KIND_KEY = "source", "kind"

NOTE_TOO_LONG = "The note is {length} characters long; a note is at most " + str(NOTE_MAX) + " characters."
OVER_THE_LIMIT = ("This version has {this} tool feeds and the workspace's other dashboards show {others}, {total} in "
                  "all, and a workspace may have at most {limit}. Take out a tool feed, or read core's numbers or a "
                  "module's records instead.")
OVER_LIVE_LIMIT = ("This version has {this} telemetry datasource feeds and the workspace's other dashboards show "
                   "{others}, {total} in all, and a workspace may have at most {limit}.")


@dataclass(frozen=True)
class CheckedVersion:
    """A version that passed every check: its document, as it is stored, and its feeds, checked."""

    document: Dict[str, Any]
    feeds: Tuple[Feed, ...]


def check_note(note: Optional[str]) -> None:
    """422 for a note longer than ``NOTE_MAX`` characters."""
    if note is not None and len(note) > NOTE_MAX:
        raise PageProblem(UNFIT, NOTE_TOO_LONG.format(length=len(note)))


def tool_feeds_in(feeds: Sequence[Feed]) -> int:
    """How many of ``feeds`` are tool feeds."""
    return sum(1 for feed in feeds if feed.kind == KIND_TOOL)


def _is_tool_definition(definition: Any) -> bool:
    """Whether a stored feed definition reads a connected app (its source's kind is ``tool``)."""
    source = definition.get(SOURCE_KEY) if isinstance(definition, Mapping) else None
    return isinstance(source, Mapping) and source.get(KIND_KEY) == KIND_TOOL


def shown_tool_feeds_elsewhere(db: Session, workspace_id: Any, dashboard_id: Any) -> int:
    """How many tool feeds the shown versions of the workspace's OTHER dashboards hold."""
    documents = (db.query(PageDocument.document)
                 .filter(PageDocument.workspace_id == workspace_id,
                         PageDocument.owner_kind == PAGE_OWNER_DASHBOARD,
                         PageDocument.page_id == DASHBOARD_PAGE,
                         PageDocument.status == PAGE_SHOWN,
                         PageDocument.owner_id != str(dashboard_id))
                 .all())
    return sum(1 for (document,) in documents for definition in feeds_of(document).values()
               if _is_tool_definition(definition))


def check_tool_feed_limit(db: Session, workspace_id: Any, dashboard_id: Any, feeds: Sequence[Feed]) -> None:
    """422, with the numbers, when this version's tool feeds and the other dashboards' shown ones together pass
    ``config.DASHBOARD_TOOL_FEEDS_PER_WORKSPACE``. Counted under the workspace's tool-feed lock
    (``locks.hold_workspace``), held until the save's transaction ends, so two saves at once never both pass it."""
    this = tool_feeds_in(feeds)
    if this == 0:
        return
    hold_workspace(db, TOOL_FEEDS_LOCK_NAMESPACE, workspace_id)
    others = shown_tool_feeds_elsewhere(db, workspace_id, dashboard_id)
    limit = int(config.DASHBOARD_TOOL_FEEDS_PER_WORKSPACE)
    if this + others > limit:
        raise PageProblem(UNFIT, OVER_THE_LIMIT.format(this=this, others=others, total=this + others, limit=limit))


def check_makers_positions(feeds: Sequence[Feed]) -> None:
    """422 with the sentence when a feed's shape names a list position past the start, for a version a server key
    or an agent writes (``shapes.positions``)."""
    for feed in feeds:
        problem = makers_position_problem(feed.shape, where_of(feed.key))
        if problem is not None:
            raise PageProblem(UNFIT, problem)


def checked_document(
    db: Session,
    workspace_id: Any,
    document: Any,
    surface_id: str,
    *,
    agent_id: Optional[int] = None,
    maker: bool = False,
    kept: FrozenSet[str] = frozenset(),
) -> CheckedVersion:
    """Steps 2 to 4 of the module docstring: ``document`` as a dashboard page on ``surface_id`` whose feeds have
    a feed's structure and that the workspace may have now; 422 with the sentence of the first that fails. With
    ``maker`` (a server key's or an agent's version), its shapes' list positions too (``check_makers_positions``).
    ``kept``: the digests of the feeds the shown version already holds, which a new alert rule's check leaves alone."""
    try:
        page = checked_page(document, kind=DASHBOARD, surface_id=surface_id, where=DOCUMENT_WHERE)
    except PageRefused as refused:
        raise PageProblem(UNFIT, refused.message) from None
    try:
        feeds = checked_feeds(page.feeds)
        check_new_alerts(feeds, kept)
        check_chart_fits(components_of(page.document), feeds)
        check_allowed(db, workspace_id, feeds, agent_id=agent_id, own_apps_only=maker)  # a maker's agent: its apps
    except FeedRefused as refused:
        raise PageProblem(UNFIT, refused.message) from None
    if maker:
        check_makers_positions(feeds)
    return CheckedVersion(document=page.document, feeds=feeds)


def datasource_feeds_in(feeds: Sequence[Feed]) -> int:
    """How many of ``feeds`` are telemetry datasource feeds."""
    return sum(1 for feed in feeds if feed.kind == KIND_DATASOURCE)


def _is_datasource_definition(definition: Any) -> bool:
    source = definition.get(SOURCE_KEY) if isinstance(definition, Mapping) else None
    return isinstance(source, Mapping) and source.get(KIND_KEY) == KIND_DATASOURCE


def shown_datasource_feeds_elsewhere(db: Session, workspace_id: Any, dashboard_id: Any) -> int:
    documents = (db.query(PageDocument.document)
                 .filter(PageDocument.workspace_id == workspace_id,
                         PageDocument.owner_kind == PAGE_OWNER_DASHBOARD,
                         PageDocument.page_id == DASHBOARD_PAGE,
                         PageDocument.status == PAGE_SHOWN,
                         PageDocument.owner_id != str(dashboard_id))
                 .all())
    return sum(1 for (document,) in documents for definition in feeds_of(document).values()
               if _is_datasource_definition(definition))


def check_datasource_feed_limit(db: Session, workspace_id: Any, dashboard_id: Any, feeds: Sequence[Feed]) -> None:
    this = datasource_feeds_in(feeds)
    if this == 0:
        return
    hold_workspace(db, TOOL_FEEDS_LOCK_NAMESPACE, workspace_id)
    others = shown_datasource_feeds_elsewhere(db, workspace_id, dashboard_id)
    limit = int(config.DASHBOARD_LIVE_FEEDS_PER_WORKSPACE)
    if this + others > limit:
        raise PageProblem(UNFIT, OVER_LIVE_LIMIT.format(this=this, others=others, total=this + others, limit=limit))


def checked_version(
    db: Session,
    workspace_id: Any,
    dashboard_id: Any,
    document: Any,
    note: Optional[str] = None,
    *,
    agent_id: Optional[int] = None,
    maker: bool = False,
) -> CheckedVersion:
    """``document`` as a version of the dashboard ``dashboard_id`` that passed every check, in the module
    docstring's order; 422 with the sentence of the first that fails. ``maker``: as ``checked_document``."""
    check_note(note)
    checked = checked_document(db, workspace_id, document, dashboard_surface_id(dashboard_id), agent_id=agent_id,
                               maker=maker, kept=shown_digests(db, workspace_id, dashboard_id))
    check_tool_feed_limit(db, workspace_id, dashboard_id, checked.feeds)
    check_datasource_feed_limit(db, workspace_id, dashboard_id, checked.feeds)
    return checked


__all__ = [
    "CheckedVersion", "NOTE_TOO_LONG", "OVER_THE_LIMIT", "check_makers_positions", "check_note", "check_tool_feed_limit", "checked_document",
    "checked_version",
    "shown_tool_feeds_elsewhere", "tool_feeds_in",
]
