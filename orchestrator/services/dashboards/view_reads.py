"""PRD-300 §5.5, §5.8 (US-110): an ``automatos`` or ``module`` feed read when a page is opened, as the viewer.

Neither is stored: each is read with the viewer's own access every time, so nothing one person may not see is
kept for another.

* **An automatos feed** (``automatos_outcome``): the read is one of core's (``feeds.allowed.feed_problem``), the
  viewer may use it (``feeds.reads.may_use``: a manager for the three KPI reads, any workspace role otherwise),
  else ``not_yours`` with no data. Then ``read.run(db, ctx, params)``, the route's own code for this
  ``RequestContext``, and the shape, now.
* **A module feed** (``module_outcome``): the module is on and declares the type (``feed_problem``), then its
  records are read as the viewer through the service the records routes use (``records.reach.readable``): a
  viewer who may not read the type gets ``not_yours``. At most ``MODULE_RECORDS_MAX`` records are read, newest
  first, ``partial`` when there are more. The answer the shape reads is ``{"records": [{"id", "data",
  "created_at", "updated_at"}], "total": n}``, each record as the viewer may see it
  (``reach.shown_records``): a sensitive field the viewer may not see is not in it.

Each read runs inside a SAVEPOINT, so a read that fails in the database leaves the session good for the next
feed. A failure is ``failed`` with a plain sentence; the detail is logged. Nothing here raises, writes or commits.
"""
from __future__ import annotations

import copy
import logging
import time
from datetime import datetime
from typing import Any, Callable, Dict, Optional, Tuple

from sqlalchemy.orm import Session

from core.auth.dependencies import RequestContext
from services.dashboards.feed_run import STATUS_OK, STATUS_PARTIAL, FeedOutcome, took_since
from services.dashboards.feeds.allowed import feed_problem
from services.dashboards.feeds.definition import Feed
from services.dashboards.feeds.problem import STATUS_FAILED
from services.dashboards.feeds.reads import NAMED_READS, may_use
from services.dashboards.shapes.apply import apply_shape
from services.dashboards.shapes.errors import ShapeRefused
from services.dashboards.shapes.outline import outline_of
from services.module_host.module_pages import PageCaller
from services.module_host.records import reach
from services.module_host.records.access import Caller
from services.module_host.records.query import SORT_CREATED, Query, count_records, list_records, parse_where

logger = logging.getLogger(__name__)

STATUS_NOT_YOURS = "not_yours"
MODULE_RECORDS_MAX = 500
RECORD_KEYS = ("id", "data", "created_at", "updated_at")

NOT_YOURS_READ = "Your role can't see these numbers. A workspace owner or admin can."
NOT_YOURS_RECORDS = "Your role can't read these records."
READ_FAILED = "These numbers could not be read just now. Open the dashboard again in a moment."
RECORDS_FAILED = "These records could not be read just now. Open the dashboard again in a moment."


class _NotYours(Exception):
    """The viewer may not read this feed's source."""


def in_savepoint(db: Session, work: Callable[[], Any]) -> Any:
    """``work()`` inside a SAVEPOINT: rolled back to it, and raised again, when it fails."""
    with db.begin_nested():
        return work()


def _shaped(feed: Feed, answer: Any, partial: bool, now: datetime, started: float,
            with_outline: bool) -> FeedOutcome:
    """The feed's shape applied to an answer read now, with the answer's outline when asked."""
    outline = outline_of(answer) if with_outline else None
    try:
        data = apply_shape(feed.shape, answer, now=now)
    except ShapeRefused as refused:
        return FeedOutcome(STATUS_FAILED, None, refused.message, took_since(started), outline)
    return FeedOutcome(STATUS_PARTIAL if partial else STATUS_OK, data, None, took_since(started), outline)


def automatos_answer(db: Session, ctx: RequestContext, viewer: PageCaller, feed: Feed) -> Any:
    """The named read's answer for this viewer; ``_NotYours`` when the viewer may not use it."""
    read = NAMED_READS[feed.source["read"]]
    if not may_use(read, viewer.role):
        raise _NotYours()
    return in_savepoint(db, lambda: read.run(db, ctx, dict(feed.source.get("params") or {})))


def module_answer(db: Session, viewer: PageCaller, feed: Feed) -> Tuple[Dict[str, Any], bool]:
    """``({"records": [...], "total": n}, partial)``: the type's newest records as this viewer may see them;
    ``_NotYours`` when the viewer may not read the type."""
    module_id, type_name = feed.source["module"], feed.source["type"]
    try:
        target, record_type = reach.readable(db, viewer.workspace_id, Caller(role=viewer.role), module_id, type_name)
    except reach.RecordsProblem:
        raise _NotYours() from None

    def read() -> Tuple[Dict[str, Any], bool]:
        where = parse_where(record_type, feed.source.get("where") or {})
        query = Query(where=where, sort=SORT_CREATED, descending=True, limit=MODULE_RECORDS_MAX, cursor=None)
        page = list_records(db, viewer.workspace_id, module_id, record_type, query)
        total = count_records(db, viewer.workspace_id, module_id, record_type, where)
        shown = reach.shown_records(db, target, record_type, page.records, viewer_user_id=viewer.user_id)
        records = [{key: record.get(key) for key in RECORD_KEYS} for record in shown]
        return {"records": records, "total": total}, page.next_cursor is not None

    return in_savepoint(db, read)


def automatos_outcome(db: Session, ctx: RequestContext, viewer: PageCaller, feed: Feed, now: datetime,
                      with_outline: bool = False) -> FeedOutcome:
    """An automatos feed read now as the viewer (module docstring), with the outline of the read's answer when
    asked. Never raises."""
    started = time.monotonic()
    problem = feed_problem(db, viewer.workspace_id, feed)
    if problem is not None:
        return FeedOutcome(problem.status, None, problem.message, took_since(started))
    try:
        answer = automatos_answer(db, ctx, viewer, feed)
    except _NotYours:
        return FeedOutcome(STATUS_NOT_YOURS, None, NOT_YOURS_READ, took_since(started))
    except Exception:  # a read that fails is this feed's failure alone, logged
        logger.exception("[dashboards] the read %s of the feed %s failed", feed.source.get("read"), feed.key)
        return FeedOutcome(STATUS_FAILED, None, READ_FAILED, took_since(started))
    return _shaped(feed, answer, False, now, started, with_outline)


def module_outcome(db: Session, viewer: PageCaller, feed: Feed, now: datetime,
                   with_outline: bool = False) -> FeedOutcome:
    """A module feed read now as the viewer (module docstring), with the outline of the records' answer when
    asked. Never raises."""
    started = time.monotonic()
    try:
        problem = feed_problem(db, viewer.workspace_id, feed)
        if problem is not None:
            return FeedOutcome(problem.status, None, problem.message, took_since(started))
        answer, partial = module_answer(db, viewer, feed)
    except _NotYours:
        return FeedOutcome(STATUS_NOT_YOURS, None, NOT_YOURS_RECORDS, took_since(started))
    except Exception:  # a read that fails (a ``where`` the type refuses among them) is this feed's alone, logged
        logger.exception("[dashboards] the records of the feed %s could not be read", feed.key)
        return FeedOutcome(STATUS_FAILED, None, RECORDS_FAILED, took_since(started))
    return _shaped(feed, answer, partial, now, started, with_outline)


def outline_only(feed: Feed) -> Optional[Any]:
    """The declared outline of an automatos feed's read (no read is run), or None for an unknown read."""
    read = NAMED_READS.get(feed.source.get("read"))
    return copy.deepcopy(read.outline) if read is not None else None


__all__ = [
    "MODULE_RECORDS_MAX", "NOT_YOURS_READ", "NOT_YOURS_RECORDS", "READ_FAILED", "RECORDS_FAILED", "STATUS_NOT_YOURS",
    "automatos_answer", "automatos_outcome", "in_savepoint", "module_answer", "module_outcome", "outline_only",
]
