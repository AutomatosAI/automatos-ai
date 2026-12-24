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

An outline of either answer (asked by a trial) shows only the keys core knows from outside it
(``shapes.outline.outline_of``): for a module feed the type's declared field names and the names of the record
list core writes (``RECORD_LIST_KEYS``, ``RECORD_KEYS``); for an automatos feed the keys of the read's declared
outline.

Feeds of one page view that ask the same source share one read (``PageReads``): each has its own check and shape,
so they show one moment's figures, and nothing is kept after the view.

Each read runs inside a SAVEPOINT, so a read that fails in the database leaves the session good for the next
feed. A failure is ``failed`` with a plain sentence; the detail is logged. Nothing here raises, writes or commits.
"""
from __future__ import annotations

import copy
import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Dict, FrozenSet, Iterable, Optional, Tuple

from sqlalchemy.orm import Session

from core.auth.dependencies import RequestContext
from services.dashboards.feed_run import STATUS_OK, STATUS_PARTIAL, FeedOutcome, took_since
from services.dashboards.feeds.allowed import feed_problem
from services.dashboards.feeds.definition import Feed
from services.dashboards.feeds.problem import STATUS_FAILED
from services.dashboards.feeds.reads import NAMED_READS, may_use
from services.dashboards.feeds.schema_outline import declared_outline
from services.dashboards.feeds.unread_said import declared_note, fields_said
from services.dashboards.partial_said import partial_sentence, shaped_reasons
from services.dashboards.shapes.apply import rows_of, shaped_answer
from services.dashboards.shapes.errors import ShapeRefused
from services.dashboards.shapes.outline import outline_names, outline_of, sample_of
from services.module_host.module_pages import PageCaller
from services.module_host.records import reach
from services.module_host.records.access import Caller
from services.module_host.records.query import SORT_CREATED, Query, count_records, list_records, parse_where

logger = logging.getLogger(__name__)

STATUS_NOT_YOURS = "not_yours"
MODULE_RECORDS_MAX = 500
RECORD_KEYS = ("id", "data", "created_at", "updated_at")
RECORDS_KEY, TOTAL_KEY = "records", "total"
RECORD_LIST_KEYS = frozenset((RECORDS_KEY, TOTAL_KEY, *RECORD_KEYS))

NOT_YOURS_READ = "Your role can't see these numbers. A workspace owner or admin can."
NOT_YOURS_RECORDS = "Your role can't read these records."
READ_FAILED = "These numbers could not be read just now. Open the dashboard again in a moment."
RECORDS_FAILED = "These records could not be read just now. Open the dashboard again in a moment."


class _NotYours(Exception):
    """The viewer may not read this feed's source."""


@dataclass(frozen=True)
class _Read:
    """What one read gave a viewer: its ``answer`` (``partial`` when records were cut; ``known``, for a module's, the
    keys an outline of it may show), or ``ended``, the status and the sentence it ended with instead."""

    answer: Any = None
    partial: bool = False
    known: FrozenSet[str] = frozenset()
    ended: Optional[Tuple[str, str]] = None


class PageReads:
    """The reads of one page view, by one viewer: feeds with the same source share one read, a refused or a failed one
    too. Make one for each view and never keep it: an answer is this viewer's, as they asked."""

    def __init__(self) -> None:
        self._read: Dict[str, _Read] = {}

    def once(self, feed: Feed, read: Callable[[], _Read]) -> _Read:
        """What ``read`` gives for the feed's source, run the first time a feed of this view asks for it."""
        source = json.dumps(feed.source, sort_keys=True)
        if source not in self._read:
            self._read[source] = read()
        return self._read[source]


def in_savepoint(db: Session, work: Callable[[], Any]) -> Any:
    """``work()`` inside a SAVEPOINT: rolled back to it, and raised again, when it fails."""
    with db.begin_nested():
        return work()


def _shaped(feed: Feed, answer: Any, partial: bool, now: datetime, started: float,
            known: Optional[FrozenSet[str]], schema: Any = None) -> FeedOutcome:
    """The feed's shape applied to an answer read now, ``partial`` (with its sentence, ``partial_said``) when the
    records were cut or the shape left rows out, with the answer's outline showing only the ``known`` keys and what
    was said of the shape's fields when asked (None: neither): from the answer, and from the source's own
    ``schema`` alone."""
    outline = outline_of(answer, known) if known is not None else None
    asked = known is not None
    declared = declared_outline(schema) if asked and schema is not None else None
    try:
        shaped = shaped_answer(feed.shape, answer, now=now)
    except ShapeRefused as refused:
        return FeedOutcome(STATUS_FAILED, None, refused.message, took_since(started), outline,
                           declared_outline=declared)
    reasons = shaped_reasons(shaped)
    status = STATUS_PARTIAL if partial or reasons else STATUS_OK
    return FeedOutcome(status, shaped.data, partial_sentence(partial, reasons), took_since(started), outline,
                       note=fields_said(feed.shape, answer).note if asked else None,
                       declared_note=declared_note(feed.shape, schema) if asked else None, declared_outline=declared)


def automatos_answer(db: Session, ctx: RequestContext, viewer: PageCaller, feed: Feed) -> Any:
    """The named read's answer for this viewer; ``_NotYours`` when the viewer may not use it."""
    read = NAMED_READS[feed.source["read"]]
    if not may_use(read, viewer.role):
        raise _NotYours()
    return in_savepoint(db, lambda: read.run(db, ctx, dict(feed.source.get("params") or {})))


def records_schema(names: Iterable[str]) -> Dict[str, Any]:
    """The answer of a module feed as a JSON Schema: the list core writes, and the type's field ``names`` in each
    record's ``data``."""
    record = {key: {"type": "string"} for key in RECORD_KEYS}
    fields = {"type": "object", "properties": {name: {} for name in names}}
    records = {"type": "array", "items": {"type": "object", "properties": {**record, "data": fields}}}
    return {"type": "object", "properties": {RECORDS_KEY: records, TOTAL_KEY: {"type": "integer"}}}


def module_answer(db: Session, viewer: PageCaller, feed: Feed) -> Tuple[Dict[str, Any], bool, FrozenSet[str]]:
    """``({"records": [...], "total": n}, partial, known)``: the type's newest records as this viewer may see
    them, and the keys an outline of them may show (the type's declared field names and ``RECORD_LIST_KEYS``);
    ``_NotYours`` when the viewer may not read the type."""
    module_id, type_name = feed.source["module"], feed.source["type"]
    try:
        target, record_type = reach.readable(db, viewer.workspace_id, Caller(role=viewer.role), module_id, type_name)
    except reach.RecordsProblem:
        raise _NotYours() from None

    known = RECORD_LIST_KEYS | {field.name for field in record_type.fields}

    def read() -> Tuple[Dict[str, Any], bool, FrozenSet[str]]:
        where = parse_where(record_type, feed.source.get("where") or {})
        query = Query(where=where, sort=SORT_CREATED, descending=True, limit=MODULE_RECORDS_MAX, cursor=None)
        page = list_records(db, viewer.workspace_id, module_id, record_type, query)
        total = count_records(db, viewer.workspace_id, module_id, record_type, where)
        shown = reach.shown_records(db, target, record_type, page.records, viewer_user_id=viewer.user_id)
        records = [{key: record.get(key) for key in RECORD_KEYS} for record in shown]
        return {RECORDS_KEY: records, TOTAL_KEY: total}, page.next_cursor is not None, known

    return in_savepoint(db, read)


def _automatos_read(db: Session, ctx: RequestContext, viewer: PageCaller, feed: Feed) -> _Read:
    """``automatos_answer`` as a ``_Read``. Never raises."""
    try:
        return _Read(automatos_answer(db, ctx, viewer, feed))
    except _NotYours:
        return _Read(ended=(STATUS_NOT_YOURS, NOT_YOURS_READ))
    except Exception:  # a read that fails is the failure of its feeds alone, logged
        logger.exception("[dashboards] the read %s of the feed %s failed", feed.source.get("read"), feed.key)
        return _Read(ended=(STATUS_FAILED, READ_FAILED))


def _module_read(db: Session, viewer: PageCaller, feed: Feed) -> _Read:
    """``module_answer`` as a ``_Read``. Never raises."""
    try:
        answer, partial, known = module_answer(db, viewer, feed)
    except _NotYours:
        return _Read(ended=(STATUS_NOT_YOURS, NOT_YOURS_RECORDS))
    except Exception:  # a read that fails (a ``where`` the type refuses among them) is its feeds' alone, logged
        logger.exception("[dashboards] the records of the feed %s could not be read", feed.key)
        return _Read(ended=(STATUS_FAILED, RECORDS_FAILED))
    return _Read(answer, partial, known)


def automatos_outcome(db: Session, ctx: Optional[RequestContext], viewer: PageCaller, feed: Feed, now: datetime,
                      with_outline: bool = False, reads: Optional[PageReads] = None) -> FeedOutcome:
    """An automatos feed read now as the viewer (module docstring), with the outline of the read's answer when
    asked. With no request context (a server key, an agent: nobody to run the read as) it is not run: ``ok`` with no
    data. ``reads`` shares the read with the view's other feeds. Never raises."""
    started = time.monotonic()
    problem = feed_problem(db, viewer.workspace_id, feed)
    if problem is not None:
        return FeedOutcome(problem.status, None, problem.message, took_since(started))
    if ctx is None:
        return not_run_outcome(feed, took_since(started), with_outline=with_outline)
    found = (reads or PageReads()).once(feed, lambda: _automatos_read(db, ctx, viewer, feed))
    if found.ended is not None:
        return FeedOutcome(found.ended[0], None, found.ended[1], took_since(started))
    known = outline_names(NAMED_READS[feed.source["read"]].outline) if with_outline else None
    return _shaped(feed, found.answer, False, now, started, known)


def module_outcome(db: Session, viewer: PageCaller, feed: Feed, now: datetime,
                   with_outline: bool = False, reads: Optional[PageReads] = None) -> FeedOutcome:
    """A module feed read now as the viewer (module docstring), with the outline of the records' answer when
    asked. ``reads`` shares the read with the view's other feeds. Never raises."""
    started = time.monotonic()
    try:
        problem = feed_problem(db, viewer.workspace_id, feed)
    except Exception:  # a check that fails is this feed's failure alone, logged
        logger.exception("[dashboards] the records of the feed %s could not be checked", feed.key)
        return FeedOutcome(STATUS_FAILED, None, RECORDS_FAILED, took_since(started))
    if problem is not None:
        return FeedOutcome(problem.status, None, problem.message, took_since(started))
    found = (reads or PageReads()).once(feed, lambda: _module_read(db, viewer, feed))
    if found.ended is not None:
        return FeedOutcome(found.ended[0], None, found.ended[1], took_since(started))
    return _shaped(feed, found.answer, found.partial, now, started, found.known if with_outline else None,
                   records_schema(found.known))


def outline_only(feed: Feed) -> Optional[Any]:
    """The declared outline of an automatos feed's read (no read is run), or None for an unknown read."""
    read = NAMED_READS.get(feed.source.get("read"))
    return copy.deepcopy(read.outline) if read is not None else None


def not_run_outcome(feed: Feed, took_ms: int, *, with_outline: bool = False) -> FeedOutcome:
    """An automatos feed where there is nobody to run the read as: ``ok`` with no data, and a note when the shape asks
    for a list or a field the read's declared outline does not have, since no run will say it."""
    outline = outline_only(feed)
    note = _sample_note(feed, sample_of(outline)) if outline is not None else None
    return FeedOutcome(STATUS_OK, None, None, took_ms, outline if with_outline else None, note=note,
                       declared_note=note, declared_outline=outline if with_outline else None)


def _sample_note(feed: Feed, sample: Any) -> Optional[str]:
    """What the read's declared answer, as an empty sample, says of the shape's list and fields."""
    try:
        rows_of(feed.shape, sample)
    except ShapeRefused as refused:
        return refused.message
    return fields_said(feed.shape, sample).note


__all__ = [
    "MODULE_RECORDS_MAX", "NOT_YOURS_READ", "NOT_YOURS_RECORDS", "PageReads", "READ_FAILED", "RECORDS_FAILED",
    "STATUS_NOT_YOURS",
    "automatos_answer", "automatos_outcome", "in_savepoint", "module_answer", "module_outcome", "not_run_outcome",
    "outline_only", "records_schema",
]
