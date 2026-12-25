"""PRD-308: async execution of one datasource feed returning ``FeedOutcome``.

A LogQL log query with a ``value`` shape counts the lines it answered, and the adapter stops reading at the feed's
limit (``adapters.clamp_query_bounds``: 50 unless the feed sets one, 200 at most). A count that reaches the limit is
only a floor, so the outcome is ``partial`` with ``partial_said.CAPPED`` ("At least 50: the count stops at 50"),
and its tile says so. An alert rule cannot be set on such a feed (``feeds.definition``). A table of log lines that
reaches the limit is ``partial`` too, with ``partial_said.CAPPED_LINES``: how many lines there are in all is not known.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Any, Optional, Tuple

from sqlalchemy.orm import Session

from services.dashboards.feed_run import RUN_FAILED, STATUS_OK, STATUS_PARTIAL, DbWork, FeedOutcome, took_since
from services.dashboards.feeds.definition import Feed
from services.dashboards.feeds.problem import STATUS_FAILED, STATUS_NOT_CONNECTED, STATUS_UNAVAILABLE, FeedProblem
from services.dashboards.partial_said import CAPPED, CAPPED_LINES, counted
from services.dashboards.telemetry.adapters import (
    clamp_query_bounds,
    datasource_shape_outline,
    query_datasource_async,
)
from services.dashboards.telemetry.cluster_proxy import NamespacesGone
from services.dashboards.telemetry.datasources import (
    MISSING_DS_MSG,
    DatasourceSnapshot,
    datasource_feed_problem,
    load_datasource_snapshot,
    materialize_target_async,
)
from services.dashboards.telemetry.http_client import TelemetryHttpError
from services.dashboards.telemetry.label_enforcer import QueryScopeRefused
from services.dashboards.telemetry.series_labels import short_labels
from services.dashboards.telemetry.shaped import is_log_query
from services.module_host.module_pages import PageProblem

logger = logging.getLogger(__name__)


VALUE_SHAPE, VALUE_KEY = "value", "value"
TABLE_SHAPE, ROWS_KEY = "table", "rows"


def _limit_of(feed: Feed) -> int:
    """The most log lines a run of ``feed`` reads (``adapters.clamp_query_bounds``)."""
    return clamp_query_bounds(feed.source.get("range_seconds"), feed.source.get("step_seconds"),
                              feed.source.get("limit"))[2]


def capped_count(feed: Feed, data: Any) -> Optional[int]:
    """The limit a log query's count stopped at, when its ``value`` reached it (module docstring); else None."""
    if feed.shape.get("kind") != VALUE_SHAPE or not is_log_query(feed.source) or not isinstance(data, dict):
        return None
    limit, value = _limit_of(feed), data.get(VALUE_KEY)
    return limit if isinstance(value, (int, float)) and value >= limit else None


def capped_lines(feed: Feed, data: Any) -> Optional[int]:
    """The limit a log query's table stopped at, when it holds that many lines (module docstring); else None."""
    if feed.shape.get("kind") != TABLE_SHAPE or not is_log_query(feed.source) or not isinstance(data, dict):
        return None
    limit, rows = _limit_of(feed), data.get(ROWS_KEY)
    return limit if isinstance(rows, list) and len(rows) >= limit else None


def _capped_said(feed: Feed, data: Any) -> Optional[str]:
    """The sentence of a log query that stopped at its limit, a count's or a table's; None for any other answer."""
    count, lines = capped_count(feed, data), capped_lines(feed, data)
    if count is not None:
        return CAPPED.format(limit=count)
    return counted(CAPPED_LINES, lines) if lines is not None else None


def _good_outcome(feed: Feed, data: Any, took_ms: int, outline: Any) -> FeedOutcome:
    """A query that answered: ``ok``, or ``partial`` with its sentence when a log query stopped at its limit."""
    said = _capped_said(feed, data)
    return FeedOutcome(STATUS_OK if said is None else STATUS_PARTIAL, data, said, took_ms, outline=outline,
                       keys_hidden=False, declared_outline=outline)


def _load_for_run(db: Session, workspace_id: Any, feed: Feed) -> Tuple[Optional[FeedProblem], Optional[DatasourceSnapshot]]:
    problem = datasource_feed_problem(db, workspace_id, feed)
    if problem is not None:
        return problem, None
    try:
        return None, load_datasource_snapshot(db, workspace_id, str(feed.source["connection_id"]))
    except PageProblem as exc:
        return FeedProblem(STATUS_UNAVAILABLE, exc.message), None


async def run_datasource_feed(
    feed: Feed,
    workspace_id: Any,
    *,
    db_work: DbWork,
    now: Optional[datetime] = None,
    with_outline: bool = False,
) -> FeedOutcome:
    """Execute one datasource feed with fail-closed tenant enforcement and pinned HTTP. Never raises, as
    ``feed_run.run_tool_feed``: anything unexpected is logged and is a failed run (``RUN_FAILED``), so one feed's
    error never stops the others a draft or a tick runs beside it."""
    started = time.monotonic()
    try:
        return await _run_datasource(feed, workspace_id, db_work, now, with_outline, started)
    except Exception:  # anything unexpected is a failed run, logged; the provider's text never reaches a person
        logger.exception("[dashboards] the datasource feed %s of workspace %s could not be run", feed.key,
                         workspace_id)
        return FeedOutcome(STATUS_FAILED, None, RUN_FAILED, took_since(started))


async def _run_datasource(feed: Feed, workspace_id: Any, db_work: DbWork, now: Optional[datetime],
                          with_outline: bool, started: float) -> FeedOutcome:
    """``run_datasource_feed``'s steps: the datasource read, its target made, the query run and shaped."""
    problem, snapshot = await db_work(_load_for_run, workspace_id, feed)
    if problem is not None or snapshot is None:
        took_ms = int((time.monotonic() - started) * 1000)
        msg = problem.message if problem is not None else MISSING_DS_MSG.format(key=feed.key)
        st = problem.status if problem is not None else STATUS_NOT_CONNECTED
        return FeedOutcome(st, None, msg, took_ms)
    try:
        target = await materialize_target_async(snapshot)
    except PageProblem as exc:
        took_ms = int((time.monotonic() - started) * 1000)
        return FeedOutcome(STATUS_UNAVAILABLE, None, exc.message, took_ms, clears_data=isinstance(exc, NamespacesGone))
    shape_kind = str(feed.shape.get("kind") or "value")
    try:
        data, _enforced = await query_datasource_async(
            target,
            query=str(feed.source["query"]),
            shape_kind=shape_kind,
            range_seconds=feed.source.get("range_seconds"),
            step_seconds=feed.source.get("step_seconds"),
            limit=feed.source.get("limit"),
            now=now or datetime.now(timezone.utc),
            labeller=short_labels,
        )
        took_ms = int((time.monotonic() - started) * 1000)
        outline = datasource_shape_outline(shape_kind, is_log=is_log_query(feed.source)) if with_outline else None
        return _good_outcome(feed, data, took_ms, outline)
    except QueryScopeRefused as exc:
        took_ms = int((time.monotonic() - started) * 1000)
        return FeedOutcome(STATUS_FAILED, None, str(exc), took_ms)
    except TelemetryHttpError as exc:
        took_ms = int((time.monotonic() - started) * 1000)
        return FeedOutcome(STATUS_UNAVAILABLE, None, str(exc), took_ms, retry_after=exc.retry_after)


__all__ = ["capped_count", "capped_lines", "run_datasource_feed"]
