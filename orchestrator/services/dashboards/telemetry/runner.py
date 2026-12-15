"""PRD-308: async execution of one datasource feed returning ``FeedOutcome``."""
from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Optional, Tuple

from sqlalchemy.orm import Session

from services.dashboards.feed_run import STATUS_OK, DbWork, FeedOutcome
from services.dashboards.feeds.definition import Feed
from services.dashboards.feeds.problem import STATUS_FAILED, STATUS_NOT_CONNECTED, STATUS_UNAVAILABLE, FeedProblem
from services.dashboards.telemetry.adapters import (
    DatasourceTarget,
    datasource_shape_outline,
    query_datasource_async,
)
from services.dashboards.telemetry.datasources import (
    MISSING_DS_MSG,
    datasource_feed_problem,
    load_datasource_target,
)
from services.dashboards.telemetry.http_client import TelemetryHttpError
from services.dashboards.telemetry.label_enforcer import QueryScopeRefused


def _load_for_run(db: Session, workspace_id: Any, feed: Feed) -> Tuple[Optional[FeedProblem], Optional[DatasourceTarget]]:
    problem = datasource_feed_problem(db, workspace_id, feed)
    if problem is not None:
        return problem, None
    return None, load_datasource_target(db, workspace_id, str(feed.source["connection_id"]))


async def run_datasource_feed(
    feed: Feed,
    workspace_id: Any,
    *,
    db_work: DbWork,
    now: Optional[datetime] = None,
    with_outline: bool = False,
) -> FeedOutcome:
    """Execute one datasource feed with fail-closed tenant enforcement and pinned HTTP."""
    started = time.monotonic()
    problem, target = await db_work(_load_for_run, workspace_id, feed)
    if problem is not None or target is None:
        took_ms = int((time.monotonic() - started) * 1000)
        msg = problem.message if problem is not None else MISSING_DS_MSG.format(key=feed.key)
        st = problem.status if problem is not None else STATUS_NOT_CONNECTED
        return FeedOutcome(st, None, msg, took_ms)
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
        )
        took_ms = int((time.monotonic() - started) * 1000)
        outline = datasource_shape_outline(shape_kind) if with_outline else None
        return FeedOutcome(STATUS_OK, data, None, took_ms, outline=outline, keys_hidden=False)
    except QueryScopeRefused as exc:
        took_ms = int((time.monotonic() - started) * 1000)
        return FeedOutcome(STATUS_FAILED, None, str(exc), took_ms)
    except TelemetryHttpError as exc:
        took_ms = int((time.monotonic() - started) * 1000)
        return FeedOutcome(STATUS_UNAVAILABLE, None, str(exc), took_ms)


__all__ = ["run_datasource_feed"]
