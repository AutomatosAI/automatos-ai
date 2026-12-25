"""PRD-300 §5.8 (US-110): every feed's state for a dashboard's shown version and one viewer.

``feed_states`` answers ``{<feed key>: state}``, one state for EVERY key the document declares, so one feed's
failure never fails the page. A state is::

    {"status", "source", "fetched_at", "every", "error", "data", "took_ms", "tried_at", "describe"}

* **A tool feed** comes from its stored row: ``pending`` while it has never run (or has no row yet), ``stale``
  when its last good data is older than ``STALE_AFTER_INTERVALS`` of its intervals, else the row's own state with
  its data. Its ``source`` is ``{"kind": "tool", "app": <the app's display name>, "name": <the action's display
  name>}``. ``took_ms`` and ``tried_at`` are the row's last run: how long it took and when it ran, whether or not it
  worked (PRD-300 W2, US-201).
* **An automatos or a module feed** is read now, as the viewer (``view_reads``), once for all the feeds of the same
  source: ``not_yours`` with no data for a viewer who may not read it. Its ``fetched_at`` is now; it has no
  ``every``, ``took_ms`` or ``tried_at``.
* **A definition that no longer passes its check** is ``failed`` with the check's sentence.
* ``describe`` is ``feeds/describe.py``'s: what the feed asks for and what it shows, in sentences.

``refreshed_at`` is the latest ``fetched_at`` of the dashboard's tool feeds, or None when none has data.

``data_model_of`` gives the data model a read adds to the stored document (``{"feeds": states}``). Nothing here
writes.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

from sqlalchemy.orm import Session

from core.auth.dependencies import RequestContext
from core.models.composio_cache import ComposioActionCache
from core.models.dashboards import Dashboard, DashboardFeedValue, TelemetryDatasource
from services.a2ui_pages.catalogue import FEEDS_ROOT
from services.dashboards.answers import plain, when
from services.dashboards.feed_rows import SCHEDULED_KINDS, STATUS_PENDING, rows_of, utc_now
from services.dashboards.feed_run import STATUS_OK, STATUS_PARTIAL, FeedOutcome
from services.dashboards.feeds.connected import app_labels, label_of
from services.dashboards.feeds.definition import KIND_AUTOMATOS, KIND_DATASOURCE, KIND_MODULE, KIND_TOOL, Feed
from services.dashboards.feeds.describe import describe, unchecked_describe
from services.dashboards.feeds.problem import STATUS_FAILED
from services.dashboards.feeds.reads import NAMED_READS
from services.dashboards.shown import FeedOrRefusal
from services.dashboards.view_reads import PageReads, automatos_outcome, module_outcome
from services.module_host.module_pages import PageCaller

STATUS_STALE = "stale"
STALE_AFTER_INTERVALS = 3
GOOD_STATUSES = (STATUS_OK, STATUS_PARTIAL)


def state_of(status: str, source: Mapping[str, Any], *, said: Mapping[str, Any], data: Any = None,
             error: Optional[str] = None, fetched_at: Optional[datetime] = None, every: Optional[int] = None,
             took_ms: Optional[int] = None, tried_at: Optional[datetime] = None,
             thresholds: Optional[Mapping[str, Any]] = None,
             alert_status: Optional[str] = None,
             alert_op: Optional[str] = None,
             alert_severity: Optional[str] = None) -> Dict[str, Any]:
    """One feed's state, as new plain data. ``said`` is the feed's ``describe``."""
    out: Dict[str, Any] = {
        "status": status, "source": plain(source), "fetched_at": when(fetched_at), "every": every,
        "error": error, "data": plain(data), "took_ms": took_ms, "tried_at": when(tried_at),
        "describe": plain(said),
    }
    if thresholds is not None:
        out["thresholds"] = plain(thresholds)
    if alert_status is not None:
        out["alert_status"] = alert_status
    if alert_op is not None:
        out["alert_op"] = alert_op
    if alert_severity is not None:
        out["alert_severity"] = alert_severity
    return out


def action_labels(db: Session, pairs: Iterable[Tuple[str, str]]) -> Dict[Tuple[str, str], str]:
    """Each ``(app, action)``'s display name from the action cache, or the action's own name."""
    wanted = tuple(set(pairs))
    if not wanted:
        return {}
    actions = tuple({action for _, action in wanted})
    rows = (db.query(ComposioActionCache.app_name, ComposioActionCache.action_name, ComposioActionCache.display_name)
            .filter(ComposioActionCache.action_name.in_(actions)).all())
    found = {(app, action): name for app, action, name in rows if name}
    return {pair: found.get(pair, pair[1]) for pair in wanted}


def is_stale(row: DashboardFeedValue, every: int, now: datetime) -> bool:
    """Whether the row's last good data is older than ``STALE_AFTER_INTERVALS`` of its intervals."""
    if row.fetched_at is None:
        return False
    fetched = row.fetched_at if row.fetched_at.tzinfo is not None else row.fetched_at.replace(tzinfo=now.tzinfo)
    return now - fetched > timedelta(seconds=STALE_AFTER_INTERVALS * int(every))


def tool_state(row: Optional[DashboardFeedValue], feed: Feed, source: Mapping[str, Any],
               now: datetime) -> Dict[str, Any]:
    """A tool or datasource feed's state from its stored row (module docstring)."""
    alert_op = str(feed.alert["op"]) if feed.alert else None
    alert_severity = str(feed.alert.get("severity", "critical")) if feed.alert else None
    if row is None or row.definition_digest != feed.digest:
        return state_of(STATUS_PENDING, source, said=describe(feed), every=feed.every,
                        thresholds=feed.thresholds, alert_op=alert_op, alert_severity=alert_severity)
    status = row.status
    if status in GOOD_STATUSES and is_stale(row, int(feed.every), now):
        status = STATUS_STALE
    return state_of(status, source, said=describe(feed), data=row.data, error=row.error,
                    fetched_at=row.fetched_at, every=feed.every, took_ms=row.duration_ms, tried_at=row.tried_at,
                    thresholds=feed.thresholds, alert_status=row.alert_status,
                    alert_op=alert_op, alert_severity=alert_severity)


def tool_sources(db: Session, feeds: Iterable[Feed]) -> Dict[str, Dict[str, Any]]:
    """Each tool feed's ``source`` for a state, by key: the app's and the action's display names."""
    tools = [feed for feed in feeds if feed.kind == KIND_TOOL]
    apps = app_labels(db, {feed.source["app"] for feed in tools})
    actions = action_labels(db, ((feed.source["app"], feed.source["action"]) for feed in tools))
    return {feed.key: {"kind": KIND_TOOL, "app": label_of(apps, feed.source["app"]),
                       "name": actions.get((feed.source["app"], feed.source["action"]), feed.source["action"])}
            for feed in tools}


def datasource_sources(db: Session, workspace_id: Any, feeds: Iterable[Feed]) -> Dict[str, Dict[str, Any]]:
    """Each datasource feed's ``source`` for a state, by key: connection name and engine."""
    ds_feeds = [feed for feed in feeds if feed.kind == KIND_DATASOURCE]
    if not ds_feeds:
        return {}
    rows = (
        db.query(TelemetryDatasource.id, TelemetryDatasource.name, TelemetryDatasource.engine)
        .filter(TelemetryDatasource.workspace_id == workspace_id)
        .all()
    )
    by_id = {str(ds_id): (name, engine) for ds_id, name, engine in rows}
    result: Dict[str, Dict[str, Any]] = {}
    for feed in ds_feeds:
        conn_id = str(feed.source["connection_id"])
        name, engine = by_id.get(conn_id, (conn_id, feed.source.get("engine")))
        result[feed.key] = {"kind": KIND_DATASOURCE, "connection_id": conn_id, "engine": engine, "name": name}
    return result


def read_source(feed: Feed) -> Dict[str, Any]:
    """An automatos or module feed's ``source`` for a state."""
    if feed.kind == KIND_AUTOMATOS:
        read = NAMED_READS.get(feed.source["read"])
        return {"kind": KIND_AUTOMATOS, "read": feed.source["read"],
                "name": read.label if read is not None else feed.source["read"]}
    return {"kind": KIND_MODULE, "module": feed.source["module"], "name": feed.source["type"]}


def outcome_state(outcome: FeedOutcome, feed: Feed, source: Mapping[str, Any], now: datetime) -> Dict[str, Any]:
    """A view-time read's outcome as a state, read now."""
    return state_of(outcome.status, source, said=describe(feed), data=outcome.data, error=outcome.error,
                    fetched_at=now)


def refused_state(sentence: str) -> Dict[str, Any]:
    """The state of a feed whose definition does not pass its check: ``failed`` with the check's sentence."""
    return state_of(STATUS_FAILED, {"kind": None, "name": None}, said=unchecked_describe(), error=sentence)


def refreshed_at(states: Mapping[str, Mapping[str, Any]]) -> Optional[str]:
    """The latest ``fetched_at`` of the scheduled (tool/datasource) feeds among ``states``, or None."""
    times = [state["fetched_at"] for state in states.values()
             if (state.get("source") or {}).get("kind") in SCHEDULED_KINDS and state.get("fetched_at")]
    return max(times, key=datetime.fromisoformat) if times else None


def _read_now(db: Session, ctx: Optional[RequestContext], viewer: PageCaller, feed: Feed, now: datetime,
              reads: PageReads) -> FeedOutcome:
    """An automatos or module feed read now, as the viewer, its read shared through ``reads``."""
    if feed.kind == KIND_AUTOMATOS:
        return automatos_outcome(db, ctx, viewer, feed, now, reads=reads)
    return module_outcome(db, viewer, feed, now, reads=reads)


def feed_states(db: Session, ctx: Optional[RequestContext], caller: PageCaller, dashboard: Dashboard,
                feeds: Mapping[str, FeedOrRefusal], now: Optional[datetime] = None) -> Dict[str, Dict[str, Any]]:
    """``{<feed key>: state}`` for the shown version's ``feeds`` (``shown.feeds_by_key``) and this viewer."""
    moment = now or utc_now()
    checked = [feed for feed in feeds.values() if isinstance(feed, Feed)]
    rows = rows_of(db, dashboard.workspace_id, dashboard.id) if any(f.kind in SCHEDULED_KINDS for f in checked) else {}
    sources = {**tool_sources(db, checked), **datasource_sources(db, dashboard.workspace_id, checked)}
    reads = PageReads()
    states: Dict[str, Dict[str, Any]] = {}
    for key, feed in feeds.items():
        if not isinstance(feed, Feed):
            states[key] = refused_state(feed)
        elif feed.kind in SCHEDULED_KINDS:
            states[key] = tool_state(rows.get(key), feed, sources[key], moment)
        else:
            outcome = _read_now(db, ctx, caller, feed, moment, reads)
            states[key] = outcome_state(outcome, feed, read_source(feed), moment)
    return states


def data_model_of(states: Mapping[str, Any]) -> Dict[str, Any]:
    """The data model a read serves: ``{"feeds": states}``."""
    return {FEEDS_ROOT: plain(states)}


__all__ = [
    "STALE_AFTER_INTERVALS", "STATUS_STALE", "action_labels", "data_model_of", "datasource_sources", "feed_states",
    "is_stale", "outcome_state", "read_source", "refreshed_at", "refused_state", "state_of", "tool_sources",
    "tool_state",
]
