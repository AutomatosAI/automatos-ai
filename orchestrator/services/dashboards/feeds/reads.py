"""PRD-300 §5.5 (US-110): core's named reads, the closed list an ``automatos`` feed may name.

Each read calls its route's own function, so a tile shows what the Command Center shows, for the same caller:
``run(db, ctx, params)`` gives the route's answer for that ``RequestContext`` as plain JSON data. A FastAPI route
function called directly keeps its ``Query(...)`` default objects for anything left out, so every argument is given
by name, a parameter the feed leaves out taking the route's own default. The ``api`` module is imported inside
each run, as ``services/`` does elsewhere, so no import cycle forms.

* ``managers_only`` is true for the three KPI reads: their router asks for a workspace owner or admin
  (``core.auth.workspace_admin.require_workspace_admin``), a dependency that does not run when the function is
  called directly. ``may_use`` keeps the same rule by the caller's workspace role: the owner and admin roles
  (``WORKSPACE_ADMIN_ROLES``) for those three, any workspace role for the rest (their routes let any member in).
* ``deliverables.recent`` (PRD-300 W2, G9) is the one read that is not one route answer as it is: it calls the
  Deliverables list route (``api.deliverables.list_deliverables``, which asks only for the caller's workspace)
  twice, with the filters the Deliverables page's feed sends (heartbeats left out), and answers new plain data
  (``deliverables_recent``). A list answer that is not a success raises ``DeliverablesUnread``, so the tile
  fails rather than shows 0.
* ``params`` are the parameters the route takes that make sense on a dashboard, each with the values it allows.
* ``outline`` is the structure of the route's answer, in Shapes' outline form: each is ``outline_of_core_structure`` of an
  example answer written by hand from the route's code, every list holding one example item, so a declared
  outline's lists say a length of one. ``tests/test_prd300_w1_feeds_reads.py`` holds each to the route's real
  answer on an empty workspace.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from types import MappingProxyType
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from fastapi.encoders import jsonable_encoder
from sqlalchemy.orm import Session

from core.auth.dependencies import RequestContext
from core.auth.workspace_admin import WORKSPACE_ADMIN_ROLES, WORKSPACE_QUESTION_READER_ROLES
from services.dashboards.shapes.outline import outline_of_core_structure
from services.dashboards.shapes.times import ISO_FORMAT

PERIOD = "period"
PERIODS = ("1d", "7d", "30d", "90d")          # api/activity.py and api/kpi_api.py: the time windows they read
ACTIVITY_DEFAULT_PERIOD = "1d"                # get_activity_stats and get_board_stats: Query("1d")
KPI_DEFAULT_PERIOD = "30d"                    # the three KPI routes: Query("30d")
RANGE = "range"
SCHEDULE_RANGES = ("7d", "14d", "30d")        # get_activity_schedule: days_map
SCHEDULE_DEFAULT_RANGE = "7d"
ALL_AGENTS = ""                               # get_agent_reports: no ids, the agents that reported most recently

ACTIVITY_STATS, BOARD_STATS, NEEDS_YOU, SCHEDULE, AGENT_REPORTS = (
    "activity.stats", "board.stats", "needs_you", "schedule", "agent_reports")
COST_TRACKER, AGENT_PERFORMANCE, PLAYBOOK_METRICS = "cost.tracker", "agent.performance", "playbook.metrics"
DELIVERABLES_RECENT = "deliverables.recent"
DELIVERABLES_DEFAULT_PERIOD = "7d"
LATEST_MAX = 5
# The keys of a Deliverables list item (DeliverableService._row_to_dict) a tile may show; nothing else leaves.
LATEST_KEYS = ("title", "artifact_type", "agent_name", "source_type", "created_at")
# The Deliverables page's feed (frontend FEED_DEFAULT_FILTERS) leaves heartbeats out; it sets no other filter.
DELIVERABLES_PAGE_EXCLUDES = "heartbeat"
SMALLEST_LIMIT = 1                            # list_deliverables: Query(24, ge=1, le=100)
FIRST_OFFSET = 0
DAYS_SUFFIX = "d"
DELIVERABLES_UNREAD = "The Deliverables list answered that it could not be read."

# Example answers, written from each route's code (api/activity.py, services/activity_service.py,
# services/needs_you.py, api/kpi_api.py). Only their structure is kept (``outline_of_core_structure``).
_ACTIVITY_STATS_EXAMPLE = {"working_now": 0, "channels_live": 0, "completed_today": 0, "needs_attention": 0,
                           "agents_active": 0, "tasks_in_queue": 0, "period": ACTIVITY_DEFAULT_PERIOD}
_BOARD_STATS_EXAMPLE = {
    "columns": [{"status": "inbox", "count": 0}], "total_tasks": 0,
    "priorities": [{"priority": "medium", "count": 0}],
    "types": [{"type": "recipe", "count": 0, "percentage": 0.0}],
    "workload": [{"agent_id": 0, "agent_name": "", "agent_icon": None, "task_count": 0}],
}
_NEEDS_YOU_KINDS = ("review", "question", "approval", "stuck", "failed")
_NEEDS_YOU_EXAMPLE = {"total": 0, "counts": {kind: 0 for kind in _NEEDS_YOU_KINDS},
                      "rows": {kind: [] for kind in _NEEDS_YOU_KINDS}}
_SCHEDULE_EXAMPLE = {"scheduled": [], "scheduler_active": True}
_AGENT_REPORTS_EXAMPLE = {"reports": [{"agent_id": 0, "agent_name": "", "agent_icon": None, "status": "",
                                       "summary": "", "last_run": None, "execution_id": None,
                                       "latest_file_path": None}]}
_COST_TRACKER_EXAMPLE = {"total_cost": 0.0, "change_pct": 0.0, "daily_trend": [{"date": "", "cost": 0.0}],
                         "top_agents": [{"name": "", "cost": 0.0}], "period": KPI_DEFAULT_PERIOD}
_AGENT_PERFORMANCE_EXAMPLE = {"agents": [{"agent_id": 0, "name": "", "success_rate": 0.0, "tasks_completed": 0,
                                          "tasks_total": 0, "avg_completion_seconds": 0.0}],
                              "total_agents": 0, "period": KPI_DEFAULT_PERIOD}
_DELIVERABLES_RECENT_EXAMPLE = {
    "total": 0, "previous_total": 0, "change": 0, "period": DELIVERABLES_DEFAULT_PERIOD,
    "latest": [{"title": "", "artifact_type": "", "agent_name": None, "source_type": "", "created_at": ""}],
}
_PLAYBOOK_METRICS_EXAMPLE = {"playbooks": [{"recipe_id": 0, "name": "", "runs": 0, "success_pct": 0.0,
                                            "avg_duration_seconds": 0.0}],
                             "total": 0, "period": KPI_DEFAULT_PERIOD}


@dataclass(frozen=True)
class NamedRead:
    """One of core's named reads: its name, its label, whether only a manager may use it, the parameters it takes
    with their allowed values, the structure of its answer, and how it runs."""

    name: str
    label: str
    managers_only: bool
    params: Mapping[str, Tuple[str, ...]]
    outline: Any
    run: Callable[..., Any]


def _given(params: Mapping[str, Any], name: str, default: str) -> Any:
    """The feed's value for ``name``, or the route's default when it leaves it out."""
    return params.get(name, default)


def _activity_stats(db: Session, ctx: RequestContext, params: Mapping[str, Any]) -> Any:
    from api import activity

    period = _given(params, PERIOD, ACTIVITY_DEFAULT_PERIOD)
    return jsonable_encoder(activity.get_activity_stats(period=period, db=db, ctx=ctx))


def _board_stats(db: Session, ctx: RequestContext, params: Mapping[str, Any]) -> Any:
    from api import activity

    period = _given(params, PERIOD, ACTIVITY_DEFAULT_PERIOD)
    return jsonable_encoder(activity.get_board_stats(period=period, db=db, ctx=ctx))


def _needs_you(db: Session, ctx: RequestContext, params: Mapping[str, Any]) -> Any:
    from api import activity

    return jsonable_encoder(activity.get_needs_you(db=db, ctx=ctx, accept_language=None))


def _schedule(db: Session, ctx: RequestContext, params: Mapping[str, Any]) -> Any:
    from api import activity

    days = _given(params, RANGE, SCHEDULE_DEFAULT_RANGE)
    return jsonable_encoder(activity.get_activity_schedule(range=days, db=db, ctx=ctx))


def _agent_reports(db: Session, ctx: RequestContext, params: Mapping[str, Any]) -> Any:
    from api import activity

    return jsonable_encoder(activity.get_agent_reports(agent_ids=ALL_AGENTS, db=db, ctx=ctx))


def _cost_tracker(db: Session, ctx: RequestContext, params: Mapping[str, Any]) -> Any:
    from api import kpi_api

    period = _given(params, PERIOD, KPI_DEFAULT_PERIOD)
    return jsonable_encoder(kpi_api.get_cost_tracker(period=period, ctx=ctx, db=db))


def _agent_performance(db: Session, ctx: RequestContext, params: Mapping[str, Any]) -> Any:
    from api import kpi_api

    period = _given(params, PERIOD, KPI_DEFAULT_PERIOD)
    return jsonable_encoder(kpi_api.get_agent_performance(period=period, ctx=ctx, db=db))


def _playbook_metrics(db: Session, ctx: RequestContext, params: Mapping[str, Any]) -> Any:
    from api import kpi_api

    period = _given(params, PERIOD, KPI_DEFAULT_PERIOD)
    return jsonable_encoder(kpi_api.get_playbook_metrics(period=period, ctx=ctx, db=db))


class DeliverablesUnread(RuntimeError):
    """The Deliverables list answered ``success: False`` (its query failed): the read fails, so the tile shows
    ``failed`` (``view_reads.automatos_outcome``) and never a count of 0."""


def _deliverables_listed(db: Session, ctx: RequestContext, date_from: str, date_to: Optional[str],
                         limit: int) -> Mapping[str, Any]:
    """The Deliverables list route's answer for this caller, filtered as the Deliverables page's feed filters it,
    from ``date_from`` (and to ``date_to``, both inclusive). ``DeliverablesUnread`` when it is not a success."""
    from api import deliverables

    listed = deliverables.list_deliverables(
        artifact_type=None, source_type=None, source_type_exclude=DELIVERABLES_PAGE_EXCLUDES, source_id=None,
        agent_id=None, date_from=date_from, date_to=date_to, search=None, tag=None, limit=limit,
        offset=FIRST_OFFSET, ctx=ctx, db=db)
    if not isinstance(listed, Mapping) or listed.get("success") is not True:
        raise DeliverablesUnread(DELIVERABLES_UNREAD)
    return listed


def _period_days(period: Any) -> int:
    """The days of one of ``PERIODS`` ("7d" is 7); ``ValueError`` for any other value."""
    if period not in PERIODS:
        raise ValueError(f"{period!r} is not one of {PERIODS}")
    return int(period[:-len(DAYS_SUFFIX)])


def _latest_item(item: Mapping[str, Any]) -> Dict[str, Any]:
    """Only the ``LATEST_KEYS`` of a list item, those it has: no id, path, address or summary."""
    return {key: item[key] for key in LATEST_KEYS if key in item}


def deliverables_recent(db: Session, ctx: RequestContext, period: str, now: datetime) -> Dict[str, Any]:
    """``{total, previous_total, change, period, latest}``: the Deliverables made in the ``period`` up to ``now``,
    those made in the period of the same length before it, the difference, and the newest ``LATEST_MAX`` (newest
    first). Both calls take their moments from the one ``now``, written as ISO text in UTC as the list's
    ``date_from`` and ``date_to`` are compared with ``created_at``. Both bounds of the list are inclusive, so a
    Deliverable made exactly at the moment between the two periods counts in both."""
    start = now.astimezone(timezone.utc).replace(microsecond=0)
    span = timedelta(days=_period_days(period))
    since, before = (start - span).strftime(ISO_FORMAT), (start - 2 * span).strftime(ISO_FORMAT)
    this = _deliverables_listed(db, ctx, since, None, LATEST_MAX)
    previous = _deliverables_listed(db, ctx, before, since, SMALLEST_LIMIT)
    total, previous_total = int(this.get("total") or 0), int(previous.get("total") or 0)
    latest = list(this.get("deliverables") or [])[:LATEST_MAX]
    return {"total": total, "previous_total": previous_total, "change": total - previous_total, "period": period,
            "latest": [_latest_item(item) for item in latest]}


def _deliverables_recent(db: Session, ctx: RequestContext, params: Mapping[str, Any]) -> Any:
    period = _given(params, PERIOD, DELIVERABLES_DEFAULT_PERIOD)
    return jsonable_encoder(deliverables_recent(db, ctx, period, datetime.now(timezone.utc)))


_BY_PERIOD: Mapping[str, Tuple[str, ...]] = MappingProxyType({PERIOD: PERIODS})
_NO_PARAMS: Mapping[str, Tuple[str, ...]] = MappingProxyType({})


def _read(name: str, label: str, managers_only: bool, params: Mapping[str, Tuple[str, ...]], example: Any,
          run: Callable[..., Any]) -> NamedRead:
    return NamedRead(name=name, label=label, managers_only=managers_only, params=params,
                     outline=outline_of_core_structure(example), run=run)


_READS: Tuple[NamedRead, ...] = (
    _read(ACTIVITY_STATS, "Command Center: working now, live channels, done and needing attention", False,
          _BY_PERIOD, _ACTIVITY_STATS_EXAMPLE, _activity_stats),
    _read(BOARD_STATS, "Board: tasks by status, priority and type", False, _BY_PERIOD, _BOARD_STATS_EXAMPLE,
          _board_stats),
    _read(NEEDS_YOU, "Needs you: what waits for a person, by kind", False, _NO_PARAMS, _NEEDS_YOU_EXAMPLE,
          _needs_you),
    _read(SCHEDULE, "Schedule: what is due to run", False, MappingProxyType({RANGE: SCHEDULE_RANGES}),
          _SCHEDULE_EXAMPLE, _schedule),
    _read(AGENT_REPORTS, "Agent reports: each agent's latest run", False, _NO_PARAMS, _AGENT_REPORTS_EXAMPLE,
          _agent_reports),
    _read(COST_TRACKER, "Cost: spend, its daily trend and the agents that spent most", True, _BY_PERIOD,
          _COST_TRACKER_EXAMPLE, _cost_tracker),
    _read(AGENT_PERFORMANCE, "Agent performance: success rate and time for each agent", True, _BY_PERIOD,
          _AGENT_PERFORMANCE_EXAMPLE, _agent_performance),
    _read(PLAYBOOK_METRICS, "Playbooks: runs, success and time for each Playbook", True, _BY_PERIOD,
          _PLAYBOOK_METRICS_EXAMPLE, _playbook_metrics),
    _read(DELIVERABLES_RECENT, "Deliverables: how many were made, and the latest", False, _BY_PERIOD,
          _DELIVERABLES_RECENT_EXAMPLE, _deliverables_recent),
)

NAMED_READS: Mapping[str, NamedRead] = MappingProxyType({read.name: read for read in _READS})


def may_use(read: NamedRead, role: Optional[str]) -> bool:
    """Whether a caller with this workspace role may use ``read``: a workspace owner or admin for a
    ``managers_only`` read (as ``require_workspace_admin`` asks), any workspace role for the others. No role
    (a server key, or no member of the workspace) uses none."""
    allowed = WORKSPACE_ADMIN_ROLES if read.managers_only else WORKSPACE_QUESTION_READER_ROLES
    return role in allowed


def read_listing(read: NamedRead) -> Dict[str, Any]:
    """``{read, label, params, outline}``: a read as the sources list gives it, as new plain data."""
    return {"read": read.name, "label": read.label,
            "params": {name: list(values) for name, values in read.params.items()},
            "outline": copy.deepcopy(read.outline)}


__all__ = [
    "ACTIVITY_STATS", "AGENT_PERFORMANCE", "AGENT_REPORTS", "BOARD_STATS", "COST_TRACKER", "DELIVERABLES_RECENT",
    "DeliverablesUnread", "LATEST_KEYS", "LATEST_MAX", "NAMED_READS", "NEEDS_YOU", "NamedRead", "PLAYBOOK_METRICS",
    "SCHEDULE", "deliverables_recent", "may_use", "read_listing",
]
