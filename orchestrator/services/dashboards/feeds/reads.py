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
* ``params`` are the parameters the route takes that make sense on a dashboard, each with the values it allows.
* ``outline`` is the structure of the route's answer, in Shapes' outline form: each is ``outline_of_core_structure`` of an
  example answer written by hand from the route's code, every list holding one example item, so a declared
  outline's lists say a length of one. ``tests/test_prd300_w1_feeds_reads.py`` holds each to the route's real
  answer on an empty workspace.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from fastapi.encoders import jsonable_encoder
from sqlalchemy.orm import Session

from core.auth.dependencies import RequestContext
from core.auth.workspace_admin import WORKSPACE_ADMIN_ROLES, WORKSPACE_QUESTION_READER_ROLES
from services.dashboards.shapes.outline import outline_of_core_structure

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
                                          "avg_completion_seconds": 0.0}],
                              "total_agents": 0, "period": KPI_DEFAULT_PERIOD}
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
    "ACTIVITY_STATS", "AGENT_PERFORMANCE", "AGENT_REPORTS", "BOARD_STATS", "COST_TRACKER", "NAMED_READS",
    "NEEDS_YOU", "NamedRead", "PLAYBOOK_METRICS", "SCHEDULE", "may_use", "read_listing",
]
