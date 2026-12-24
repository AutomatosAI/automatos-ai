"""An agent's heartbeat runs and the workspace's heartbeats, read the same way by the heartbeat routes and by
``platform_get_agent_heartbeat_history``, ``platform_list_agent_heartbeats`` and ``platform_run_agent_heartbeat``.

- ``agent_runs``: an agent's runs (``heartbeat_results``), newest first, each in both shapes the routes give:
  the history's (status, checks, actions, tokens, cost, time) and the executions' (the first failed check's
  words as ``error_message``, up to 500 characters, and how many checks, ``findings_count``). Each route picks its fields
  (``history_entry``, ``execution_entry``).
- ``workspace_heartbeats``: every agent of the workspace that has a heartbeat, with its settings, its last run
  and its next run as the heartbeat service's scheduler holds it; ``workspace_heartbeats_page`` the first
  ``limit`` of them and how many there are in all.
- ``run_now_refusal``: the Run now allowance of a workspace (``DEFAULT_LIMITS['heartbeat_run_now']``), one count
  for the orchestrator's heartbeat and every agent's run made now. The action's check fails closed: where the
  allowance cannot be checked, its run is refused.

Every query is held to the workspace it is given.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import text
from sqlalchemy.orm import Session

from core.utils.timestamps import utc_iso

logger = logging.getLogger(__name__)

RUN_NOW_LIMIT = "heartbeat_run_now"
RUN_NOW_LIMITER_LABEL = "run now rate limiter"
RUN_NOW_LIMITED = ("Run now is limited to {runs} runs every {seconds} seconds in a workspace. "
                   "Try again in {reset} seconds.")
RUN_NOW_UNCHECKED = ("The workspace's Run now allowance could not be checked just now, so the heartbeat was not "
                     "run. Try again in a minute.")
FAILED_CHECKS = ("error", "llm_error", "exec_error")
ERROR_CHARS = 500
HISTORY_FIELDS = ("id", "status", "findings", "actions_taken", "tokens_used", "cost", "created_at")
EXECUTION_FIELDS = ("id", "status", "started_at", "completed_at", "duration_seconds", "tokens_used", "cost",
                    "error_message", "findings_count")
AGENT_JOB = "agent_hb_{agent_id}"

_RUNS = text("""
    SELECT id, status, findings, actions_taken, tokens_used, cost, created_at
    FROM heartbeat_results
    WHERE workspace_id = :ws_id AND source_type = 'agent' AND source_id = :agent_id
    ORDER BY created_at DESC
    LIMIT :lim
""")


def _checks_of(value: Any) -> Any:
    """A run's checks as stored: a list, read from text when the row holds text (``findings`` is JSONB, so only
    a JSON string stored in it comes back as text). Text that is not JSON is logged and read as it is stored, so
    no route fails on one row."""
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except ValueError:
        logger.exception("[heartbeat] a run's findings are text that is not JSON; read as stored")
        return value


def _error_message(status: Any, checks: Any) -> Optional[str]:
    """The words of a failed run's first failed check (up to ``ERROR_CHARS``); None for any other run."""
    if status != "error" or not checks:
        return None
    for check in checks:
        if isinstance(check, dict) and check.get("check") in FAILED_CHECKS:
            return str(check.get("detail") or "")[:ERROR_CHARS]
    return None


def run_entry(row: Any) -> Dict[str, Any]:
    """One run in both shapes the routes give it (see the module)."""
    checks = _checks_of(row.findings)
    when = utc_iso(row.created_at)
    return {
        "id": row.id, "status": row.status, "findings": checks, "actions_taken": row.actions_taken,
        "tokens_used": row.tokens_used, "cost": row.cost, "created_at": when,
        "started_at": when, "completed_at": when, "duration_seconds": None,
        "error_message": _error_message(row.status, checks),
        "findings_count": len(checks) if checks and not isinstance(checks, str) else 0,
    }


def history_entry(run: Dict[str, Any]) -> Dict[str, Any]:
    """A run as the history routes give it."""
    return {field: run[field] for field in HISTORY_FIELDS}


def execution_entry(run: Dict[str, Any]) -> Dict[str, Any]:
    """A run as the executions route gives it."""
    return {field: run[field] for field in EXECUTION_FIELDS}


def agent_runs(db: Session, workspace_id: Any, agent_id: int, limit: int) -> List[Dict[str, Any]]:
    """The agent's ``limit`` latest heartbeat runs in the workspace, newest first (``run_entry``)."""
    rows = db.execute(_RUNS, {"ws_id": str(workspace_id), "agent_id": str(agent_id), "lim": limit}).fetchall()
    return [run_entry(row) for row in rows]


def _next_run_at(agent_id: int) -> Optional[str]:
    """When the scheduler next runs the agent's heartbeat; None when it holds no such job (or none runs here)."""
    from services.heartbeat_service import get_heartbeat_service

    try:
        scheduler = get_heartbeat_service()._scheduler
        job = scheduler.get_job(AGENT_JOB.format(agent_id=agent_id)) if scheduler else None
    except Exception:  # noqa: BLE001 — logged; the next run is then unknown
        logger.exception("[heartbeat] the scheduler's job for agent %s could not be read", agent_id)
        return None
    return job.next_run_time.isoformat() if job is not None and job.next_run_time else None


def _last_run(db: Session, workspace_id: Any, agent_id: int) -> Optional[Dict[str, Any]]:
    runs = agent_runs(db, workspace_id, agent_id, 1)
    if not runs:
        return None
    return {"status": runs[0]["status"], "created_at": runs[0]["created_at"], "tokens_used": runs[0]["tokens_used"]}


def heartbeat_entry(db: Session, workspace_id: Any, agent: Any, hb: Dict[str, Any]) -> Dict[str, Any]:
    """One agent's heartbeat, with its last run and its next run."""
    return {
        "id": agent.id,
        "agent_id": agent.id,
        "agent_name": agent.name,
        "agent_description": agent.description,
        "enabled": hb.get("enabled", False),
        "interval_minutes": hb.get("interval_minutes", 60),
        "prompt": hb.get("prompt", ""),
        "auto_act": hb.get("auto_act", False),
        "timezone": hb.get("timezone", "UTC"),
        "active_hours_start": hb.get("active_hours_start", "08:00"),
        "active_hours_end": hb.get("active_hours_end", "20:00"),
        "last_run": _last_run(db, workspace_id, agent.id),
        "next_run_at": _next_run_at(agent.id),
    }


def _with_a_heartbeat(db: Session, workspace_id: Any) -> List[Tuple[Any, Dict[str, Any]]]:
    """(agent, its heartbeat settings) for every agent of the workspace that has a heartbeat, by agent id."""
    from core.models import Agent

    agents = db.query(Agent).filter(Agent.workspace_id == workspace_id).order_by(Agent.id).all()
    with_one = [(agent, (agent.configuration or {}).get("heartbeat") or {}) for agent in agents]
    return [(agent, hb) for agent, hb in with_one if hb]


def workspace_heartbeats(db: Session, workspace_id: Any) -> List[Dict[str, Any]]:
    """Every agent of the workspace that has a heartbeat, by agent id."""
    return [heartbeat_entry(db, workspace_id, agent, hb) for agent, hb in _with_a_heartbeat(db, workspace_id)]


def workspace_heartbeats_page(db: Session, workspace_id: Any, limit: int) -> Tuple[List[Dict[str, Any]], int]:
    """(the first ``limit`` of the workspace's heartbeats, by agent id; how many agents have one in all)."""
    every = _with_a_heartbeat(db, workspace_id)
    return [heartbeat_entry(db, workspace_id, agent, hb) for agent, hb in every[:limit]], len(every)


def run_now_refusal(store: Any, workspace_id: Any, fail_closed: bool = False) -> Optional[Tuple[str, int]]:
    """None while the workspace has Run now allowance left (the run is counted); else the refusal's sentence and
    the seconds until a run is allowed again. ``store`` is a ``RateLimitStore``: a synchronous Redis round trip,
    so a caller on the event loop runs this in a worker thread. Where the store cannot be reached it lets the
    run through (the routes' way); with ``fail_closed`` (``platform_run_agent_heartbeat``) the run is refused
    in ``RUN_NOW_UNCHECKED`` instead."""
    from core.security.rate_limiter import DEFAULT_LIMITS

    runs, seconds = DEFAULT_LIMITS[RUN_NOW_LIMIT]
    unchecked = (False, runs, 0, seconds)
    bounded = {"when_unavailable": lambda: unchecked} if fail_closed else {}
    said = store.check(f"{RUN_NOW_LIMIT}:{workspace_id}", runs, seconds, label=RUN_NOW_LIMITER_LABEL, **bounded)
    if said[0]:
        return None
    if said is unchecked:  # the store answered with ``when_unavailable``'s own tuple: it could not be reached
        return RUN_NOW_UNCHECKED, seconds
    return RUN_NOW_LIMITED.format(runs=runs, seconds=seconds, reset=said[3]), said[3]


__all__ = ["AGENT_JOB", "RUN_NOW_LIMIT", "RUN_NOW_LIMITED", "RUN_NOW_LIMITER_LABEL", "RUN_NOW_UNCHECKED",
           "agent_runs", "execution_entry", "heartbeat_entry", "history_entry", "run_entry", "run_now_refusal",
           "workspace_heartbeats", "workspace_heartbeats_page"]
