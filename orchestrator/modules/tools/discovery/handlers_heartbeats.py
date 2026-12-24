"""PRD-299 wave 4 (agents): an agent's heartbeat runs, the workspace's heartbeats, and a heartbeat run now.

Each reads and runs what its REST route does, through the same functions:

- ``get_agent_heartbeat_history``: ``services.heartbeat_history.agent_runs``
  (``GET /api/heartbeat/agents/{id}/history`` and ``GET /api/heartbeat/{id}/executions``, in one run shape),
  the latest ``limit`` runs (1 to 100, 20 by default);
- ``list_agent_heartbeats``: ``services.heartbeat_history.workspace_heartbeats_page``
  (``GET /api/heartbeat/workspace``), at most ``limit`` (1 to 200, 100 by default); ``total`` counts every
  agent with a heartbeat, before the cut, and ``more`` says when the listing was cut;
- ``run_agent_heartbeat``: ``HeartbeatService.run_agent_heartbeat`` (``POST /api/heartbeat/agents/{id}/run``):
  one tick now, outside the heartbeat's active hours and its cooldown. It is refused while that agent's tick
  is already running, once the workspace has used its Run now allowance (``run_now_refusal``, one count
  with the orchestrator's Run now), and when that allowance cannot be checked (the store is unreachable: the
  action fails closed, where the route lets the run through). The answer is the run's status, checks, actions
  and tokens; a run that was skipped or failed answers ``success: False`` and says why in ``error``.

On a server key's turn the run waits for a person (``heartbeat_key_writes``); after the yes the handler holds
the key's rule again, runs the tick as the workspace's own (``as_the_workspaces_own``) and reads the answer as
a key reads a run (``heartbeat_key_view``). The reads are read the same way. Database work runs in the
threadpool; a read or a run that fails is logged and answered with one sentence.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, Mapping, Optional, Tuple

from starlette.concurrency import run_in_threadpool

from modules.tools.discovery.agent_read_args import AGENT_ID, NOT_FOUND, agent_number, agent_of, bounded_limit
from modules.tools.discovery.heartbeat_key_view import (
    heartbeats_as_a_key_reads, read_as_a_key, run_answer_as_a_key_reads, runs_as_a_key_reads,
)

logger = logging.getLogger(__name__)

RUNS_DEFAULT, RUNS_MOST = 20, 100
HEARTBEATS_DEFAULT, HEARTBEATS_MOST = 100, 200
RUNS_UNREAD = "The agent's heartbeat runs could not be read just now. Try again later."
HEARTBEATS_UNREAD = "The workspace's heartbeats could not be read just now. Try again later."
NOT_RUN = "The heartbeat could not be run just now. Try again later."
ALREADY_RUNNING = "Agent {id}'s heartbeat is running now. Wait for it to finish, then run it again."
NO_REASON = "The heartbeat did not run to its end."
DID_NOT_RUN = ("skipped", "error")  # the statuses of a run that did not start, or failed
TICK_KEY = "agent_{id}"
RUN_FIELDS = ("status", "reason", "findings", "actions_taken", "tokens_used")


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


def _runs(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    from services.heartbeat_history import agent_runs

    agent_id, refusal = agent_number(params.get(AGENT_ID))
    limit, too_many = bounded_limit(params.get("limit"), RUNS_DEFAULT, RUNS_MOST)
    if refusal or too_many:
        return _failed(refusal or too_many)
    agent = agent_of(db, workspace_id, agent_id)
    if agent is None:
        return _failed(NOT_FOUND)
    runs = agent_runs(db, workspace_id, agent_id, limit)
    return {"success": True, "agent_id": agent_id, "agent_name": agent.name, "runs": runs, "count": len(runs)}


@read_as_a_key(runs_as_a_key_reads)  # PRD-299: a key reads no failure text, and tokens with analytics:read
async def get_agent_heartbeat_history(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """One agent's latest heartbeat runs, newest first."""
    try:
        return await run_in_threadpool(_runs, db, workspace_id, dict(params or {}))
    except Exception:  # noqa: BLE001 — logged; answered with one sentence
        logger.exception("[heartbeats] an agent's heartbeat runs could not be read")
        return _failed(RUNS_UNREAD)


def _heartbeats(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    from services.heartbeat_history import workspace_heartbeats_page

    limit, too_many = bounded_limit(params.get("limit"), HEARTBEATS_DEFAULT, HEARTBEATS_MOST)
    if too_many:
        return _failed(too_many)
    heartbeats, total = workspace_heartbeats_page(db, workspace_id, limit)
    return {"success": True, "heartbeats": heartbeats, "count": len(heartbeats), "total": total,
            "more": total > len(heartbeats)}


@read_as_a_key(heartbeats_as_a_key_reads)  # PRD-299: a last run's tokens with analytics:read
async def list_agent_heartbeats(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """Every agent of the workspace that has a heartbeat, with its settings, last run and next run."""
    try:
        return await run_in_threadpool(_heartbeats, db, workspace_id, dict(params or {}))
    except Exception:  # noqa: BLE001 — logged; answered with one sentence
        logger.exception("[heartbeats] the heartbeats of workspace %s could not be read", workspace_id)
        return _failed(HEARTBEATS_UNREAD)


def _runnable(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Tuple[Optional[int], Optional[str]]:
    """(the agent id to run, None) or (None, why not): on a key's turn its rule; on every turn the agent is the
    workspace's and has a heartbeat."""
    from core.security.surface import server_key_turn
    from modules.tools.discovery.heartbeat_key_writes import NO_HEARTBEAT, heartbeat_of, run_refusal

    if server_key_turn():
        refused = run_refusal(db, workspace_id, params)
        if refused:
            return None, refused
    agent_id, refusal = agent_number(params.get(AGENT_ID))
    if refusal:
        return None, refusal
    agent = agent_of(db, workspace_id, agent_id)
    if agent is None:
        return None, NOT_FOUND
    return (agent_id, None) if heartbeat_of(agent) else (None, NO_HEARTBEAT.format(id=agent_id))


def run_now_store() -> Any:
    """The Run now allowance's store, the one the heartbeat routes count in (a seam a test replaces)."""
    from api.widgets.rate_limit import RateLimitStore

    return RateLimitStore()


async def _held_back(service: Any, workspace_id: Any, agent_id: int) -> Optional[str]:
    """Why the run does not start now: the agent's tick is running, or the Run now allowance is used up or cannot
    be checked (the action fails closed)."""
    from services.heartbeat_history import run_now_refusal

    if service._running_ticks.get(TICK_KEY.format(id=agent_id)):
        return ALREADY_RUNNING.format(id=agent_id)
    refused = await asyncio.to_thread(run_now_refusal, run_now_store(), workspace_id, True)
    return refused[0] if refused is not None else None


def _why_not(run: Mapping[str, Any]) -> str:
    """Why a run was skipped or failed: the words of its last check, which is the one that ended it, else the
    detail or the reason the run itself gives."""
    checks = run.get("findings") if isinstance(run.get("findings"), list) else []
    last = checks[-1] if checks and isinstance(checks[-1], Mapping) else {}
    return str(last.get("detail") or run.get("detail") or run.get("reason") or NO_REASON)


def _as_it_went(answer: Dict[str, Any], run: Mapping[str, Any]) -> Dict[str, Any]:
    """The answer of a run that was skipped or failed says so, and why as ``run`` words it; any other as it is."""
    if answer.get("status") not in DID_NOT_RUN:
        return answer
    return {**answer, "success": False, "error": _why_not(run)}


def _run_answer(agent_id: int, result: Any) -> Dict[str, Any]:
    """The run's answer, JSON-safe: what it found and did, never the service's own timing marks."""
    said = result if isinstance(result, dict) else {}
    answer = {field: said.get(field) for field in RUN_FIELDS}
    checks = answer["findings"] if isinstance(answer["findings"], list) else []
    return _as_it_went({"success": True, "agent_id": agent_id, **answer, "findings": checks,
                        "actions_taken": answer["actions_taken"] or [], "findings_count": len(checks)}, said)


async def _run(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    from core.security.surface import as_the_workspaces_own
    from services.heartbeat_service import get_heartbeat_service

    agent_id, refusal = await run_in_threadpool(_runnable, db, workspace_id, params)
    if refusal:
        return _failed(refusal)
    service = get_heartbeat_service()
    held = await _held_back(service, workspace_id, agent_id)
    if held:
        return _failed(held)
    with as_the_workspaces_own():  # PRD-299: once a person said yes, the run is the workspace's own
        result = await service.run_agent_heartbeat(agent_id)
    return _run_answer(agent_id, result)


async def run_agent_heartbeat(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """Run one agent's heartbeat now and answer what it found and did."""
    from core.security.surface import server_key_turn

    try:
        answer = await _run(db, workspace_id, dict(params or {}))
    except Exception:  # noqa: BLE001 — logged; answered with one sentence
        logger.exception("[heartbeats] an agent's heartbeat could not be run")
        return _failed(NOT_RUN)
    if "status" not in answer or not server_key_turn():  # with no status, the run was refused before it began
        return answer
    seen = run_answer_as_a_key_reads(answer)
    return _as_it_went(seen, seen)  # the reason too, only in the words a key may read


__all__ = ["ALREADY_RUNNING", "HEARTBEATS_UNREAD", "NOT_RUN", "RUNS_UNREAD", "get_agent_heartbeat_history",
           "list_agent_heartbeats", "run_agent_heartbeat", "run_now_store"]
