"""
Heartbeat API Endpoints (PRD-55 US-008, PRD-72 US-003)
=======================================================

Manage and monitor heartbeat ticks for orchestrator and agents.
PRD-72 adds workspace listing, toggle, and execution history endpoints.
"""

import asyncio
import json
import logging
from datetime import datetime
from typing import Any, Dict, Optional

from fastapi import APIRouter, Body, Depends, HTTPException, Query
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import desc, func, text
from sqlalchemy.orm import Session

from api.widgets.rate_limit import RateLimitStore
from core.database.database import get_db
from core.auth.hybrid import get_request_context_hybrid
from core.auth.dependencies import RequestContext
from core.auth.super_admin import require_super_admin
from core.auth.workspace_permission import require_workspace_permission
from core.security.web_access import resolve_outbound_async
from core.models import Agent
from core.utils.timestamps import utc_iso
from core.workspaces.audit_capture import changes_to
from modules.proactive.heartbeats import HEARTBEAT_MODES, MODE_KEY, heartbeat_mode, stated_mode
from services.heartbeat_history import RUN_NOW_LIMIT, RUN_NOW_LIMITER_LABEL  # noqa: F401 (the route's names)
from services.mission_owner_names import DELETED_AGENT

logger = logging.getLogger(__name__)

# Two tiers on one router (2026-09-16):
#
# - Per-agent heartbeat routes (``/agents/{id}/*``, ``/workspace``,
#   ``/{id}/toggle``, ``/{id}/executions``) are an ordinary agent setting —
#   gated on the workspace permission matrix (``modules/policy/roles.py``)
#   exactly like editing the agent itself: ``agents:read`` to see,
#   ``agents:update`` to change, ``agents:execute`` to fire a tick. The
#   handlers scope every row to ``ctx.workspace_id``.
# - The orchestrator heartbeat's Run now and history (PRD-293 D28) are a
#   workspace setting, gated like saving it (``workspace:manage``: owners and
#   admins) and scoped to ``ctx.workspace_id``. Run now spends the workspace's
#   model budget, so it is also held to its own rate limit, ``heartbeat_run_now``.
# - The observability routes (``/status`` — every scheduler job across all
#   workspaces — and ``/analytics``) keep the PRD-143 S6 super-admin lock,
#   declared per route. ``tests/test_heartbeat_routes_workspace_gate.py`` walks
#   the route table and refuses any endpoint that carries no gate, so a new
#   route cannot land open.
#
# Before this split the whole router was ``require_super_admin`` and the agent
# editor's heartbeat tab 403'd for every workspace owner while the scheduler
# kept firing whatever the block said.
router = APIRouter(
    prefix="/api/heartbeat",
    tags=["heartbeat"],
)

_READ = Depends(require_workspace_permission("agents:read"))
_UPDATE = Depends(require_workspace_permission("agents:update"))
_EXECUTE = Depends(require_workspace_permission("agents:execute"))
_MANAGE = Depends(require_workspace_permission("workspace:manage"))
_SU = Depends(require_super_admin)

# The rate limit Run now is held to, per workspace (core/security/rate_limiter.py, RUN_NOW_LIMIT), counted in
# the shared Redis window by RateLimitStore (the api/readiness.py pattern). Redis unreachable lets the run
# through and logs an ERROR naming RUN_NOW_LIMITER_LABEL. The limit and its count are
# services.heartbeat_history's, which platform_run_agent_heartbeat counts too.
# Module-level so a test can hand it a fake Redis (RateLimitStore's redis_factory seam).
_rate_store = RateLimitStore()


# ── Heartbeat Config Schema ───────────────────────────────────────

class HeartbeatConfigPayload(BaseModel):
    enabled: bool = False
    interval_minutes: int = Field(60, ge=5, le=1440)
    inherit_active_hours: bool = True
    active_hours_start: str = "08:00"
    active_hours_end: str = "20:00"
    prompt: str = ""
    auto_act: bool = False
    # The tick's report: "auto" files a board task for the workspace's Auto, "webhook" posts to
    # webhook_url, and any other value goes to the workspace's own notification channels
    # (services/heartbeat_service.py, _dispatch_heartbeat_notification).
    report_to: str = "orchestrator"
    webhook_url: Optional[str] = None
    # PRD-268 K10: check_in | act. Unset: act when auto_act is set, else check_in.
    mode: Optional[str] = None

    @field_validator("mode")
    @classmethod
    def _known_mode(cls, value: Optional[str]) -> Optional[str]:
        """A stated mode is one of ``HEARTBEAT_MODES``; None leaves it unset."""
        if value is None or value in HEARTBEAT_MODES:
            return value
        raise ValueError(f"mode must be one of: {', '.join(HEARTBEAT_MODES)}")


def _kept_mode(payload: HeartbeatConfigPayload, stored: Dict[str, Any], current: Any) -> Dict[str, Any]:
    """The block to save (PRD-268 K10): a mode the PUT sends is stated (null unsets it); a
    PUT that leaves ``mode`` out keeps the mode the block states, so a client that does not
    know the field never resets it."""
    if MODE_KEY in payload.model_fields_set:
        return stored
    return {**stored, MODE_KEY: stated_mode(current)}


# What an older form stored and nothing reads any more: a save leaves it out.
RETIRED_KEYS = frozenset({"channel_id"})


def _block_to_save(payload: HeartbeatConfigPayload, webhook_url: str, current: Any) -> Dict[str, Any]:
    """The agent's heartbeat block after this PUT: what the form sends over what is stored, so a
    setting written elsewhere that the form does not carry (the checklist, the report level, the
    notification channel, the cadence) stays as it is."""
    from modules.tools.discovery.agent_key_writes import as_configured

    stored = current if isinstance(current, dict) else {}
    kept = {key: value for key, value in stored.items() if key not in RETIRED_KEYS}
    merged = {**kept, **payload.dict(), "webhook_url": webhook_url or None}
    return as_configured(_kept_mode(payload, merged, current))


# ── Agent Heartbeat Config CRUD ───────────────────────────────────

def _verify_agent_ownership(agent_id: int, workspace_id: str, db: Session):
    """404 unless the agent exists IN THIS WORKSPACE.

    One answer for "no such agent" and "someone else's agent", so agent ids
    are not an oracle across tenants — the toggle/executions routes below
    already answer this way.
    """
    row = db.execute(
        text("SELECT workspace_id FROM agents WHERE id = :aid"),
        {"aid": agent_id},
    ).fetchone()
    if not row or str(row.workspace_id) != str(workspace_id):
        raise HTTPException(404, f"Agent {agent_id} not found in this workspace")


@router.get("/agents/{agent_id}/config", dependencies=[_READ])
def get_agent_heartbeat_config(
    agent_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Get heartbeat config for an agent."""
    _verify_agent_ownership(agent_id, str(ctx.workspace_id), db)

    row = db.execute(
        text("SELECT configuration FROM agents WHERE id = :aid"),
        {"aid": agent_id},
    ).fetchone()

    config = row.configuration if row and row.configuration else {}
    hb = config.get("heartbeat", {})
    return {
        "enabled": hb.get("enabled", False),
        "interval_minutes": hb.get("interval_minutes", 60),
        "inherit_active_hours": hb.get("inherit_active_hours", True),
        "active_hours_start": hb.get("active_hours_start", "08:00"),
        "active_hours_end": hb.get("active_hours_end", "20:00"),
        "prompt": hb.get("prompt", ""),
        "auto_act": hb.get("auto_act", False),
        "report_to": hb.get("report_to", "orchestrator"),
        "webhook_url": hb.get("webhook_url"),
        "mode": heartbeat_mode(hb),  # PRD-268 K10: the stated mode, else its effective default
    }


@router.put("/agents/{agent_id}/config", dependencies=[_UPDATE])
async def save_agent_heartbeat_config(
    agent_id: int,
    payload: HeartbeatConfigPayload,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Save heartbeat config for an agent, updating agent.configuration.heartbeat."""
    _verify_agent_ownership(agent_id, str(ctx.workspace_id), db)

    webhook_url = (payload.webhook_url or "").strip()
    if webhook_url:
        # An operator-configured destination: the blocked ranges and the
        # operator denylist apply, the WEB_ACCESS switch does not. Refused
        # here with the reason so the form can say why; the sink re-checks and
        # pins the address at send time (services/heartbeat_service.py), so a
        # DNS answer that changes later cannot undo this.
        target = await resolve_outbound_async(webhook_url, purpose="callback", enforce_switch=False)
        if not target.ok:
            raise HTTPException(400, f"webhook_url refused: {target.reason}")

    # Read current configuration (immutable pattern — build new dict)
    row = db.execute(
        text("SELECT configuration FROM agents WHERE id = :aid"),
        {"aid": agent_id},
    ).fetchone()

    current_config = dict(row.configuration) if row and row.configuration else {}
    stored = _block_to_save(payload, webhook_url, current_config.get("heartbeat"))
    new_config = {**current_config, "heartbeat": stored}

    with changes_to(db, "agents", id=agent_id):
        db.execute(
            text("UPDATE agents SET configuration = :cfg WHERE id = :aid"),
            {"cfg": json.dumps(new_config), "aid": agent_id},
        )
    db.commit()

    # Reschedule or unschedule the heartbeat job
    try:
        from services.heartbeat_service import get_heartbeat_service
        service = get_heartbeat_service()
        if payload.enabled:
            service.schedule_agent_heartbeat(
                agent_id, str(ctx.workspace_id), stored
            )
        else:
            service.unschedule_heartbeat(f"agent_hb_{agent_id}")
    except Exception as e:
        logger.warning("Failed to update heartbeat schedule for agent %s: %s", agent_id, e)

    return {"ok": True}


@router.get("/agents/{agent_id}/last", dependencies=[_READ])
def get_agent_last_heartbeat(
    agent_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Get the most recent heartbeat result for an agent."""
    _verify_agent_ownership(agent_id, str(ctx.workspace_id), db)

    from services.heartbeat_history import agent_runs, history_entry

    runs = agent_runs(db, ctx.workspace_id, agent_id, 1)
    return history_entry(runs[0]) if runs else None


# ── Orchestrator Heartbeat ─────────────────────────────────────────

async def _limit_run_now(workspace_id: str) -> None:
    """429 with a plain message once the workspace has used its Run now allowance
    (``services.heartbeat_history.run_now_refusal``).

    The count is a synchronous Redis round trip, so it runs in a worker thread, off the event loop.
    """
    from services.heartbeat_history import run_now_refusal

    refused = await asyncio.to_thread(run_now_refusal, _rate_store, workspace_id)
    if refused is not None:
        message, reset_seconds = refused
        raise HTTPException(429, message, headers={"Retry-After": str(reset_seconds)})


@router.post("/orchestrator/run", dependencies=[_MANAGE])
async def run_orchestrator_heartbeat(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Trigger an immediate orchestrator heartbeat tick in the caller's workspace."""
    await _limit_run_now(str(ctx.workspace_id))
    await asyncio.to_thread(db.rollback)  # the permission check read on it; the tick opens its own session
    try:
        from services.heartbeat_service import get_heartbeat_service
        service = get_heartbeat_service()
        result = await service.run_orchestrator_heartbeat(str(ctx.workspace_id))
        return result
    except Exception as e:
        logger.error("Failed to run orchestrator heartbeat: %s", e)
        raise HTTPException(500, "Internal server error")


@router.get("/orchestrator/history", dependencies=[_MANAGE])
def get_orchestrator_heartbeat_history(
    limit: int = Query(20, ge=1, le=100),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """The caller's workspace's recent orchestrator heartbeat results, newest first, as
    ``{results, total}``."""
    rows = db.execute(
        text("""
            SELECT id, source_type, source_id, status, findings, actions_taken, tokens_used, cost, created_at
            FROM heartbeat_results
            WHERE workspace_id = :ws_id AND source_type = 'orchestrator'
            ORDER BY created_at DESC
            LIMIT :lim
        """),
        {"ws_id": str(ctx.workspace_id), "lim": limit}
    ).fetchall()

    results = [
        {
            "id": r.id,
            "status": r.status,
            "findings": r.findings,
            "actions_taken": r.actions_taken,
            "tokens_used": r.tokens_used,
            "cost": r.cost,
            "created_at": utc_iso(r.created_at),
        }
        for r in rows
    ]
    return {"results": results, "total": len(results)}


# ── Agent Heartbeat ────────────────────────────────────────────────

@router.post("/agents/{agent_id}/run", dependencies=[_EXECUTE])
async def run_agent_heartbeat(
    agent_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Trigger an immediate heartbeat tick for a specific agent."""
    await asyncio.to_thread(_verify_agent_ownership, agent_id, str(ctx.workspace_id), db)
    # The request's last use of the database: a tick runs for minutes on a session of its own, so
    # the pooled connection goes back now instead of waiting for it.
    await asyncio.to_thread(db.rollback)

    try:
        from services.heartbeat_service import get_heartbeat_service
        service = get_heartbeat_service()
        result = await service.run_agent_heartbeat(agent_id)
        return result
    except Exception as e:
        logger.error("Failed to run agent heartbeat for %s: %s", agent_id, e)
        raise HTTPException(500, "Internal server error")


@router.get("/agents/{agent_id}/history", dependencies=[_READ])
def get_agent_heartbeat_history(
    agent_id: int,
    limit: int = Query(20, ge=1, le=100),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """List recent heartbeat results for a specific agent."""
    _verify_agent_ownership(agent_id, str(ctx.workspace_id), db)

    from services.heartbeat_history import agent_runs, history_entry

    return [history_entry(run) for run in agent_runs(db, ctx.workspace_id, agent_id, limit)]


# ── Global Status ──────────────────────────────────────────────────

@router.get("/status", dependencies=[_SU])
async def get_heartbeat_status(
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """Return status of all active heartbeat schedules."""
    try:
        from services.heartbeat_service import get_heartbeat_service
        service = get_heartbeat_service()
        return service.get_status()
    except Exception as e:
        logger.error("Failed to get heartbeat status: %s", e)
        return {"active": False, "jobs": [], "error": "Failed to retrieve heartbeat status"}


# ── Analytics ──────────────────────────────────────────────────────

def _get_heartbeat_analytics_today(db, ws_id, today_start):
    """Today's heartbeat totals, tokens, successes and errors."""
    from services.heartbeat_service import PRIMITIVE_SOURCE

    today_stats = db.execute(
        text("""
            SELECT
                COUNT(*) as total,
                SUM(tokens_used) as total_tokens,
                SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END) as successes,
                SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END) as errors
            FROM heartbeat_results
            WHERE workspace_id = :ws_id AND created_at >= :start AND source_type <> :primitive
        """),
        {"ws_id": ws_id, "start": today_start, "primitive": PRIMITIVE_SOURCE}
    ).fetchone()
    return today_stats


def _get_heartbeat_analytics_recent(db, ws_id, yesterday_start):
    """Latest 20 heartbeat results since `yesterday_start`, each with the name of its agent or of the workspace."""
    from services.heartbeat_service import PRIMITIVE_SOURCE

    recent = db.execute(
        text("""
            SELECT hr.id, hr.source_type, hr.source_id, hr.status, hr.tokens_used, hr.created_at,
                   CASE WHEN hr.source_type = 'agent' THEN a.name ELSE w.name END AS source_name
            FROM heartbeat_results hr
            LEFT JOIN workspaces w ON w.id = hr.workspace_id
            LEFT JOIN agents a ON hr.source_type = 'agent'
                AND CAST(a.id AS text) = hr.source_id
                AND (a.workspace_id = hr.workspace_id OR a.workspace_id IS NULL)
            WHERE hr.workspace_id = :ws_id AND hr.created_at >= :start AND hr.source_type <> :primitive
            ORDER BY hr.created_at DESC
            LIMIT 20
        """),
        {"ws_id": ws_id, "start": yesterday_start, "primitive": PRIMITIVE_SOURCE}
    ).fetchall()
    return recent


@router.get("/analytics", dependencies=[_SU])
def get_heartbeat_analytics(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Return heartbeat summary stats for analytics dashboard (US-010)."""
    from datetime import datetime, timedelta

    ws_id = str(ctx.workspace_id)
    today_start = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
    yesterday_start = today_start - timedelta(days=1)

    try:
        today_stats = _get_heartbeat_analytics_today(db, ws_id, today_start)

        recent = _get_heartbeat_analytics_recent(db, ws_id, yesterday_start)

        return {
            "today": {
                "total_heartbeats": today_stats.total or 0,
                "total_tokens": today_stats.total_tokens or 0,
                "successes": today_stats.successes or 0,
                "errors": today_stats.errors or 0,
            },
            "recent_events": [
                {
                    "id": r.id,
                    "source_type": r.source_type,
                    "source_id": r.source_id,
                    # PRD-315 2.7: what the page shows; an agent that is gone has no name to read.
                    "source_name": r.source_name or (DELETED_AGENT if r.source_type == "agent" else None),
                    "status": r.status,
                    "tokens_used": r.tokens_used,
                    "created_at": utc_iso(r.created_at),
                }
                for r in recent
            ],
        }
    except Exception as e:
        # PRD-315 3.5: a failed read is an error, never zero heartbeats.
        logger.exception("Failed to get heartbeat analytics")
        raise HTTPException(500, "Heartbeat figures could not be read") from e


# ── PRD-72: Activity Command Centre Endpoints ─────────────────────

@router.get("/workspace", dependencies=[_READ])
def list_workspace_heartbeats(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """List all heartbeat configurations for the current workspace.

    Returns agent heartbeats with their config, last run, and status.
    Used by the Activity Command Centre Routines tab (PRD-72).
    """
    try:
        # The list platform_list_agent_heartbeats reads too (services.heartbeat_history).
        from services.heartbeat_history import workspace_heartbeats

        heartbeats = workspace_heartbeats(db, ctx.workspace_id)
        return {"heartbeats": heartbeats, "total": len(heartbeats)}

    except Exception as e:
        logger.error("Failed to list workspace heartbeats: %s", e, exc_info=True)
        raise HTTPException(500, "Internal server error")


@router.patch("/{heartbeat_id}/toggle", dependencies=[_UPDATE])
def toggle_heartbeat(
    heartbeat_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Toggle a heartbeat's enabled state (pause/resume).

    heartbeat_id is the agent ID whose heartbeat config should be toggled.
    """
    agent = (
        db.query(Agent)
        .filter(Agent.id == heartbeat_id, Agent.workspace_id == ctx.workspace_id)
        .first()
    )
    if not agent:
        raise HTTPException(404, f"Agent {heartbeat_id} not found in this workspace")

    cfg = agent.configuration or {}
    hb = cfg.get("heartbeat")
    if not hb:
        raise HTTPException(404, f"Agent {heartbeat_id} has no heartbeat configuration")

    # Toggle the enabled flag — use immutable update
    new_enabled = not hb.get("enabled", False)
    updated_hb = {**hb, "enabled": new_enabled}
    updated_cfg = {**cfg, "heartbeat": updated_hb}

    # SQLAlchemy needs the column reassigned to detect JSON mutation
    agent.configuration = updated_cfg
    db.commit()
    db.refresh(agent)
    if not new_enabled:   # F224: the firing in flight stops with its heartbeat
        from services.board_cancel import stop_heartbeat_sessions
        stop_heartbeat_sessions(db, agent.workspace_id, agent.id)

    # Schedule or unschedule in the heartbeat service
    try:
        from services.heartbeat_service import get_heartbeat_service
        service = get_heartbeat_service()
        job_id = f"agent_hb_{agent.id}"
        if new_enabled:
            service.schedule_agent_heartbeat(
                agent.id, str(agent.workspace_id), updated_hb
            )
        else:
            service.unschedule_heartbeat(job_id)
    except Exception as sched_err:
        logger.warning("Failed to update heartbeat schedule for agent %s: %s", heartbeat_id, sched_err)

    return {
        "id": agent.id,
        "agent_id": agent.id,
        "agent_name": agent.name,
        "enabled": new_enabled,
        "interval_minutes": updated_hb.get("interval_minutes", 60),
        "message": f"Heartbeat {'enabled' if new_enabled else 'paused'} for {agent.name}",
    }


@router.get("/{heartbeat_id}/executions", dependencies=[_READ])
def get_heartbeat_executions(
    heartbeat_id: int,
    limit: int = Query(10, ge=1, le=100),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Get execution history for a specific agent's heartbeat.

    heartbeat_id is the agent ID. Returns the last N executions
    from heartbeat_results ordered by most recent first.
    """
    # Verify agent belongs to this workspace
    agent = (
        db.query(Agent)
        .filter(Agent.id == heartbeat_id, Agent.workspace_id == ctx.workspace_id)
        .first()
    )
    if not agent:
        raise HTTPException(404, f"Agent {heartbeat_id} not found in this workspace")

    try:
        # The runs platform_get_agent_heartbeat_history reads too (services.heartbeat_history).
        from services.heartbeat_history import agent_runs, execution_entry

        executions = [execution_entry(run) for run in agent_runs(db, ctx.workspace_id, heartbeat_id, limit)]

        return {
            "agent_id": heartbeat_id,
            "agent_name": agent.name,
            "executions": executions,
            "total": len(executions),
        }

    except Exception as e:
        logger.error("Failed to get heartbeat executions for agent %s: %s", heartbeat_id, e, exc_info=True)
        raise HTTPException(500, "Internal server error")
