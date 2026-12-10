"""Post-approval agent wake-up in a room (Issue #1805).

When a person clicks Approve & run on a room's tool-call approval card (``POST /api/v1/approval-grants/{id}/grant``),
the single gated tool executes and posts its click-outcome line into the room thread. This module queues ONE bounded
follow-up turn for the acting agent on the durable job queue (``room_approval.followup``) so it can finish the
remaining steps of the asker's request without requiring another human reply.

Safety invariants (all enforced fail-closed):
* **Room & asker scoped:** only for room tool-call approvals whose direct tool execution succeeded (never questions,
  never failed calls, never board-task re-queues which already wake the board worker).
* **Fresh permission & membership re-check:** before enqueueing AND again inside the room lock before running, checks
  ``services.rooms.later_runs.why_it_does_not_run`` (room exists, asker may still post and holds ``agents:execute``,
  agent is still an active eligible room member). Never runs as a super admin.
* **Bounded single follow-up (no loops):** ``details.approval_followup_depth`` must be ``< MAX_FOLLOWUP_DEPTH`` (1).
  The follow-up turn runs with ``RoomTurn.followup_depth = depth + 1``, so any new card raised during the wake-up
  executes its single tool when approved without queueing another automatic wake-up.
* **At most once per grant:** deduplicated by idempotency key ``followup:{grant_id}`` AND atomically claimed on
  ``approval_grants.details.followup_claimed_at`` after acquiring the room lock.
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Any, Dict, Optional

from sqlalchemy import text

from config import config
from core.database.database import SessionLocal
from core.jobs.queue import enqueue
from core.jobs.registry import job_handler
from core.models.approval_grants import KIND_QUESTION, SUBJECT_TOOL_CALL, ApprovalGrant, GrantStatus
from core.models.core import Message
from modules.tools.execution.tool_grants import GRANT_CONSUMED_BY
from services.rooms import turns as room_turns
from services.rooms.approvals import asker_of, room_of
from services.rooms.ask_jobs import run_turn
from services.rooms.later_runs import LaterRun, why_it_does_not_run
from services.rooms.roster import UNNAMED_AGENT, names_of
from services.rooms.turn_input import APPROVAL_RESUMED

logger = logging.getLogger(__name__)

FOLLOWUP_KIND = "room_approval.followup"
FOLLOWUP_KEY = "followup:{grant_id}"
MAX_FOLLOWUP_DEPTH = 1
SLOTS = 2

_CLAIM = text(
    "UPDATE approval_grants "
    "SET details = jsonb_set(COALESCE(details, CAST('{}' AS jsonb)), "
    "'{followup_claimed_at}', to_jsonb(CAST(clock_timestamp() AS text))) "
    "WHERE id = :id AND workspace_id = CAST(:ws AS uuid) "
    "AND (status = 'granted' OR (status = 'revoked' AND revoked_by = :consumed_by)) "
    "AND (details ->> 'followup_claimed_at') IS NULL "
    "RETURNING id"
)


def _followup_depth(grant: Any) -> int:
    details = grant.details if isinstance(getattr(grant, "details", None), dict) else {}
    raw = details.get("approval_followup_depth")
    if isinstance(raw, bool):
        return MAX_FOLLOWUP_DEPTH
    try:
        return max(0, int(raw)) if raw is not None else 0
    except (TypeError, ValueError):
        return MAX_FOLLOWUP_DEPTH


def _is_approved_status(grant: Any) -> bool:
    status = getattr(grant, "status", None)
    if status == GrantStatus.GRANTED.value:
        return True
    return status == GrantStatus.REVOKED.value and getattr(grant, "revoked_by", None) == GRANT_CONSUMED_BY


def _direct_tool_succeeded(grant: Any) -> bool:
    details = grant.details if isinstance(getattr(grant, "details", None), dict) else {}
    result = details.get("executed_result")
    return isinstance(result, dict) and result.get("success") is True and not result.get("resumed_via")


def _eligible_target(db: Any, grant: Any) -> Optional[Dict[str, Any]]:
    """Return ``{room_id, asker_id, agent_id}`` when ``grant`` qualifies for a follow-up wake-up, else None."""
    if not config.ROOMS_ENABLED:
        return None
    if getattr(grant, "kind", None) == KIND_QUESTION or getattr(grant, "subject_type", None) != SUBJECT_TOOL_CALL:
        return None
    if not _is_approved_status(grant) or not _direct_tool_succeeded(grant):
        return None
    if _followup_depth(grant) >= MAX_FOLLOWUP_DEPTH:
        return None
    room = room_of(db, grant)
    asker_id = asker_of(grant)
    agent_id = getattr(grant, "agent_id", None)
    if room is None or asker_id is None or not isinstance(agent_id, int):
        return None
    run = LaterRun(workspace_id=str(grant.workspace_id), room_id=str(room.id), asker_id=asker_id, agent_id=agent_id)
    if why_it_does_not_run(db, run) is not None:
        return None
    return {"room_id": str(room.id), "asker_id": asker_id, "agent_id": agent_id}


def queue_room_approval_followup(db: Any, grant: Any, click_message: Any) -> Optional[Any]:
    """Queue one bounded post-approval agent wake-up job for ``grant`` in its room (fail-soft).

    Returns the queued job id, or None when the grant does not qualify or enqueueing fails. Never raises
    into ``POST /api/v1/approval-grants/{id}/grant``.
    """
    if click_message is None or getattr(click_message, "id", None) is None:
        return None
    target = _eligible_target(db, grant)
    if target is None:
        return None
    payload = {
        "grant_id": int(grant.id),
        "workspace_id": str(grant.workspace_id),
        "room_id": target["room_id"],
        "message_id": str(click_message.id),
        "asker_id": int(target["asker_id"]),
        "agent_id": int(target["agent_id"]),
    }
    try:
        with db.begin_nested():
            queued = enqueue(
                db,
                FOLLOWUP_KIND,
                payload,
                workspace_id=grant.workspace_id,
                key=FOLLOWUP_KEY.format(grant_id=grant.id),
            )
        db.commit()
        return queued
    except Exception:  # noqa: BLE001 — fail-soft: the click already ran and committed
        logger.warning("[rooms] approval follow-up enqueue failed for grant %s", getattr(grant, "id", "?"),
                       exc_info=True)
        return None


def _verified_grant(db: Any, grant_id: int, workspace_id: str, room_id: str, asker_id: int,
                    agent_id: int) -> Optional[ApprovalGrant]:
    grant = db.query(ApprovalGrant).filter(
        ApprovalGrant.id == int(grant_id),
        ApprovalGrant.workspace_id == uuid.UUID(str(workspace_id)),
    ).first()
    if grant is None or not _is_approved_status(grant) or _followup_depth(grant) >= MAX_FOLLOWUP_DEPTH:
        return None
    details = grant.details if isinstance(grant.details, dict) else {}
    if details.get("followup_claimed_at") is not None:
        return None
    room = room_of(db, grant)
    if room is None or str(room.id) != str(room_id):
        return None
    if asker_of(grant) != int(asker_id) or getattr(grant, "agent_id", None) != int(agent_id):
        return None
    return grant


def plan_for_grant(grant_id: int, workspace_id: str, room_id: str, message_id: str, asker_id: int,
                   agent_id: int) -> Optional[room_turns.RoomTurnPlan]:
    """Build the ``RoomTurnPlan`` for a queued post-approval wake-up, or None if no longer valid."""
    db = SessionLocal()
    try:
        grant = _verified_grant(db, grant_id, workspace_id, room_id, asker_id, agent_id)
        if grant is None:
            return None
        msg = db.get(Message, uuid.UUID(str(message_id)))
        if msg is None or str(msg.chat_id) != str(room_id):
            return None
        name = names_of(db, [], [agent_id])[1].get(agent_id) or UNNAMED_AGENT
        return room_turns.RoomTurnPlan(
            workspace_id=str(grant.workspace_id),
            room_id=str(room_id),
            message_id=str(msg.id),
            asker_id=int(asker_id),
            asker_is_super_admin=False,
            agents=(room_turns.AgentCall(int(agent_id), name),),
            ask_role=APPROVAL_RESUMED,
            followup_depth=_followup_depth(grant) + 1,
        )
    except ValueError:
        return None
    finally:
        db.close()


def claim_and_check(grant_id: int, workspace_id: str, room_id: str, asker_id: int, agent_id: int) -> bool:
    """Re-check room membership & permissions fresh from Postgres and atomically claim the single follow-up."""
    db = SessionLocal()
    try:
        run = LaterRun(workspace_id=str(workspace_id), room_id=str(room_id), asker_id=int(asker_id),
                       agent_id=int(agent_id))
        if why_it_does_not_run(db, run) is not None:
            db.rollback()
            return False
        claimed = db.execute(_CLAIM, {
            "id": int(grant_id),
            "ws": str(workspace_id),
            "consumed_by": GRANT_CONSUMED_BY,
        }).first()
        if claimed is None:
            db.rollback()
            return False
        db.commit()
        return True
    except Exception:  # noqa: BLE001 — fail closed: logged, and no turn runs
        logger.exception("[rooms] approval follow-up claim failed for grant %s", grant_id)
        db.rollback()
        return False
    finally:
        db.close()


async def run_followup(grant_id: int, workspace_id: str, room_id: str, message_id: str, asker_id: int,
                       agent_id: int) -> None:
    """Execute one bounded post-approval follow-up turn in the room."""
    if not config.ROOMS_ENABLED:
        return
    plan = await asyncio.to_thread(plan_for_grant, grant_id, workspace_id, room_id, message_id, asker_id, agent_id)
    if plan is None:
        return

    async def ready() -> bool:
        return await asyncio.to_thread(claim_and_check, grant_id, workspace_id, room_id, asker_id, agent_id)

    await run_turn(plan, held=True, ready=ready)


@job_handler(FOLLOWUP_KIND, concurrency=SLOTS, workspace_concurrency=SLOTS)
async def run_approval_followup_job(job: Any) -> None:
    """Worker entrypoint for ``room_approval.followup``."""
    payload = job.payload if isinstance(job.payload, dict) else {}
    try:
        grant_id = int(payload["grant_id"])
        workspace_id = str(payload["workspace_id"])
        room_id = str(payload["room_id"])
        message_id = str(payload["message_id"])
        asker_id = int(payload["asker_id"])
        agent_id = int(payload["agent_id"])
    except (KeyError, TypeError, ValueError):
        logger.warning("[rooms] approval follow-up job %s has invalid payload: %s",
                       getattr(job, "id", None), sorted(payload))
        return
    await run_followup(grant_id, workspace_id, room_id, message_id, asker_id, agent_id)


__all__ = [
    "FOLLOWUP_KEY",
    "FOLLOWUP_KIND",
    "MAX_FOLLOWUP_DEPTH",
    "SLOTS",
    "claim_and_check",
    "plan_for_grant",
    "queue_room_approval_followup",
    "run_approval_followup_job",
    "run_followup",
]
