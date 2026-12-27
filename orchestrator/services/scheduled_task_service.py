"""
ScheduledTaskService (PRD-77)
==============================
Manages agent-initiated scheduled tasks.
Agents call platform_schedule_task → this service creates DB records and
registers jobs with the UnifiedScheduler (APScheduler).

When a job fires it creates a new chat session with the target agent,
injecting the task description as the opening message — or, for a row with
``deliver_as='board_task'`` (the Command Centre calendar's "schedule a board
task for later", from the board's Create Task dialog or ``platform_schedule_task``),
files the ticket the row describes on the board, where the dispatcher runs it
like any other. A person's follow-up (``deliver_as='follow_up'``, PRD-268 W3) fires
once as one check-in-lane turn (``services.proactive.follow_up_fire``).
"""

import json
import logging
from datetime import timedelta, datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.orm import Session

from config import config
from core.security.room_turn import in_a_later_room_run
from core.security.surface import as_the_workspaces_own
from core.workspaces.audit_capture import changes_to, record_new
from services.schedule_util import next_run as _util_next_run
from services.scheduled_task_endings import (
    SKIPPED_STATUS, UNPAID, close_a_skipped_one_shot, follow_up_waits_at_the_limit, pause_reason, record_failure,
    refused_status_change, said_by_the_run,
)
from services.scheduled_task_steps import (  # noqa: F401 — DELIVER_* and DELIVERY_MODES are imported from here
    DELIVER_BOARD_TASK, DELIVER_CHAT, DELIVER_FOLLOW_UP, DELIVERY_MODES, count_the_run,
    made_by_a_key, one_shot_time, request_error, schedule_error, scheduled_message, skipped_for_credits,
    skipped_while_paused, tell_the_chat, ticket_for,
)

logger = logging.getLogger(__name__)

# Limits
MAX_TASKS_PER_AGENT = 10
MAX_RECURRING_PER_WORKSPACE = 25
# Operator-scheduled rows (no creator agent) share one workspace-wide cap.
MAX_OPERATOR_TASKS_PER_WORKSPACE = 50

# APScheduler job id prefix for a scheduled task; the reconcile tick keys on it.
JOB_ID_PREFIX = "scheduled_task_"
# The scheduler worker catches up with the DB within this many seconds
# (services.schedule_reconcile). Creates, pauses, resumes and cancels land on
# ANY uvicorn worker; only the one holding the scheduler lock has APScheduler.
RECONCILE_INTERVAL_SECONDS = 60
# A one-shot registered late (created on a non-leader worker, re-registered by
# the tick, or loaded at boot) still fires if its run time is at most this far
# in the past. APScheduler's default grace is 1 s, which drops it as "missed".
# Older ones are left alone — the calendar shows them as missed — instead of
# being re-added and missed again on every tick.
ONE_SHOT_MISFIRE_GRACE_SECONDS = 3 * RECONCILE_INTERVAL_SECONDS



def _iso(value: Optional[datetime]) -> Optional[str]:
    return value.isoformat() if value else None


def _task_dict(r: Any) -> Dict[str, Any]:
    """One listed row, as list_tasks has always answered it."""
    payload = r.payload if isinstance(getattr(r, "payload", None), dict) else None
    return {
        "id": r.id,
        "task_type": r.task_type,
        "deliver_as": getattr(r, "deliver_as", None) or DELIVER_CHAT,
        "title": (payload or {}).get("title"),
        "payload": payload,
        "created_by_user_id": getattr(r, "created_by_user_id", None),
        "description": r.description,
        "schedule": r.schedule,
        "status": r.status,
        "creator_agent": r.creator_name,
        "target_agent": r.target_name,
        "run_count": r.run_count,
        "max_runs": r.max_runs,
        "next_run_at": _iso(r.next_run_at),
        "last_run_at": _iso(r.last_run_at),
        "last_error": r.last_error,
        "created_at": _iso(r.created_at),
    }


def _said_out_loud(created_by_agent_id: Optional[int], payload: Dict[str, Any]) -> bool:
    """Whether a new schedule is announced: one an agent set up, unless a room's (PRD-289: said in the room
    alone)."""
    from services.rooms.schedules import ROOM_KEY

    return bool(created_by_agent_id) and ROOM_KEY not in payload


class ScheduledTaskService:
    """Creates, lists, cancels, and executes agent-scheduled tasks."""

    def __init__(self, db: Session, workspace_id: UUID):
        self.db = db
        self.workspace_id = workspace_id

    # ------------------------------------------------------------------
    # Create
    # ------------------------------------------------------------------

    async def _announce_new_schedule(
        self, *, task_id: int, message: str, schedule: str, created_by_agent_id: int,
    ) -> None:
        """One notification per agent-created schedule. Never fails the create."""
        try:
            from core.services.notification_dispatcher import NotificationDispatcher

            await NotificationDispatcher(self.db, str(self.workspace_id)).dispatch(
                event_type="scheduled_task_created",
                title="An agent scheduled recurring work",
                message=f"{message} (schedule: {schedule})",
                link_type="scheduled_task",
                link_id=str(task_id),
                agent_id=created_by_agent_id,
                status="ok",
            )
        except Exception:  # noqa: BLE001
            logger.warning(
                "[ScheduledTask] could not announce new schedule %s", task_id, exc_info=True,
            )

    async def create_task(
        self,
        created_by_agent_id: Optional[int],
        target_agent_id: Optional[int],
        task_type: str,
        description: str,
        schedule: str,
        max_runs: Optional[int] = None,
        origin_chat_id: Optional[str] = None,
        *,
        deliver_as: str = DELIVER_CHAT,
        payload: Optional[Dict[str, Any]] = None,
        created_by_user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Create a new scheduled task.

        Args:
            created_by_agent_id: Agent requesting the task (None when an operator
                scheduled it — then created_by_user_id is required).
            target_agent_id: Agent that will execute it. Required for chat
                delivery; a board ticket with no target is filed into the Inbox.
            task_type: 'one_shot' or 'recurring'.
            description: What the agent should do when the task fires.
            schedule: ISO datetime for one_shot, cron expression for recurring.
            max_runs: Max executions for recurring tasks (None = unlimited).
            deliver_as: 'chat' opens a chat with the target agent when it fires
                (PRD-77); 'board_task' files a board ticket instead.
            payload: board_task only — title (required), priority, review_mode,
                tags of the ticket to file.
            created_by_user_id: the operator who scheduled it (the board dialog,
                or the human driving a chat turn); the consent actor at fire time.
        """
        payload = dict(payload or {})
        names, error = self._refusal(
            task_type, deliver_as, created_by_agent_id, created_by_user_id, target_agent_id, payload, schedule,
        )
        if error:
            return {"success": False, "error": error}

        next_run_at = one_shot_time(schedule) if task_type == "one_shot" else self._next_cron_run(schedule)
        task_id = self._insert_row(
            created_by_agent_id=created_by_agent_id, target_agent_id=target_agent_id, task_type=task_type,
            description=description, schedule=schedule, max_runs=max_runs, next_run_at=next_run_at,
            origin_chat_id=origin_chat_id, deliver_as=deliver_as, payload=payload,
            created_by_user_id=created_by_user_id,
        )

        self._register_as_the_workspaces_own(task_id, task_type, schedule, target_agent_id)

        target_name = names.get(target_agent_id)
        logger.info(
            "[ScheduledTask] Created task %d: %s → %s '%s' (%s @ %s)",
            task_id, task_type, deliver_as, target_name or "unassigned", task_type, schedule,
        )
        message = scheduled_message(task_id, task_type, deliver_as, payload, target_name)

        # Tell the owner. Night 1 (2026-09-18) ended with four 09:00 agent
        # routines running in the workspace that nobody had been told about —
        # they were on the Calendar, but nothing announced them. A schedule an
        # AGENT set up is the one worth saying out loud.
        if _said_out_loud(created_by_agent_id, payload):
            await self._announce_new_schedule(
                task_id=task_id, message=message, schedule=schedule,
                created_by_agent_id=created_by_agent_id,
            )

        return {
            "success": True,
            "task_id": task_id,
            "task_type": task_type,
            "deliver_as": deliver_as,
            "title": payload.get("title"),
            "target_agent": target_name,
            "schedule": schedule,
            "next_run_at": next_run_at.isoformat() if next_run_at else None,
            "message": message,
        }

    def _register_as_the_workspaces_own(self, task_id: int, task_type: str, schedule: str,
                                        target_agent_id: Optional[int]) -> None:
        """Register the task with the scheduler. PRD-299: on a server key's turn the timer, and every fire on it,
        carry no key's mark (``as_the_workspaces_own``); on any other turn it registers as before."""
        with as_the_workspaces_own():
            self._register_with_scheduler(task_id, task_type, schedule, target_agent_id)

    def _refusal(
        self, task_type: str, deliver_as: str, created_by_agent_id: Optional[int], created_by_user_id: Optional[str],
        target_agent_id: Optional[int], payload: Dict[str, Any], schedule: str,
    ):
        """``({agent id: name}, why the request is refused or None)``, checked in the
        order it always was: the request, its schedule, its agents, the limits."""
        error = request_error(task_type, deliver_as, created_by_agent_id, created_by_user_id, target_agent_id, payload)
        error = error or schedule_error(task_type, schedule)
        if error:
            return {}, error
        names, error = self._agent_names(created_by_agent_id, target_agent_id)
        return names, error or self._limit_error(created_by_agent_id, task_type)

    def _agent_names(self, created_by_agent_id: Optional[int], target_agent_id: Optional[int]):
        """``({agent id: name}, error)``: both agents must be this workspace's."""
        agent_check = self.db.execute(
            text("""
                SELECT id, name FROM agents
                WHERE id IN (:created_by, :target) AND workspace_id = :ws_id
            """),
            {"created_by": created_by_agent_id, "target": target_agent_id, "ws_id": str(self.workspace_id)},
        ).fetchall()

        names = {row.id: row.name for row in agent_check}
        if created_by_agent_id is not None and created_by_agent_id not in names:
            return names, f"Creator agent {created_by_agent_id} not found in workspace"
        if target_agent_id is not None and target_agent_id not in names:
            return names, f"Target agent {target_agent_id} not found in workspace"
        return names, None

    def _limit_error(self, created_by_agent_id: Optional[int], task_type: str) -> Optional[str]:
        """Rate limits: per creator agent, or one workspace-wide cap for operator rows;
        and a workspace cap on recurring rows."""
        if created_by_agent_id is not None:
            # PRD-268 K8: Auto's follow-ups are people's, never its own schedules: none counts here.
            active_count = self.db.execute(
                text("""
                    SELECT COUNT(*) FROM agent_scheduled_tasks
                    WHERE created_by_agent_id = :agent_id
                      AND workspace_id = :ws_id
                      AND status = 'active'
                      AND deliver_as <> :follow_up
                """),
                {"agent_id": created_by_agent_id, "ws_id": str(self.workspace_id), "follow_up": DELIVER_FOLLOW_UP},
            ).scalar() or 0
            if active_count >= MAX_TASKS_PER_AGENT:
                return f"Agent has reached the limit of {MAX_TASKS_PER_AGENT} active tasks"
        else:
            operator_count = self.db.execute(
                text("""
                    SELECT COUNT(*) FROM agent_scheduled_tasks
                    WHERE workspace_id = :ws_id
                      AND created_by_user_id IS NOT NULL
                      AND status = 'active'
                      AND deliver_as <> :follow_up
                """),
                {"ws_id": str(self.workspace_id), "follow_up": DELIVER_FOLLOW_UP},
            ).scalar() or 0
            if operator_count >= MAX_OPERATOR_TASKS_PER_WORKSPACE:
                return f"Workspace has reached the limit of {MAX_OPERATOR_TASKS_PER_WORKSPACE} active scheduled board tasks"
        return self._recurring_limit_error(task_type)

    def _recurring_limit_error(self, task_type: str) -> Optional[str]:
        if task_type != "recurring":
            return None
        recurring_count = self.db.execute(
            text("""
                SELECT COUNT(*) FROM agent_scheduled_tasks
                WHERE workspace_id = :ws_id
                  AND task_type = 'recurring'
                  AND status = 'active'
                  AND deliver_as <> :follow_up
            """),
            {"ws_id": str(self.workspace_id), "follow_up": DELIVER_FOLLOW_UP},
        ).scalar() or 0
        if recurring_count >= MAX_RECURRING_PER_WORKSPACE:
            return f"Workspace has reached the limit of {MAX_RECURRING_PER_WORKSPACE} recurring tasks"
        return None

    def _insert_row(
        self, *, created_by_agent_id: Optional[int], target_agent_id: Optional[int], task_type: str,
        description: str, schedule: str, max_runs: Optional[int], next_run_at: Any,
        origin_chat_id: Optional[str], deliver_as: str, payload: Dict[str, Any], created_by_user_id: Optional[str],
    ) -> int:
        """Insert the scheduled row and commit it; its id."""
        result = self.db.execute(
            text("""
                INSERT INTO agent_scheduled_tasks
                    (workspace_id, created_by_agent_id, target_agent_id,
                     task_type, description, schedule, max_runs, next_run_at,
                     origin_chat_id, deliver_as, payload, created_by_user_id)
                VALUES
                    (:ws_id, :created_by, :target,
                     :task_type, :description, :schedule, :max_runs, :next_run_at,
                     CAST(:origin_chat_id AS uuid), :deliver_as, CAST(:payload AS jsonb),
                     :created_by_user_id)
                RETURNING id, created_at
            """),
            {
                "ws_id": str(self.workspace_id),
                "created_by": created_by_agent_id,
                "target": target_agent_id,
                "task_type": task_type,
                "description": description,
                "schedule": schedule,
                "max_runs": max_runs,
                "next_run_at": next_run_at,
                "origin_chat_id": str(origin_chat_id) if origin_chat_id else None,
                "deliver_as": deliver_as,
                "payload": json.dumps(payload) if payload else None,
                "created_by_user_id": str(created_by_user_id) if created_by_user_id else None,
            },
        )
        row = result.fetchone()
        record_new(self.db, "agent_scheduled_tasks", id=row.id)
        self.db.commit()
        return row.id

    # ------------------------------------------------------------------
    # List / Get
    # ------------------------------------------------------------------

    async def list_tasks(
        self,
        agent_id: Optional[int] = None,
        status: Optional[str] = None,
        limit: int = 20,
        offset: int = 0,
        reader_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        """List scheduled tasks for the workspace. A person's follow-ups (DELIVER_FOLLOW_UP)
        are theirs alone: neither ``tasks`` nor ``total`` carries one (PRD-268 K8). A room's
        task is listed, and counted, only for a member of its room, ``reader_id``, and in a
        room's turn only that room's are (PRD-289 §5.11: ``services.rooms.listed``)."""
        from services.rooms.listed import TASKS_COUNT_SQL, TASKS_LIST_SQL, kept_params

        params: Dict[str, Any] = {
            "ws_id": str(self.workspace_id), "follow_up": DELIVER_FOLLOW_UP,
            "agent_id": agent_id or None, "status": status or None, "limit": limit, "offset": offset,
            **kept_params(reader_id),
        }
        rows = self.db.execute(TASKS_LIST_SQL, params).fetchall()
        total = self.db.execute(TASKS_COUNT_SQL, params).scalar() or 0
        return {"success": True, "tasks": [_task_dict(r) for r in rows], "total": total}

    # ------------------------------------------------------------------
    # Cancel / Pause / Resume
    # ------------------------------------------------------------------

    async def update_task_status(self, task_id: int, new_status: str) -> Dict[str, Any]:
        """Cancel, pause, or resume a task."""
        refused = self.set_status_row(task_id, new_status)
        if refused is not None:
            return refused
        self.db.commit()
        return self.after_status_set(task_id, new_status)

    def set_status_row(self, task_id: int, new_status: str) -> Optional[Dict[str, Any]]:
        """The status change written, not committed; the refusal when it is not a status, the task was skipped or is not there
        (PRD-289: a room's route commits it with its audit row, ``rooms.later_work_changes``)."""
        valid = {"cancelled", "paused", "active"}
        if new_status not in valid:
            return {"success": False, "error": f"status must be one of: {', '.join(sorted(valid))}"}

        # PRD-268 K8: a follow-up is its person's own; no generic route or tool pauses,
        # resumes or cancels it (theirs: services/proactive/follow_ups.py).
        with changes_to(self.db, "agent_scheduled_tasks", id=task_id):
            row = self.db.execute(
                text("""
                    UPDATE agent_scheduled_tasks
                    SET status = :status, updated_at = NOW()
                    WHERE id = :id AND workspace_id = :ws_id AND deliver_as <> :follow_up
                      AND (status <> :skipped OR CAST(:status AS text) = 'cancelled')
                    RETURNING id, status
                """),
                {"id": task_id, "status": new_status, "ws_id": str(self.workspace_id), "follow_up": DELIVER_FOLLOW_UP,
                 "skipped": SKIPPED_STATUS},
            ).fetchone()

        return None if row else refused_status_change(self.db, self.workspace_id, task_id)

    def after_status_set(self, task_id: int, new_status: str) -> Dict[str, Any]:
        """What follows a committed status change: the firing in flight stopped, the scheduler following it."""
        # F224: a routine cancelled or paused stops the firing in flight, too.
        from services.board_cancel import stop_scheduled_task_sessions
        stop_scheduled_task_sessions(self.db, self.workspace_id, task_id, new_status)
        self._reschedule(task_id, new_status)
        logger.info("[ScheduledTask] Task %d → %s", task_id, new_status)
        return {"success": True, "task_id": task_id, "status": new_status}

    def _reschedule(self, task_id: int, new_status: str) -> None:
        """The scheduler follows the task's status: a cancelled or paused task's job
        is removed, an active one's is registered again, as the workspace's own
        (PRD-299 wave 4: a resume on a server key's turn registers no key's mark)."""
        job_id = f"scheduled_task_{task_id}"
        try:
            from apscheduler.jobstores.base import JobLookupError

            from services.scheduler import get_unified_scheduler
            scheduler = get_unified_scheduler()
            if not scheduler.apscheduler:
                return
            if new_status in ("cancelled", "paused"):
                try:
                    scheduler.apscheduler.remove_job(job_id)
                except JobLookupError:
                    pass  # Job may not exist yet
                return
            if new_status == "active":
                # Re-read task and re-register
                task = self.db.execute(
                    text("SELECT * FROM agent_scheduled_tasks WHERE id = :id"),
                    {"id": task_id},
                ).fetchone()
                if task:
                    self._register_as_the_workspaces_own(
                        task.id, task.task_type, task.schedule, task.target_agent_id,
                    )
        except Exception as e:
            logger.warning("[ScheduledTask] Failed to update scheduler for task %d: %s", task_id, e)

    # ------------------------------------------------------------------
    # Execution (called by APScheduler when job fires)
    # ------------------------------------------------------------------

    @staticmethod
    async def execute_task(task_id: int) -> None:
        """
        Execute a scheduled task: create a chat session with the target agent.
        Called by APScheduler job trigger.
        """
        from core.database.database import SessionLocal
        from services.rooms.schedules import is_a_rooms_task

        db = SessionLocal()
        try:
            # FOR UPDATE: a second firing of the same row (the reconcile tick
            # re-registering a one-shot whose completion commit is in flight)
            # waits here and then finds it no longer active.
            task = db.execute(
                text("SELECT * FROM agent_scheduled_tasks WHERE id = :id AND status = 'active' FOR UPDATE"),
                {"id": task_id},
            ).fetchone()

            if not task:
                logger.warning("[ScheduledTask] Task %d not found or not active", task_id)
                return
            if skipped_for_credits(db, task, task_id):
                close_a_skipped_one_shot(db, task, task_id, UNPAID)
                return
            if skipped_while_paused(db, task, task_id):
                close_a_skipped_one_shot(db, task, task_id, pause_reason(db, task))
                return
            if follow_up_waits_at_the_limit(db, task, task_id):  # before the run is counted: it is not used up
                return

            logger.info(
                "[ScheduledTask] Firing task %d: '%s' → %s / agent %s",
                task_id, task.description[:80], getattr(task, "deliver_as", DELIVER_CHAT),
                task.target_agent_id,
            )
            if not is_a_rooms_task(db, task):  # PRD-289: a room's run is counted after its re-check
                count_the_run(db, task, task_id)
                db.commit()
            await ScheduledTaskService._deliver(db, task, task_id)

        except Exception:  # noqa: BLE001 — a scheduler job: the row says the run failed, the log says why
            logger.exception("[ScheduledTask] Task %d execution failed", task_id)
            db.rollback()  # the failed statement may have left the transaction refusing every other one
            record_failure(db, task_id)
        finally:
            db.close()

    @staticmethod
    async def _deliver(db: Session, task: Any, task_id: int) -> None:
        """Deliver a fired row: a board ticket the dispatcher runs, a person's follow-up (one
        check-in-lane turn, PRD-268 K11), or a chat with its agent."""
        if getattr(task, "deliver_as", DELIVER_CHAT) == DELIVER_FOLLOW_UP:
            from services.proactive.follow_up_fire import fire_follow_up

            await fire_follow_up(db, task, task_id)
            return
        if getattr(task, "deliver_as", DELIVER_CHAT) == DELIVER_BOARD_TASK:
            # Board delivery: the ticket goes on the board, the dispatcher runs it.
            ScheduledTaskService._file_board_task(db, task, task_id)
            return
        from services.rooms.schedules import is_a_rooms_task, runs_in_its_room
        if is_a_rooms_task(db, task):  # PRD-289 §5.11: re-checked, then run and posted under the room's mark
            await runs_in_its_room(db, task, task_id, ScheduledTaskService._trigger_agent_chat)
            return
        # Trigger agent chat via internal API. PRD-252 R4: a schedule's id never
        # follows a '#', which now means a ticket's number.
        created_by = getattr(task, "created_by_user_id", None)
        owner_uid: Optional[int] = None
        if created_by and not made_by_a_key(created_by):
            raw_cb = str(created_by).strip()
            if raw_cb.isdigit():
                owner_uid = int(raw_cb)
            else:
                from core.auth.clerk_person import clerk_person_row

                person_row = clerk_person_row(db, raw_cb)
                if person_row and person_row[0] is not None:
                    owner_uid = int(person_row[0])
        await ScheduledTaskService._trigger_agent_chat(
            workspace_id=str(task.workspace_id),
            agent_id=task.target_agent_id,
            message=f"[Scheduled task {task_id}] {task.description}",
            db=db,
            origin_chat_id=getattr(task, "origin_chat_id", None),
            task_id=task_id,
            owner_user_id=owner_uid,
        )

    @staticmethod
    def _file_board_task(db: Session, task: Any, task_id: int) -> None:
        """Board delivery: file the ticket the row describes.

        The same three steps the HTTP create path takes — insert, PRD-234 D16
        consent when the operator who scheduled it also assigned it (local
        edition), then the board SSE push and the dispatcher wake — so the
        ticket runs exactly like one filed by hand. The ticket and its consent
        commit together: committed apart, a dispatcher woken by anything else
        claimed ticket 343 before its grant existed and parked it. A recurring
        row files a fresh ticket per fire (``source_id`` carries the fire time).
        """
        from services.board_consent import (
            WHY_SCHEDULED_AND_ASSIGNED, actor_from_user_id, consent_for_created_ticket,
        )
        from services.board_dispatcher import notify_task_available
        from services.board_events import notify_board_event

        created_by_user_id = getattr(task, "created_by_user_id", None)
        ticket = ticket_for(task, task_id)
        db.add(ticket)
        db.flush()  # the id the consent and the notice carry
        if created_by_user_id and not made_by_a_key(created_by_user_id):  # PRD-299: a key is no operator
            consent_for_created_ticket(
                db, workspace_id=task.workspace_id, task=ticket,
                actor=actor_from_user_id(created_by_user_id), why=WHY_SCHEDULED_AND_ASSIGNED, commit=False,
            )
        # F119: each notice before the commit that carries it — the loop closes
        # this session without another commit, which dropped both. The D16 consent
        # commits with the ticket here; the dispatch wake follows in its own commit.
        notify_board_event(
            db, workspace_id=str(task.workspace_id), task_id=ticket.id,
            status=ticket.status, event="task_created",
        )
        db.commit()
        db.refresh(ticket)

        if ticket.status == "assigned":
            notify_task_available(db, workspace_id=str(task.workspace_id), task_id=ticket.id)
            db.commit()
        logger.info("[ScheduledTask] Task %d filed board ticket #%s (%s)", task_id, ticket.id, ticket.status)
        tell_the_chat(db, task, ticket)

    @staticmethod
    async def _trigger_agent_chat(
        workspace_id: str,
        agent_id: int,
        message: str,
        db: Session,
        origin_chat_id: Optional[str] = None,
        task_id: Optional[int] = None,
        owner_user_id: Optional[int] = None,
    ) -> None:
        """
        Execute a task on the target agent via AgentFactory.
        Same pattern as HeartbeatService._agent_tick().
        """
        try:
            # PRD-234 S3: a Claude Code agent's scheduled task is a board ticket the
            # paired host runs as the user's own session; the origin conversation
            # hears that it is queued (the factory refuses cli agents by design).
            from services.cli_ticket_lane import file_cli_ticket, is_cli_agent, queued_line, source_id_for
            if is_cli_agent(db, agent_id):
                if in_a_later_room_run():  # PRD-289 §5.11: a room's later run files no ticket and starts nothing
                    logger.warning("[ScheduledTask] task %s: no ticket for cli agent %d in a room's later run",
                                   task_id, agent_id)
                    return
                from datetime import datetime as _dt, timezone as _tz
                _first = str(message).strip().splitlines()[0][:80] if str(message).strip() else "task"
                ticket = file_cli_ticket(
                    db, workspace_id=workspace_id, agent_id=agent_id,
                    title=f"Scheduled: {_first}", prompt=str(message), source_type="scheduled_task",
                    source_id=source_id_for("task", task_id if task_id is not None else "adhoc", _dt.now(_tz.utc)),
                    owner_user_id=owner_user_id,
                )
                logger.info("[ScheduledTask] cli agent %d — filed ticket #%s", agent_id, ticket.id)
                if origin_chat_id:
                    from services.chat_messenger import deliver_background_message
                    deliver_background_message(
                        db, workspace_id=workspace_id, text=queued_line(ticket),
                        source={"origin": "scheduled_task"}, chat_id=str(origin_chat_id),
                        link_type="board_task", link_id=str(ticket.id), author_agent_id=agent_id,
                    )
                return
            from modules.agents.factory.agent_factory import AgentFactory
            from modules.tools.discovery.dashboard_standing import for_its_schedule

            factory = AgentFactory(db_session=db)
            result = await for_its_schedule(factory.execute_with_prompt, task_id)(
                agent=agent_id,
                prompt=message,
                context={"source": "scheduled_task", "workspace_id": workspace_id},
                use_memory=True,
            )

            llm_text = said_by_the_run(db, task_id, agent_id, result)

            # PRD-205 S6: the output is DELIVERED, not discarded (the PRD-77
            # defect: this used to be a 200-char logger.info and nothing
            # else). Target = the conversation the task was created from
            # (origin_chat_id, captured at platform_schedule_task time) --
            # scheduled-task rows are agent-created, so there is no user to
            # fall back to; a task with no captured origin (pre-205 rows, API
            # creations) keeps the log-only behaviour honestly. Fail-soft: a
            # chat failure never fails the scheduled run.
            if str(llm_text).strip() and origin_chat_id:
                from services.chat_messenger import deliver_background_message

                deliver_background_message(
                    db,
                    workspace_id=workspace_id,
                    text=str(llm_text),
                    source={"origin": "scheduled_task"},
                    chat_id=str(origin_chat_id),
                    # PRD-289: the agent that ran it; a room's post is its agent's.
                    link_type="scheduled_task", author_agent_id=agent_id,
                    link_id=str(task_id) if task_id is not None else None,
                )
        except Exception as e:
            logger.error("[ScheduledTask] Failed to trigger agent chat: %s", e, exc_info=True)
            raise

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _register_with_scheduler(
        self,
        task_id: int,
        task_type: str,
        schedule: str,
        target_agent_id: int,
    ) -> None:
        """Register task with UnifiedScheduler (APScheduler)."""
        try:
            from services.scheduler import get_unified_scheduler
            from services.schedule_util import scheduler_cron_trigger
            from apscheduler.triggers.date import DateTrigger

            scheduler = get_unified_scheduler()
            if not scheduler.apscheduler or not scheduler.apscheduler.running:
                # This worker does not host APScheduler (another one holds the lock):
                # the DB row is the truth and the scheduler worker's reconcile tick
                # registers it within RECONCILE_INTERVAL_SECONDS.
                logger.info(
                    "[ScheduledTask] Scheduler not on this worker — task %d is registered by the reconcile tick within %ds",
                    task_id, RECONCILE_INTERVAL_SECONDS,
                )
                return

            job_id = f"{JOB_ID_PREFIX}{task_id}"

            job_kwargs: Dict[str, Any] = {}
            if task_type == "one_shot":
                run_at = datetime.fromisoformat(schedule.replace("Z", "+00:00"))
                trigger = DateTrigger(run_date=run_at)
                job_kwargs["misfire_grace_time"] = ONE_SHOT_MISFIRE_GRACE_SECONDS
            else:
                # Standard crontab semantics so firing matches the calendar's
                # croniter next_run (PRD-162 — one schedule truth; F240: the weekday too).
                trigger = scheduler_cron_trigger(schedule)

            # APScheduler needs a sync wrapper for async execute_task
            import asyncio

            def _sync_execute():
                loop = asyncio.new_event_loop()
                try:
                    loop.run_until_complete(ScheduledTaskService.execute_task(task_id))
                finally:
                    loop.close()

            scheduler.apscheduler.add_job(
                _sync_execute,
                trigger,
                id=job_id,
                replace_existing=True,
                max_instances=1,
                **job_kwargs,
            )
            logger.info("[ScheduledTask] Registered job %s with scheduler", job_id)

        except Exception as e:
            logger.warning("[ScheduledTask] Could not register task %d with scheduler: %s", task_id, e)

    @staticmethod
    def _next_cron_run(cron_expr: str) -> Optional[datetime]:
        """Next run from a cron expression via the shared schedule util (croniter)."""
        return _util_next_run(cron_expr, now=datetime.now(timezone.utc))

    def reconcile_with_scheduler(self, scheduler: Any) -> Dict[str, Any]:
        """Make the scheduler worker's APScheduler match the DB, all workspaces.

        Active rows with no job get registered; jobs whose row is no longer active
        (paused, cancelled, completed, deleted) are removed. Idempotent — an active
        row with its job already present is left alone (re-adding a cron job would
        recompute its next fire time). Runs on the leader every
        RECONCILE_INTERVAL_SECONDS (services.schedule_reconcile) and once at boot.
        """
        if scheduler is None or not getattr(scheduler, "running", False):
            return {"added": 0, "removed": 0, "stale": 0, "skipped": True}
        rows = self.db.execute(
            text("""
                SELECT id, task_type, schedule, target_agent_id
                FROM agent_scheduled_tasks
                WHERE status = 'active'
            """),
        ).fetchall()
        active = {int(row.id): row for row in rows}
        existing = {
            str(job.id) for job in scheduler.get_jobs()
            if str(getattr(job, "id", "")).startswith(JOB_ID_PREFIX)
        }
        added = stale = 0
        now = datetime.now(timezone.utc)
        for task_id, row in active.items():
            if f"{JOB_ID_PREFIX}{task_id}" in existing:
                continue
            if row.task_type == "one_shot" and self._one_shot_too_late(row.schedule, now):
                # Just fired (its completion commit is racing this pass) or missed
                # long ago: re-adding would run it late or be "missed" every tick.
                stale += 1
                continue
            self._register_with_scheduler(row.id, row.task_type, row.schedule, row.target_agent_id)
            added += 1
        removed = 0
        for job_id in existing:
            try:
                task_id = int(job_id[len(JOB_ID_PREFIX):])
            except ValueError:
                continue
            if task_id not in active:
                try:
                    scheduler.remove_job(job_id)
                except Exception:  # noqa: BLE001 — already gone
                    pass
                removed += 1
        if added or removed:
            logger.info("[ScheduledTask] reconcile: %d job(s) added, %d removed, %d stale one-shot(s) left", added, removed, stale)
        return {"added": added, "removed": removed, "stale": stale, "skipped": False}

    @staticmethod
    def _one_shot_too_late(schedule: str, now: datetime) -> bool:
        """True when a one-shot's run time is further in the past than the misfire grace."""
        try:
            run_at = datetime.fromisoformat(str(schedule).replace("Z", "+00:00"))
        except ValueError:
            return True  # cannot be registered either; don't retry it every tick
        if run_at.tzinfo is None:
            run_at = run_at.replace(tzinfo=timezone.utc)
        return (now - run_at).total_seconds() > ONE_SHOT_MISFIRE_GRACE_SECONDS

    async def load_active_tasks_to_scheduler(self) -> int:
        """
        Load all active tasks from DB into APScheduler.
        Called on startup after UnifiedScheduler.start().
        """
        rows = self.db.execute(
            text("""
                SELECT id, task_type, schedule, target_agent_id
                FROM agent_scheduled_tasks
                WHERE status = 'active'
            """),
        ).fetchall()

        count = 0
        for row in rows:
            self._register_with_scheduler(row.id, row.task_type, row.schedule, row.target_agent_id)
            count += 1

        if count:
            logger.info("[ScheduledTask] Loaded %d active tasks into scheduler", count)
        return count
