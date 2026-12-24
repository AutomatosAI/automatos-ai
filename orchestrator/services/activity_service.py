"""
Activity Service (PRD-72 US-004)
=================================

Merges chats, heartbeat executions, and recipe executions into a unified
activity feed. Provides get_feed() and get_stats() for the Activity
Command Centre page.
"""

import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional

# How many agents the reports panel falls back to when the caller pins none.
RECENT_REPORTING_AGENTS = 12
from uuid import UUID

from sqlalchemy import and_, desc, exists, func, or_, text
from sqlalchemy.orm import Session, aliased

from channels.facts import ACTIVE as CHANNEL_ACTIVE
from core.models.core import (
    Agent,
    BoardTask,
    Chat,
    Message,
    RecipeExecution,
    WorkflowTemplate,
)
from core.utils.timestamps import utc_iso
from services.activity_agent_filter import (
    agent_feed_types, chat_agent_filter, empty_feed, recipe_agent_filter, routine_agent_param, task_agent_filter,
)
from services.activity_chat_reader import chat_link, chat_reader_filter
from services.activity_failures import count_failures
from services.activity_scheduled_task_items import scheduled_task_items
from services.activity_social_items import social_post_items
from services.activity_status_filter import (
    COMPLETED, FAILED_ONLY, TICKET_STATUS, Wanted, routine_params, run_filter, takes, ticket_statuses, wanted_statuses,
)
from services import agent_latest_deliverable
from services.cli_ticket_lane import source_id_for
from services.needs_you import EVERY_ASK, Answers, needs_you_counts
from services.schedule_state import timers_to_show
from services.ticket_numbers import ticket_label, ticket_numbers
from services.schedule_util import interval_to_cron, is_valid_cron, next_run
from services.tool_call_markup import as_written

# Board tasks in these states are closed: their SLA deadline is history, not a
# due time the calendar should show. Mirrors api.board_tasks.VALID_STATUSES.
_BOARD_CLOSED_STATUSES = ("done", "failed", "cancelled")
_BOARD_CLOSED_SQL = ", ".join(f"'{status}'" for status in _BOARD_CLOSED_STATUSES)

# heartbeat_results also holds health rows, written as the platform's parts are used: their first finding is of
# this type. They are no heartbeat, so neither the routines nor the finished work include them.
HEALTH_FINDING = "primitive_check"

PLAYBOOK_CARD, MISSION_CARD, HEARTBEAT_TICKET = "recipe", "orchestration", "heartbeat"  # source types on the board

# The counts ``get_stats`` answers with.
STAT_COUNTS = ("working_now", "channels_live", "completed_today", "needs_attention", "agents_active", "tasks_in_queue")

logger = logging.getLogger(__name__)


def unread_counts(stats: Dict[str, Any]) -> List[str]:
    """The counts ``ActivityService.get_stats`` could not read, by name."""
    return [name for name in STAT_COUNTS if name not in stats]


def _finished_elsewhere() -> Any:
    """The done cards that stand for work counted elsewhere: a Playbook run (its run is counted), a Mission's own
    card (its steps are) and the ticket of an agent's heartbeat (its heartbeat is). Auto's review of a heartbeat
    has the heartbeat's source type too, but is work of its own."""
    heartbeat = and_(BoardTask.source_type == HEARTBEAT_TICKET,
                     func.coalesce(BoardTask.source_id, "").startswith(source_id_for("agent", "")))
    return or_(BoardTask.source_type.in_((PLAYBOOK_CARD, MISSION_CARD)), heartbeat)


def _running_elsewhere() -> Any:
    """The cards in progress that stand for work counted elsewhere: a Playbook run and its steps (the run is
    counted), and a Mission's own card while one of its steps is in progress. Between two steps, as it plans again
    or checks the work, the Mission's card is what says it is working."""
    step = aliased(BoardTask)
    a_step_runs = exists().where(step.workspace_id == BoardTask.workspace_id, step.parent_task_id == BoardTask.id,
                                 step.status == "in_progress")
    return or_(BoardTask.source_type == PLAYBOOK_CARD, and_(BoardTask.source_type == MISSION_CARD, a_step_runs))


def _coerce_int(value: Any, *, default: int) -> int:
    """Best-effort int from possibly-dirty JSON config."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _humanize_interval(minutes: int) -> str:
    """Human label for a heartbeat interval ('Every 30m', 'Hourly', 'Daily')."""
    if minutes < 60:
        return f"Every {minutes}m"
    if minutes % 1440 == 0:
        days = minutes // 1440
        return "Daily" if days == 1 else f"Every {days}d"
    if minutes % 60 == 0:
        hours = minutes // 60
        return "Hourly" if hours == 1 else f"Every {hours}h"
    return f"Every {minutes}m"


def _as_utc(dt: Optional[datetime]) -> Optional[datetime]:
    """Coerce a DB datetime (naive or aware) to UTC-aware; None stays None."""
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class ActivityService:
    """Request-scoped service — accepts a SQLAlchemy Session."""

    def __init__(self, db: Session, workspace_id: UUID):
        self.db = db
        self.workspace_id = workspace_id
        self._ws_str = str(workspace_id)

    # ── Public API ────────────────────────────────────────────────

    def get_feed(
        self,
        *,
        types: Optional[List[str]] = None,
        status: Optional[str] = None,
        period: str = "7d",
        limit: int = 20,
        offset: int = 0,
        agent_id: Optional[int] = None,
        reader_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Return a unified activity feed sorted by started_at DESC.

        Parameters
        ----------
        types : list of 'chat' | 'routine' | 'recipe' | 'task'
            Filter to specific activity types.  None = all.
        status : str or None
            Filter by mapped status (working / done / attention / upcoming).
        period : str
            Time window — '1d', '7d', '30d', '90d'.
        limit / offset : pagination controls.
        agent_id : int or None
            PRD-291 US-104: one agent's items only (``services.activity_agent_filter``).
        reader_id : int or None
            The reader's ``users.id``: the chats are the reader's own and the workspace's visitor
            conversations; with None, the visitor conversations alone (``services.activity_chat_reader``).

        ``total`` is more than ``offset`` and the page together exactly when the period holds more items (PRD-315
        4.1). It is the whole number only for the failed ones and on the last page.
        """
        if agent_id is not None:
            types = agent_feed_types(self.db, self.workspace_id, agent_id, types)
            if not types:
                return empty_feed(limit, offset)
        since = self._period_start(period)
        items: List[Dict[str, Any]] = []

        want_all = types is None or len(types) == 0
        want_types = set(types) if types else set()
        wanted = wanted_statuses(status)
        rows = offset + limit + 1  # the one over says there are more

        if (want_all or "chat" in want_types) and takes(wanted, COMPLETED):  # a chat is listed as completed
            items.extend(self._fetch_chats(since, rows, agent_id, reader_id))

        if want_all or "routine" in want_types:
            items.extend(self._fetch_routines(since, rows, agent_id, wanted))

        if want_all or "recipe" in want_types:
            items.extend(self._fetch_recipes(since, rows, agent_id, wanted))

        if want_all or "task" in want_types:
            items.extend(self._fetch_board_tasks(since, rows, agent_id, wanted))

        # Sort merged results by started_at DESC
        items.sort(key=lambda x: x["started_at"] or "", reverse=True)

        total = len(items)
        if wanted == FAILED_ONLY and agent_id is None:  # PRD-315 3.1: how many failed, as the Errors card counts them
            failed = count_failures(self.db, self.workspace_id, since)["by_type"]
            total = sum(count for kind, count in failed.items() if want_all or kind in want_types)
        page = items[offset : offset + limit]

        # PRD-221 S12: one bounded query enriches the page with the latest
        # orchestration event as a plain-English progress line.
        self._attach_last_progress(page)

        return {"items": page, "total": total, "limit": limit, "offset": offset}

    def _attach_last_progress(self, items: List[Dict[str, Any]]) -> None:
        """Attach ``last_progress`` to run-linked items from the latest
        orchestration event — ONE query for the whole page (never per-item).

        last_progress = {summary, at, requires_attention}. Items with no run
        link, or runs with no events, are left untouched.
        """
        from services.activity_progress import (
            progress_label,
            progress_requires_attention,
        )

        run_ids = list({
            i["orchestration_run_id"]
            for i in items
            if i.get("orchestration_run_id")
        })
        if not run_ids:
            return

        try:
            rows = self.db.execute(
                text(
                    """
                    SELECT DISTINCT ON (run_id) run_id, event_type, created_at
                    FROM orchestration_events
                    WHERE run_id::text = ANY(:run_ids)
                    ORDER BY run_id, created_at DESC
                    """
                ),
                {"run_ids": run_ids},
            ).fetchall()
        except Exception as e:
            logger.warning("last_progress enrichment skipped: %s", e)
            return

        latest = {str(r.run_id): r for r in rows}
        for item in items:
            rid = item.get("orchestration_run_id")
            event = latest.get(rid) if rid else None
            if not event:
                continue
            at = _as_utc(event.created_at)
            item["last_progress"] = {
                "summary": progress_label(event.event_type),
                "at": at.isoformat() if at else None,
                "requires_attention": progress_requires_attention(event.event_type),
            }

    def get_stats(self, *, period: str = "1d", answers: Answers = EVERY_ASK) -> Dict[str, Any]:
        """Return hero-card stats for the Activity Command Centre.

        Returns working_now, channels_live, completed_today, needs_attention.
        ``answers``: which asks the reader may answer, questions and approval
        grants each by its own rule (PRD-252 R5, PRD-266 D16, PRD-292).
        A count that cannot be read is left out, never answered as 0 (``unread_counts`` names it), so a reader that
        has more to say than the counts can still say it.
        """
        since = self._period_start(period)
        counts = {
            "working_now": self._read_count(self._count_working_now),
            "channels_live": self._read_count(self._count_channels_live),
            "completed_today": self._read_count(lambda: self._count_completed(since)),
            "needs_attention": self._read_count(lambda: self._count_needs_attention(answers=answers)),
            # The stats-strip, the shell and the Auto rail all read these two
            # and they were never in the payload — the AGENTS and QUEUE tiles
            # rendered blank by construction, not because nothing was running.
            "agents_active": self._read_count(self._count_agents_active),
            "tasks_in_queue": self._read_count(self._count_tasks_in_queue),
        }
        return {**{name: count for name, count in counts.items() if count is not None}, "period": period}

    def _read_count(self, count: Callable[[], int]) -> Optional[int]:
        """What ``count`` answers; None when it cannot be read, with the session left usable."""
        try:
            return count()
        except Exception:
            logger.exception("An activity count could not be read")
            self.db.rollback()
            return None

    # ── Chat Fetching ─────────────────────────────────────────────

    def _fetch_chats(self, since: datetime, max_rows: int, agent_id: Optional[int] = None,
                     reader_id: Optional[int] = None) -> List[Dict[str, Any]]:
        """Fetch recent chats scoped to workspace via messages join: the reader's own and the workspace's visitor
        conversations (``services.activity_chat_reader``), the ones ``agent_id`` answered in, given it."""
        try:
            # Subquery: chats that have messages in this workspace
            ws_filter = exists().where(
                (Message.chat_id == Chat.id)
                & (Message.workspace_id == self.workspace_id)
            )
            chats = (
                self.db.query(Chat)  # PRD-289: only a room has a room_kind; its members alone see it
                .filter(ws_filter, Chat.updated_at >= since, Chat.room_kind.is_(None), *chat_agent_filter(agent_id),
                        *chat_reader_filter(self.workspace_id, reader_id))
                .order_by(desc(Chat.updated_at))
                .limit(max_rows)
                .all()
            )

            first_messages = self._first_user_messages([chat.id for chat in chats])
            items: List[Dict[str, Any]] = []
            for chat in chats:
                summary = self._extract_message_text(first_messages.get(chat.id))

                # The agent that answered last (services.chat_answered_by records it in last_context)
                agent_info = self._agent_from_chat_context(chat.last_context)

                items.append(
                    self._build_feed_item(
                        id=str(chat.id),
                        item_type="chat",
                        name=chat.title or "Untitled Chat",
                        status="completed",  # Chats don't have running state in feed
                        started_at=chat.created_at,
                        completed_at=chat.updated_at,
                        agent=agent_info,
                        summary=summary,
                        source_id=str(chat.id),
                        source_url=chat_link(chat, reader_id),
                        trigger=None,
                    )
                )
            return items
        except Exception as e:
            logger.error("Failed to fetch chats for activity feed: %s", e, exc_info=True)
            self.db.rollback()
            return []

    def _first_user_messages(self, chat_ids: List[UUID]) -> Dict[UUID, Any]:
        """Each chat's first message from a person, by chat id, in one query."""
        if not chat_ids:
            return {}
        rows = (
            self.db.query(Message.chat_id, Message.parts)
            .filter(Message.chat_id.in_(chat_ids), Message.role == "user")
            .distinct(Message.chat_id)
            .order_by(Message.chat_id, Message.created_at, Message.id)
            .all()
        )
        return {row.chat_id: row for row in rows}

    # ── Routine (Heartbeat) Fetching ──────────────────────────────

    def _fetch_routines(self, since: datetime, max_rows: int, agent_id: Optional[int] = None,
                        wanted: Wanted = None) -> List[Dict[str, Any]]:
        """Fetch recent heartbeat executions as routine activity items (one agent's, given ``agent_id``)."""
        try:
            rows = self.db.execute(
                text("""
                    SELECT hr.id, hr.source_id, hr.source_type, hr.status, hr.findings,
                           hr.tokens_used, hr.created_at,
                           a.name AS agent_name, a.marketplace_icon AS agent_icon,
                           a.configuration->'heartbeat'->>'prompt' AS hb_prompt,
                           (SELECT ar.file_path FROM agent_reports ar
                             WHERE ar.heartbeat_result_id = hr.id
                             ORDER BY ar.created_at DESC LIMIT 1) AS report_path
                    FROM heartbeat_results hr
                    LEFT JOIN agents a ON hr.source_type = 'agent'
                        AND hr.source_id ~ '^\d+$'
                        AND a.id = CASE WHEN hr.source_id ~ '^\d+$'
                                        THEN CAST(hr.source_id AS INTEGER)
                                        ELSE NULL END
                    WHERE hr.workspace_id = :ws_id
                      AND hr.source_type IN ('agent', 'orchestrator')
                      AND hr.findings->0->>'finding_type' IS DISTINCT FROM :health_finding
                      AND hr.created_at >= :since
                      AND (CAST(:agent_id AS text) IS NULL
                           OR (hr.source_type = 'agent' AND hr.source_id = CAST(:agent_id AS text)))
                      AND CASE WHEN hr.status = 'success' THEN :succeeded ELSE :not_succeeded END
                    ORDER BY hr.created_at DESC
                    LIMIT :lim
                """),
                {"ws_id": self._ws_str, "since": since, "lim": max_rows, "health_finding": HEALTH_FINDING,
                 "agent_id": routine_agent_param(agent_id), **routine_params(wanted)},
            ).fetchall()

            items: List[Dict[str, Any]] = []
            for r in rows:
                # Map heartbeat status → feed status
                feed_status = "completed" if r.status == "success" else "failed"
                is_orchestrator = r.source_type == "orchestrator"
                # PRD-244 review (Gerard, 09-17): a routine row must say what
                # the heartbeat is FOR and what it FOUND, not "checked 3 items".
                purpose = "Workspace watch" if is_orchestrator else r.hb_prompt
                summary = self._routine_summary(r.findings, purpose)
                error_msg = self._routine_error(r.status, r.findings)

                agent_name = r.agent_name or ("Orchestrator" if is_orchestrator else "Unknown Agent")
                agent_info = None if is_orchestrator else {
                    "id": int(r.source_id) if r.source_id else None,
                    "name": r.agent_name or "Unknown Agent",
                    "avatar_url": r.agent_icon,
                }
                # The report this run produced (agent_reports.heartbeat_result_id)
                # opens in the file explorer, like the Agent Reports widget.
                source_url = (
                    f"/deliverables/explorer?path={r.report_path}" if r.report_path
                    else None if is_orchestrator
                    else f"/agents/{r.source_id}"
                )

                items.append(
                    self._build_feed_item(
                        id=f"routine-{r.id}",
                        item_type="routine",
                        name=f"{agent_name} Routine",
                        status=feed_status,
                        started_at=r.created_at,
                        completed_at=r.created_at,  # Heartbeats are near-instant
                        agent=agent_info,
                        summary=summary,
                        source_id=r.source_id,
                        source_url=source_url,
                        trigger="heartbeat",
                        error_message=error_msg,
                        tokens_used=r.tokens_used,
                    )
                )
            return items
        except Exception as e:
            logger.error("Failed to fetch routines for activity feed: %s", e, exc_info=True)
            self.db.rollback()
            return []

    # ── Recipe Execution Fetching ─────────────────────────────────

    def _fetch_recipes(self, since: datetime, max_rows: int, agent_id: Optional[int] = None,
                       wanted: Wanted = None) -> List[Dict[str, Any]]:
        """Fetch recent recipe executions as activity items (one agent's, given ``agent_id``)."""
        try:
            executions = (
                self.db.query(RecipeExecution)
                .filter(
                    RecipeExecution.workspace_id == self.workspace_id,
                    RecipeExecution.started_at >= since,
                    *recipe_agent_filter(agent_id), *run_filter(wanted),
                )
                .order_by(desc(RecipeExecution.started_at))
                .limit(max_rows)
                .all()
            )

            # Batch-fetch recipe names
            recipe_ids = {e.recipe_id for e in executions}
            recipes_by_id: Dict[int, WorkflowTemplate] = {}
            if recipe_ids:
                recipes = (
                    self.db.query(WorkflowTemplate)
                    .filter(WorkflowTemplate.id.in_(recipe_ids))
                    .all()
                )
                recipes_by_id = {r.id: r for r in recipes}

            items: List[Dict[str, Any]] = []
            for ex in executions:
                recipe = recipes_by_id.get(ex.recipe_id)
                recipe_name = recipe.name if recipe else f"Recipe #{ex.recipe_id}"

                # Calculate duration
                duration = None
                if ex.completed_at and ex.started_at:
                    duration = (ex.completed_at - ex.started_at).total_seconds()

                # Build step progress from step_results
                step_progress = self._build_step_progress(ex)

                # Map trigger
                trigger = self._map_recipe_trigger(ex.triggered_by)

                # Build deep-link to ExecutionKitchen.
                # /activity/execution renders ExecutionKitchen directly. The
                # old /activity?openExecution=... pattern only changed the
                # feed tab — it never opened the live run screen.
                exec_id = getattr(ex, "execution_id", None) or str(ex.id)
                recipe_template_id = recipe.template_id if recipe else str(ex.recipe_id)
                source_url = f"/activity/execution?id={exec_id}&recipeId={recipe_template_id}"

                # Aggregate tokens and duration from step_results
                total_tokens = 0
                total_duration_ms = 0
                step_res = ex.step_results or []
                if isinstance(step_res, list):
                    for sr in step_res:
                        if isinstance(sr, dict):
                            total_tokens += sr.get("tokens", 0) or 0
                            total_duration_ms += sr.get("duration_ms", 0) or 0

                items.append(
                    self._build_feed_item(
                        id=f"recipe-{exec_id}",
                        item_type="recipe",
                        name=recipe_name,
                        status=ex.status or "pending",
                        started_at=ex.started_at,
                        completed_at=ex.completed_at,
                        duration_seconds=duration,
                        agent=None,  # Recipes may use multiple agents
                        summary=self._recipe_summary(ex, recipe_name),
                        source_id=str(ex.recipe_id),
                        source_url=source_url,
                        trigger=trigger,
                        step_progress=step_progress,
                        error_message=ex.error_message,
                        total_tokens=total_tokens if total_tokens > 0 else None,
                        total_duration_ms=total_duration_ms if total_duration_ms > 0 else None,
                    )
                )
            return items
        except Exception as e:
            logger.error("Failed to fetch recipes for activity feed: %s", e, exc_info=True)
            self.db.rollback()
            return []

    # ── Board Task Fetching ───────────────────────────────────────

    def _fetch_board_tasks(self, since: datetime, max_rows: int, agent_id: Optional[int] = None,
                           wanted: Wanted = None) -> List[Dict[str, Any]]:
        """
        Fetch recent board tasks (kanban) as activity items so completions and
        in-flight work surface alongside heartbeats and chats (one agent's, given ``agent_id``).
        """
        try:
            tasks = (
                self.db.query(BoardTask)
                .filter(
                    BoardTask.workspace_id == self.workspace_id,
                    # started_at OR completed_at OR created_at within window;
                    # we use the most-recent of those for ordering downstream.
                    (
                        (BoardTask.started_at >= since) |
                        (BoardTask.completed_at >= since) |
                        (BoardTask.updated_at >= since)
                    ),
                    # Only show tasks an agent has actually touched. inbox/assigned
                    # tasks aren't "activity" yet — they're queued.
                    BoardTask.status.in_(ticket_statuses(wanted)),
                    *task_agent_filter(agent_id),
                )
                .order_by(desc(BoardTask.updated_at))
                .limit(max_rows)
                .all()
            )

            agent_ids = {t.assigned_agent_id for t in tasks if t.assigned_agent_id}
            agents_by_id: Dict[int, Agent] = {}
            if agent_ids:
                rows = self.db.query(Agent).filter(Agent.id.in_(agent_ids)).all()
                agents_by_id = {a.id: a for a in rows}

            numbers = ticket_numbers(self.db, self.workspace_id, tasks)  # PRD-252 R4
            return [self._board_feed_item(t, agents_by_id, numbers.get(t.id)) for t in tasks]
        except Exception as e:
            logger.error("Failed to fetch board tasks for activity feed: %s", e, exc_info=True)
            self.db.rollback()
            return []

    def _board_feed_item(self, t: BoardTask, agents_by_id: Dict[int, Agent],
                         number: Optional[str] = None) -> Dict[str, Any]:
        """One board ticket as a feed item, with its number (PRD-252 R4)."""
        # Map kanban statuses to the activity feed's internal status
        # vocabulary (running/completed/failed/pending) — same shape
        # heartbeats and recipes use, so STATUS_MAP / STATUS_VARIANT_MAP
        # work without special-casing (services.activity_status_filter).
        feed_status = TICKET_STATUS.get(t.status, COMPLETED)

        agent = agents_by_id.get(t.assigned_agent_id) if t.assigned_agent_id else None
        agent_info = ({"id": agent.id, "name": agent.name, "avatar_url": getattr(agent, "marketplace_icon", None)}
                      if agent else None)

        summary = ""
        if t.error_message:
            summary = str(t.error_message)
        elif t.result:
            summary = str(t.result)
        elif t.description:
            summary = str(t.description)

        board_item = self._build_feed_item(
            id=f"task-{t.id}",
            item_type="task",
            name=t.title or ticket_label(t, number),
            status=feed_status,
            started_at=t.started_at or t.created_at,
            completed_at=t.completed_at,
            agent=agent_info,
            summary=summary,
            source_id=str(t.id),
            # PRD-252 R1 (F218): the board opens a ticket for ?task_id=; ?task= opened nothing.
            # PRD-292 D14: the section form; rows written with ?tab=board still redirect.
            source_url=f"/command-center/board?task_id={t.id}",
            trigger=t.source_type,
            error_message=t.error_message,
        )
        # PRD-221 S12: carry the run link so get_feed can attach a
        # plain-English last_progress line from orchestration_events.
        board_item["orchestration_run_id"] = (
            str(t.orchestration_run_id) if t.orchestration_run_id else None
        )
        # PRD-252 R5: the feed names a ticket's stage in the board's words; the
        # mapped status above stays for the feed's filters.
        board_item["board_status"] = t.status
        board_item["number"] = number
        return board_item

    # ── Stats Helpers ─────────────────────────────────────────────

    def _count_working_now(self) -> int:
        """How much work is in flight right now, each piece once: running recipe
        executions AND board tickets an agent currently holds (see ``_running_elsewhere``).

        Night 1 (2026-09-18): this counted only ``RecipeExecution.running``, so
        the header read "0 agents working" with six tickets in progress — the
        whole night's work went through the board, not through recipes.
        """
        recipe_running = self.db.query(func.count(RecipeExecution.id)).filter(
            RecipeExecution.workspace_id == self.workspace_id,
            RecipeExecution.status == "running",
        ).scalar() or 0
        return recipe_running + self._count_tickets(BoardTask.status == "in_progress", ~_running_elsewhere())

    def _count_agents_active(self) -> int:
        """Distinct agents holding work right now — what the AGENTS tile means.

        The stats payload never carried this key, so the tile that reads it was
        structurally blank no matter what the workspace was doing.
        """
        return self.db.query(func.count(func.distinct(BoardTask.assigned_agent_id))).filter(
            BoardTask.workspace_id == self.workspace_id,
            BoardTask.status == "in_progress",
        ).scalar() or 0

    def _count_tasks_in_queue(self) -> int:
        """Tickets waiting to be picked up — the QUEUE tile, likewise never sent."""
        return self._count_tickets(BoardTask.status.in_(("inbox", "assigned")))

    def _count_tickets(self, *wanted: Any) -> int:
        """How many of the workspace's tickets meet the ``wanted`` conditions."""
        return self.db.query(func.count(BoardTask.id)).filter(
            BoardTask.workspace_id == self.workspace_id, *wanted,
        ).scalar() or 0

    def _count_channels_live(self) -> int:
        """How many of the workspace's channels work: the rows whose status is active."""
        return self.db.execute(
            text("SELECT COUNT(*) FROM channel_connections WHERE workspace_id = :ws_id AND status = :active"),
            {"ws_id": self._ws_str, "active": CHANNEL_ACTIVE}).scalar() or 0

    def _count_completed(self, since: datetime) -> int:
        """The work finished since ``since``, each piece once: Playbook runs that completed, heartbeats that
        succeeded, and the tickets done (a Mission's steps among them, see ``_finished_elsewhere``)."""
        recipe_done = self.db.query(func.count(RecipeExecution.id)).filter(
            RecipeExecution.workspace_id == self.workspace_id,
            RecipeExecution.status == "completed",
            RecipeExecution.completed_at >= since,
        ).scalar() or 0
        heartbeats_done = self.db.execute(
            text("""
                SELECT COUNT(*)
                FROM heartbeat_results
                WHERE workspace_id = :ws_id
                  AND source_type IN ('agent', 'orchestrator')
                  AND findings->0->>'finding_type' IS DISTINCT FROM :health_finding
                  AND status = 'success'
                  AND created_at >= :since
            """),
            {"ws_id": self._ws_str, "since": since, "health_finding": HEALTH_FINDING},
        ).scalar() or 0
        tickets_done = self._count_tickets(
            BoardTask.status == "done",
            BoardTask.completed_at >= since,
            ~_finished_elsewhere(),
        )
        return recipe_done + heartbeats_done + tickets_done

    def _count_needs_attention(self, *, answers: Answers) -> int:
        """PRD-252 R5: ATTENTION is the Needs-you number (services/needs_you.py).

        It summed failed playbook runs, routine errors, every Review or Blocked
        ticket and every pending grant, so a ticket blocked on a grant counted
        twice and a mission step waiting on its own mission counted as the
        owner's. Now it is the number the Board tab, Needs you and Auto show,
        for any period (F246: what waits for the owner has no window).
        """
        return needs_you_counts(self.db, self.workspace_id, answers=answers)["total"]

    # ── Feed Item Builder ─────────────────────────────────────────

    @staticmethod
    def _build_feed_item(
        *,
        id: str,
        item_type: str,
        name: str,
        status: str,
        started_at: Optional[datetime],
        completed_at: Optional[datetime] = None,
        duration_seconds: Optional[float] = None,
        agent: Optional[Dict[str, Any]] = None,
        summary: str = "",
        source_id: Optional[str] = None,
        source_url: Optional[str] = None,
        trigger: Optional[str] = None,
        channel: Optional[Dict[str, str]] = None,
        step_progress: Optional[Dict[str, Any]] = None,
        error_message: Optional[str] = None,
        tokens_used: Optional[int] = None,
        total_tokens: Optional[int] = None,
        total_duration_ms: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Construct a unified ActivityFeedItem dict matching PRD-72 schema."""
        if duration_seconds is None and completed_at and started_at:
            duration_seconds = (completed_at - started_at).total_seconds()

        return {
            "id": id,
            "type": item_type,
            "name": name,
            "status": status,
            "started_at": utc_iso(started_at),
            "completed_at": utc_iso(completed_at),
            "duration_seconds": round(duration_seconds, 1) if duration_seconds else None,
            "agent": agent,
            "agents": [agent] if agent else [],
            "summary": summary[:300] if summary else "",
            "source_id": source_id,
            "source_url": source_url,
            "trigger": trigger,
            "channel": channel,
            "step_progress": step_progress,
            "error_message": error_message,
            "tokens_used": tokens_used,
            "total_tokens": total_tokens,
            "total_duration_ms": total_duration_ms,
        }

    # ── Internal Helpers ──────────────────────────────────────────

    @staticmethod
    def _period_start(period: str) -> datetime:
        """Convert a period string to a datetime threshold."""
        days_map = {"1d": 1, "7d": 7, "30d": 30, "90d": 90}
        days = days_map.get(period, 7)
        return datetime.utcnow() - timedelta(days=days)

    @staticmethod
    def _extract_message_text(message) -> str:
        """Extract plain text from a Message's JSONB parts field."""
        if not message:
            return ""
        parts = message.parts or []
        for part in parts:
            if isinstance(part, dict) and part.get("type") == "text":
                text_val = part.get("text", "")
                return text_val[:100]
            if isinstance(part, str):
                return part[:100]
        return ""

    @staticmethod
    def _agent_from_chat_context(last_context) -> Optional[Dict[str, Any]]:
        """Extract agent info from a chat's last_context JSONB."""
        if not last_context or not isinstance(last_context, dict):
            return None
        agent_id = last_context.get("agent_id")
        agent_name = last_context.get("agent_name")
        if agent_id:
            return {
                "id": agent_id,
                "name": agent_name or "Agent",
                "avatar_url": None,
            }
        return None

    @staticmethod
    def _routine_summary(findings, purpose: Optional[str] = None) -> str:
        """One line for the feed: what the heartbeat is for, and what it found.

        `purpose` is the heartbeat prompt (first line, trimmed). The finding is
        the first informative check's detail (llm_analysis, checklist,
        agent_health, cli_ticket), first line, trimmed. Falls back to the
        finding count, then to the old fixed line — never fabricates.
        """
        if isinstance(findings, str):
            try:
                findings = json.loads(findings)
            except (json.JSONDecodeError, TypeError):
                findings = None

        finding = None
        if isinstance(findings, list):
            # What the run concluded beats what it merely confirmed: an LLM
            # analysis or a checklist result is the line worth showing, and
            # "Agent responsive" is boilerplate — so pick by kind, not by the
            # order the checks happen to be appended in.
            details = {}
            for f in (each for each in findings if isinstance(each, dict)):
                detail = as_written(f.get("detail"))  # PRD-315 2.3: a tool call written as text is not a finding
                if isinstance(detail, str) and detail.strip():
                    details.setdefault(f.get("check"), detail)
            for check in ("llm_analysis", "checklist", "cli_ticket", "agent_health"):
                if check in details:
                    finding = ActivityService._first_line(details[check], 140)
                    break
            if finding is None:
                count = len(findings)
                finding = f"Checked {count} item{'s' if count != 1 else ''}" if count else None

        head = ActivityService._first_line(purpose, 60) if isinstance(purpose, str) and purpose.strip() else None
        if head and finding:
            return f"{head} — {finding}"
        return head or finding or "Routine check completed"

    @staticmethod
    def _first_line(text: str, limit: int) -> str:
        line = next((l.strip() for l in text.splitlines() if l.strip()), "").rstrip(".")
        return line if len(line) <= limit else line[: limit - 1].rstrip() + "…"

    @staticmethod
    def _routine_error(status: str, findings) -> Optional[str]:
        """Extract error message from routine findings."""
        if status != "error":
            return None
        if not findings:
            return "Unknown error"
        if isinstance(findings, str):
            try:
                findings = json.loads(findings)
            except (json.JSONDecodeError, TypeError):
                return "Unknown error"
        if isinstance(findings, list):
            for f in findings:
                if isinstance(f, dict) and f.get("check") in ("error", "llm_error"):
                    return f.get("detail", "")[:500]
        return "Heartbeat execution failed"

    @staticmethod
    def _build_step_progress(execution: RecipeExecution) -> Optional[Dict[str, Any]]:
        """Build step_progress dict from recipe execution data."""
        meta = execution.execution_metadata or {}
        total_steps = meta.get("total_steps", 0)
        if not total_steps:
            return None

        from core.playbook_review_gate import latest_per_step

        # PRD-298: one result per step, its latest, when a review gate ran steps again
        raw_results = execution.step_results or []
        step_results = latest_per_step(raw_results) if isinstance(raw_results, list) else raw_results
        steps = []
        for i in range(total_steps):
            if i < len(step_results):
                sr = step_results[i] if isinstance(step_results, list) else {}
                step_status = sr.get("status", "completed") if isinstance(sr, dict) else "completed"
                step_name = sr.get("name", f"Step {i + 1}") if isinstance(sr, dict) else f"Step {i + 1}"
            else:
                step_status = "pending"
                step_name = f"Step {i + 1}"
            steps.append({"name": step_name, "status": step_status})

        current = execution.current_step or 0
        return {"current": current, "total": total_steps, "steps": steps}

    @staticmethod
    def _map_recipe_trigger(triggered_by: Optional[str]) -> Optional[str]:
        """Map recipe triggered_by to PRD trigger types."""
        if not triggered_by:
            return "manual"
        triggered_lower = triggered_by.lower()
        if "cron" in triggered_lower or "schedule" in triggered_lower:
            return "scheduled"
        if "webhook" in triggered_lower:
            return "webhook"
        if "event" in triggered_lower:
            return "event"
        return "manual"

    # ── Schedule Endpoint ────────────────────────────────────────

    def get_schedule(self, *, range_days: int = 7) -> Dict[str, Any]:
        """Upcoming scheduled work for the calendar — a STATELESS read of
        configured schedules straight from the DB (PRD-162 WS-7).

        No APScheduler in-process state is consulted, so the response is
        IDENTICAL on every uvicorn worker: the calendar can never return an
        empty 200 just because this worker isn't the one hosting the scheduler.
        Recurrence math (interval->cron, next_run) goes through the one shared
        ``schedule_util`` so the calendar, the scheduler, and the
        ``platform_get_schedule`` tool all agree.
        """
        now = datetime.now(timezone.utc)
        horizon = now + timedelta(days=max(1, range_days))

        # Each source is isolated: one failing/absent source (a bad cron, a
        # missing optional table) must never blank the whole calendar (Q49).
        items: List[Dict[str, Any]] = []
        for source in (
            self._heartbeat_items,
            self._playbook_cron_items,
            self._scheduled_task_items,
            self._mission_sla_items,
            self._board_task_sla_items,
            self._social_post_items,
        ):
            try:
                items.extend(source(now, horizon))
            except Exception as e:  # noqa: BLE001 — resilience boundary
                logger.error("schedule source %s failed: %s", source.__name__, e, exc_info=True)
                self.db.rollback()
        items.sort(key=lambda x: x.get("next_run_at") or "9999")

        # Data is DB-authoritative and worker-invariant, so the listing is always
        # "active". Whether the scheduler is actually firing is a separate,
        # non-blocking health signal (PRD-162 S2 banner) and never gates render.
        return {"scheduled": items, "scheduler_active": True}

    def get_scheduler_health(self) -> Dict[str, Any]:
        """Advisory, worker-invariant scheduler health for the banner (Q49).

        NEVER gates the calendar render — the listing is DB-authoritative. This
        only answers "is the scheduler actually firing?" by checking when a
        heartbeat last ran (DB-backed, so identical on every worker). ``healthy``
        is None when we can't tell (no history / probe failed) so the banner can
        stay quiet rather than cry wolf.
        """
        try:
            row = self.db.execute(
                text(
                    """
                    SELECT MAX(hr.created_at) AS last
                    FROM heartbeat_results hr
                    JOIN agents a
                      ON a.workspace_id = :ws
                     AND hr.source_type = 'agent'
                     AND hr.source_id ~ '^[0-9]+$'
                     AND a.id = CAST(hr.source_id AS INTEGER)
                    WHERE hr.workspace_id = :ws
                    """
                ),
                {"ws": self._ws_str},
            ).fetchone()
        except Exception as e:  # noqa: BLE001 — advisory probe, never raises to the UI
            logger.warning("scheduler health probe failed: %s", e)
            self.db.rollback()
            return {"healthy": None, "last_fired_at": None}

        last_fired = _as_utc(row.last) if row else None
        if last_fired is None:
            return {"healthy": None, "last_fired_at": None}
        healthy = (datetime.now(timezone.utc) - last_fired) < timedelta(hours=2)
        return {"healthy": healthy, "last_fired_at": last_fired.isoformat()}

    def _mission_sla_items(
        self, now: datetime, horizon: datetime
    ) -> List[Dict[str, Any]]:
        """Mission SLA deadlines — ONE query over active (uncompleted) missions
        with a deadline. A past deadline on a still-running mission surfaces as a
        missed SLA (the frontend styles past-due items distinctly)."""
        rows = self.db.execute(
            text(
                """
                SELECT id, goal, state, deadline
                FROM orchestration_runs
                WHERE workspace_id = :ws
                  AND deadline IS NOT NULL
                  AND completed_at IS NULL
                """
            ),
            {"ws": self._ws_str},
        ).fetchall()
        items: List[Dict[str, Any]] = []
        for row in rows:
            deadline = _as_utc(row.deadline)
            if deadline is None or deadline > horizon:
                continue
            goal = ((row.goal or "").strip() or "Mission").splitlines()[0]
            items.append({
                "id": f"mission-{row.id}",
                "mission_id": row.id,
                "name": goal[:80],
                "type": "mission",
                "next_run_at": deadline.isoformat(),
                "frequency": "SLA deadline",
                "agent_name": None,
                "agent_id": None,
                "recurrence": {
                    "cron_expression": None,
                    "interval_minutes": None,
                    "timezone": "UTC",
                    "active_hours": None,
                },
            })
        return items

    def _heartbeat_items(
        self, now: datetime, horizon: datetime
    ) -> List[Dict[str, Any]]:
        """Agent heartbeat routines — ONE query over workspace agents (no N+1)."""
        agents = (
            self.db.query(Agent.id, Agent.name, Agent.configuration)
            .filter(Agent.workspace_id == self.workspace_id)
            .all()
        )
        items: List[Dict[str, Any]] = []
        for agent in agents:
            cfg = agent.configuration if isinstance(agent.configuration, dict) else {}
            hb = cfg.get("heartbeat")
            # The same rule the scheduler applies (heartbeat_service._load_heartbeat_configs:
            # `if hb.get("enabled")`) and the GET config reports (`enabled` defaults to
            # False): a block without the flag never fires, so it is not a routine. The old
            # `is False` test put every such agent on the calendar hourly (2026-09-11).
            if not isinstance(hb, dict) or not hb.get("enabled"):
                continue
            interval = _coerce_int(hb.get("interval_minutes"), default=60)
            tz = hb.get("timezone") or "UTC"
            active_hours = hb.get("active_hours")
            cron = interval_to_cron(interval)
            nxt = next_run(cron, now=now, tz=tz, active_hours=active_hours)
            if nxt is None or nxt > horizon:
                continue
            items.append({
                "id": f"routine-{agent.id}",
                "name": f"{agent.name} Routine",
                "type": "routine",
                "next_run_at": nxt.isoformat(),
                "frequency": _humanize_interval(interval),
                "agent_name": agent.name,
                "agent_id": agent.id,
                "recurrence": {
                    "cron_expression": cron,
                    "interval_minutes": interval,
                    "timezone": tz,
                    "active_hours": active_hours,
                },
            })
        return items

    def _playbook_cron_items(
        self, now: datetime, horizon: datetime
    ) -> List[Dict[str, Any]]:
        """Cron-scheduled playbooks — ONE query over workspace workflow templates."""
        templates = (
            self.db.query(
                WorkflowTemplate.id,
                WorkflowTemplate.name,
                WorkflowTemplate.schedule_config,
            )
            .filter(WorkflowTemplate.workspace_id == self.workspace_id)
            .all()
        )
        items: List[Dict[str, Any]] = []
        for tpl, sc, shown in timers_to_show(self.db, self.workspace_id, templates):
            cron = sc["cron_expression"]
            if not is_valid_cron(cron):
                continue
            tz = sc.get("timezone") or "UTC"
            active_hours = sc.get("active_hours")
            nxt = next_run(cron, now=now, tz=tz, active_hours=active_hours)
            if nxt is None or nxt > horizon:
                continue
            items.append({
                "id": f"recipe-{tpl.id}",
                "playbook_id": tpl.id,
                "name": tpl.name,
                "type": "recipe",
                "next_run_at": nxt.isoformat(),
                "frequency": cron,
                **shown,  # PRD-319 US-105: held and unpaid are greyed
                "agent_name": None,
                "agent_id": None,
                "recurrence": {
                    "cron_expression": cron,
                    "interval_minutes": None,
                    "timezone": tz,
                    "active_hours": active_hours,
                },
            })
        return items

    def _scheduled_task_items(self, now: datetime, horizon: datetime) -> List[Dict[str, Any]]:
        """PRD-266 D27 (US-018a): active and paused scheduled tasks (services/activity_scheduled_task_items.py)."""
        return scheduled_task_items(self.db, self.workspace_id, now, horizon)

    def _social_post_items(self, now: datetime, horizon: datetime) -> List[Dict[str, Any]]:
        """PRD-251 D10 (US-307): the social posts still to go out (services/activity_social_items.py)."""
        return social_post_items(self.db, self.workspace_id, now, horizon)

    def _board_task_sla_items(
        self, now: datetime, horizon: datetime
    ) -> List[Dict[str, Any]]:
        """Board-task SLA deadlines — ONE query over open tasks with a deadline.

        Every board task carries an ``sla_deadline`` (stamped from its priority at
        creation, or set explicitly by ``platform_create_task``) and the board
        card shows it, but until now the calendar never did. Same rule as the
        mission SLA source: a past deadline on a still-open task is included as
        overdue (the frontend styles past-due items distinctly); a deadline past
        the horizon is not."""
        rows = self.db.execute(
            text(
                f"""
                SELECT t.id, t.title, t.status, t.priority, t.sla_deadline,
                       t.assigned_agent_id, a.name AS agent_name
                FROM board_tasks t
                LEFT JOIN agents a ON a.id = t.assigned_agent_id
                WHERE t.workspace_id = :ws
                  AND t.sla_deadline IS NOT NULL
                  AND t.status NOT IN ({_BOARD_CLOSED_SQL})
                """
            ),
            {"ws": self._ws_str},
        ).fetchall()
        items: List[Dict[str, Any]] = []
        for row in rows:
            deadline = _as_utc(row.sla_deadline)
            if deadline is None or deadline > horizon:
                continue
            title = (row.title or "").strip() or "Task"
            items.append({
                "id": f"board-{row.id}",
                "board_task_id": row.id,
                "name": title[:80],
                "type": "task_due",
                "next_run_at": deadline.isoformat(),
                "frequency": "SLA deadline",
                "agent_name": row.agent_name,
                "agent_id": row.assigned_agent_id,
                "status": row.status,
                "priority": row.priority,
                "recurrence": {
                    "cron_expression": None,
                    "interval_minutes": None,
                    "timezone": "UTC",
                    "active_hours": None,
                },
            })
        return items

    # ── Agent Reports Endpoint ─────────────────────────────────

    def get_agent_reports(self, *, agent_ids: Optional[List[int]] = None) -> Dict[str, Any]:
        """Latest execution summary per agent.

        With ``agent_ids`` the caller picks the agents. Without them, the agents
        that have reported most recently — night 1 (2026-09-18) ended with twelve
        reports on the record and this panel blank, because it only ever asked
        about the three agents localStorage happened to have pinned.
        """
        reports: List[Dict[str, Any]] = []

        if not agent_ids:
            agent_ids = self._recently_reporting_agent_ids()
        if not agent_ids:
            return {"reports": reports}

        # Fetch agent metadata
        agents = (
            self.db.query(Agent)
            .filter(
                Agent.id.in_(agent_ids),
                Agent.workspace_id == self.workspace_id,
            )
            .all()
        )
        agents_by_id = {a.id: a for a in agents}

        # Get latest heartbeat result per agent
        for aid in agent_ids:
            agent = agents_by_id.get(aid)
            if not agent:
                continue

            try:
                row = self.db.execute(
                    text("""
                        SELECT hr.id, hr.status, hr.findings, hr.tokens_used, hr.created_at
                        FROM heartbeat_results hr
                        WHERE hr.workspace_id = :ws_id
                          AND hr.source_type = 'agent'
                          AND hr.source_id = :agent_id
                        ORDER BY hr.created_at DESC
                        LIMIT 1
                    """),
                    {"ws_id": self._ws_str, "agent_id": str(aid)},
                ).fetchone()

                summary = ""
                status = "no_data"
                last_run = None
                execution_id = None

                if row:
                    status = "completed" if row.status == "success" else "failed"
                    summary = self._routine_summary(row.findings)
                    last_run = utc_iso(row.created_at)
                    execution_id = str(row.id)

                # The latest deliverable's file_path, in a savepoint: a failed read costs only this path
                latest_file_path = agent_latest_deliverable.latest_file_path(self.db, self._ws_str, aid)

                reports.append({
                    "agent_id": aid,
                    "agent_name": agent.name,
                    "agent_icon": agent.marketplace_icon,
                    "status": status,
                    "summary": summary[:300],
                    "last_run": last_run,
                    "execution_id": execution_id,
                    "latest_file_path": latest_file_path,
                })
            except Exception as e:
                logger.error("Failed to fetch report for agent %d: %s", aid, e, exc_info=True)
                reports.append({
                    "agent_id": aid,
                    "agent_name": agent.name if agent else f"Agent #{aid}",
                    "agent_icon": None,
                    "status": "error",
                    "summary": "",
                    "last_run": None,
                    "execution_id": None,
                })

        return {"reports": reports}

    def _recently_reporting_agent_ids(self) -> List[int]:
        """The workspace's agents with the most recent heartbeat results."""
        try:
            rows = self.db.execute(
                text("""
                    SELECT source_id, MAX(created_at) AS latest
                    FROM heartbeat_results
                    WHERE workspace_id = :ws_id AND source_type = 'agent'
                    GROUP BY source_id
                    ORDER BY latest DESC
                    LIMIT :limit
                """),
                {"ws_id": self._ws_str, "limit": RECENT_REPORTING_AGENTS},
            ).fetchall()
        except Exception:  # noqa: BLE001 — an empty panel beats a 500
            logger.warning("Failed to list recently reporting agents", exc_info=True)
            return []
        ids: List[int] = []
        for row in rows:
            try:
                ids.append(int(row.source_id))
            except (TypeError, ValueError):
                continue
        return ids

    @staticmethod
    def _recipe_summary(execution: RecipeExecution, recipe_name: str) -> str:
        """Build a context-line summary for a recipe execution."""
        meta = execution.execution_metadata or {}
        total_steps = meta.get("total_steps", 0)
        current = execution.current_step or 0

        if execution.status == "running" and total_steps:
            return f"Step {current} of {total_steps}"
        if execution.status == "completed" and total_steps:
            return f"All {total_steps} steps completed"
        if execution.status == "failed":
            return execution.error_message[:100] if execution.error_message else "Execution failed"
        return recipe_name
