"""
Mission Dispatcher — PRD-82A/82C Parallel Mission Coordinator
==============================================================

Parallel dispatch of orchestration tasks to roster agents via
execute_with_prompt(). Dispatches up to max_concurrent tasks simultaneously.

Key patterns:
- Optimistic claim: raw SQL UPDATE with version_id check prevents double-dispatch
- Parallel dispatch: dispatch_ready() sends up to max_concurrent tasks per tick
- AgentMatcher selects best agent; no match → fail with NO_AGENT_AVAILABLE (match_wait: once scores are complete)
- Board task created before dispatch for kanban visibility
- Agent output stored on task.output; tokens tracked per task and per run

Source: PRD-82A Sections 4.4 (claim pattern), 8 (failure codes), 9 (budget tracking)
        PRD-82C Section US-002 (parallel dispatch)
        PRD-102 Section 6 (dispatcher design)
"""

import logging
from dataclasses import dataclass
import warnings
from typing import Any, Dict, List, Optional, Sequence
from uuid import UUID

from sqlalchemy import and_, text
from sqlalchemy.orm import Session

from config import Config
from services.step_lessons import a_steps_prompt_carries_its_lessons  # F249/F269
from services.brand_hooks import a_mission_steps_answer_is_on_brand, a_steps_prompt_carries_the_brand_rules
from core.models.core import Agent
from core.models.orchestration import OrchestrationRun, OrchestrationTask
from modules.coordination.one_step_at_a_time import one_step_at_a_time, waits_its_turn
from core.models.orchestration_enums import (
    ActorType,
    BudgetStatus,
    EventType,
    FailureReasonCode,
    RunState,
    StopReason,
    TaskState,
    TaskType,
)
from modules.coordination.step_inputs import with_its_inputs
from modules.coordination.owner_note import a_steps_prompt_carries_the_owners_note
from modules.coordination.agent_matcher import AgentMatcher, MatchResult
from modules.coordination.match_wait import WAITING_FOR_SCORES, stop_waiting, waits_for_scores  # #2102
from modules.coordination.credit_pause import pauses_when_credit_runs_out
from modules.coordination.step_card_agent import runs_on_the_cards_agent
from services.cli_ticket_lane import note_open_step_cards, stopped_waiting_note
from services.mission_cost import PLANNING_LANES
from services.orchestration_board_bridge import create_task_board_task, sync_board_status
from services.orchestration_deps import DependencyResolver
from services.orchestration_state import (
    ConflictError,
    emit_event,
    transition_run,
    transition_task,
)
from modules.coordination.redo_dependents import runs_again_after_a_redo
from services.workflow_engine.mission_side import with_their_own_agent

logger = logging.getLogger(__name__)

# F153: a runtime (Claude Code session) task's tokens, kept on the run config
# for visibility. They run on the owner's subscription and are never spend.
SESSION_TOKENS_KEY = "session_tokens"

# F142 (d1): how much of the owner's goal each task's prompt carries.
MISSION_GOAL_PROMPT_CHARS = 2000


def session_tokens(run: Any) -> int:
    """The run's tokens that ran in Claude Code sessions (never spend)."""
    try:
        return max(0, int((getattr(run, "config", None) or {}).get(SESSION_TOKENS_KEY) or 0))
    except (TypeError, ValueError, AttributeError):
        return 0


def _booked_spend(db: Optional[Session], run: Any) -> tuple:
    """The run's API calls as ``llm_usage`` booked them: ``(dollars, tokens)``, (0, 0) when it cannot be read. A
    ``session`` row is the owner's subscription, not spend. Planning is spend (PRD-307), but its tokens are left out:
    ``run.tokens_used`` never counts them, so they would hide a step's tokens that are not booked yet."""
    from numbers import Number

    run_id, workspace_id = getattr(run, "id", None), getattr(run, "workspace_id", None)
    if db is None or run_id is None or workspace_id is None:
        return 0.0, 0
    try:
        with db.begin_nested():
            row = db.execute(
                text("SELECT COALESCE(SUM(total_cost), 0), COALESCE(SUM(total_tokens) FILTER (WHERE "
                     "COALESCE(request_type, '') <> ALL(:planning)), 0) FROM llm_usage WHERE workspace_id = "
                     "CAST(:ws AS uuid) AND execution_id = :ref AND COALESCE(request_type, '') <> 'session'"),
                {"ws": str(workspace_id), "ref": f"mission:{run_id}", "planning": list(PLANNING_LANES)},
            ).first()
    except Exception:  # noqa: BLE001 — the budget prices the tokens instead
        logger.warning("F153: llm_usage unreadable for run %s — pricing its tokens", run_id, exc_info=True)
        return 0.0, 0
    cost, tokens = (row[0], row[1]) if row else (0, 0)
    if not isinstance(cost, Number) or not isinstance(tokens, Number):
        return 0.0, 0
    return float(cost), int(tokens)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DispatchResult:
    """Immutable result of a dispatch attempt."""

    dispatched: bool
    task_id: Optional[UUID] = None
    agent_id: Optional[int] = None
    agent_name: Optional[str] = None
    skipped_reason: Optional[str] = None
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# MissionDispatcher
# ---------------------------------------------------------------------------


class MissionDispatcher:
    """
    Sequential task dispatcher for orchestration missions.

    Stateless — all data comes from DB. Caller manages transactions.
    """

    @staticmethod
    def count_active_tasks(db: Session, run_id: UUID) -> int:
        """
        Count tasks in ASSIGNED or RUNNING state for this run.

        Used by dispatch_ready() to determine available dispatch slots.
        """
        return (
            db.query(OrchestrationTask.id)
            .filter(
                and_(
                    OrchestrationTask.run_id == run_id,
                    OrchestrationTask.state.in_([
                        TaskState.ASSIGNED.value,
                        TaskState.RUNNING.value,
                    ]),
                )
            )
            .count()
        )

    @staticmethod
    def has_active_task(db: Session, run_id: UUID) -> bool:
        """
        Check if any task for this run is currently ASSIGNED or RUNNING.

        .. deprecated:: 82C
            Use :meth:`count_active_tasks` with :meth:`dispatch_ready` instead.
        """
        warnings.warn(
            "has_active_task() is deprecated, use count_active_tasks() + dispatch_ready()",
            DeprecationWarning,
            stacklevel=2,
        )
        return MissionDispatcher.count_active_tasks(db, run_id) > 0

    @staticmethod
    def claim_task(
        db: Session,
        task: OrchestrationTask,
        agent_id: int,
    ) -> bool:
        """
        Atomically claim a queued task using optimistic locking.

        Uses raw SQL to perform a conditional UPDATE that only succeeds if
        the task is still in 'queued' state with the expected version_id.
        This prevents double-dispatch under concurrent ticks.

        Args:
            db: SQLAlchemy session.
            task: The OrchestrationTask to claim (must be in 'queued' state).
            agent_id: The agent ID to assign.

        Returns:
            True if claim succeeded, False if another instance claimed it.
        """
        result = db.execute(
            text("""
                UPDATE orchestration_tasks
                SET state = :new_state,
                    state_type = 'active',
                    assigned_agent_id = :agent_id,
                    version_id = version_id + 1,
                    updated_at = NOW()
                WHERE id = :task_id
                  AND state IN ('queued', 'retrying')
                  AND version_id = :expected_version
            """),
            {
                "new_state": TaskState.ASSIGNED.value,
                "agent_id": agent_id,
                "task_id": str(task.id),
                "expected_version": task.version_id,
            },
        )

        claimed = result.rowcount > 0

        if claimed:
            # Refresh ORM instance to pick up the raw SQL changes
            db.expire(task)
            logger.info(
                "Claimed task %s for agent %d (version %d → %d)",
                task.id,
                agent_id,
                task.version_id - 1 if task.version_id else 0,
                task.version_id,
            )
        else:
            logger.info(
                "Claim failed for task %s (likely already claimed by another instance)",
                task.id,
            )

        return claimed

    @staticmethod
    def dispatch_next(
        db: Session,
        run: OrchestrationRun,
        agents: Sequence[Agent],
    ) -> DispatchResult:
        """
        Find and dispatch the next queued task for a mission run.

        .. deprecated:: 82C
            Use :meth:`dispatch_ready` for parallel dispatch.

        Enforces sequential execution: if any task is ASSIGNED or RUNNING,
        returns without dispatching.

        Args:
            db: SQLAlchemy session (caller manages transaction).
            run: The OrchestrationRun to dispatch for.
            agents: Candidate roster agents for the workspace.

        Returns:
            DispatchResult with dispatch outcome.
        """
        warnings.warn(
            "dispatch_next() is deprecated, use dispatch_ready() for parallel dispatch",
            DeprecationWarning,
            stacklevel=2,
        )
        run_id = run.id

        # --- Sequential enforcement (legacy behavior) ---
        if MissionDispatcher.count_active_tasks(db, run_id) > 0:
            return DispatchResult(
                dispatched=False,
                skipped_reason="active_task_exists",
            )

        # --- Find already-queued or retrying tasks first ---
        actionable = (
            db.query(OrchestrationTask)
            .filter(
                and_(
                    OrchestrationTask.run_id == run_id,
                    OrchestrationTask.state.in_([
                        TaskState.QUEUED.value,
                        TaskState.RETRYING.value,
                    ]),
                )
            )
            .order_by(OrchestrationTask.sequence_number)
            .first()
        )

        if actionable:
            task = actionable
        else:
            # --- Find ready tasks (pending with all deps met) ---
            ready_tasks = DependencyResolver.get_ready_tasks(db, run_id)
            if not ready_tasks:
                return DispatchResult(
                    dispatched=False,
                    skipped_reason="no_ready_tasks",
                )
            task = ready_tasks[0]

        return MissionDispatcher._dispatch_single(db, run, task, agents)

    @staticmethod
    def _no_agent_fits(
        db: Session, task: OrchestrationTask, agents: Sequence[Agent], signals: Any,
    ) -> DispatchResult:
        """No agent matched the step: it fails with the reason, or waits while the scores are incomplete."""
        if waits_for_scores(task, agents, signals):
            db.flush()
            logger.warning("Task %s: no agent matched without their capability cards; trying again", task.id)
            return DispatchResult(dispatched=False, task_id=task.id, skipped_reason=WAITING_FOR_SCORES)
        stop_waiting(task)
        task.failure_reason_code = FailureReasonCode.NO_AGENT_AVAILABLE.value
        task.failure_detail = (
            f"No roster agent matched for role '{task.agent_role}'. "
            "Create an agent with the required tools/skills or remove the requirement."
        )
        transition_task(
            db=db,
            task=task,
            new_state=TaskState.FAILED,
            actor_type=ActorType.COORDINATOR,
            actor_id="dispatcher",
            reason="No agent available",
        )
        sync_board_status(db, task)
        logger.warning(
            "Task %s failed: no agent available for role '%s'",
            task.id,
            task.agent_role,
        )
        return DispatchResult(
            dispatched=False,
            error=f"no_agent_available for role '{task.agent_role}'",
        )

    @staticmethod
    def _refused_by_blueprint(
        db: Session, run: OrchestrationRun, task: OrchestrationTask, agent_id: int,
    ) -> Optional[DispatchResult]:
        """The step failed and its result when a strict blueprint refuses ``agent_id``; None when it may run.

        Only a check that could not be made lets the step run. The refusal itself is outside that ``try``
        (#2102): an error while recording it must never turn into permission."""
        try:
            from services.blueprint_validator import check_authority

            allowed, violations = check_authority(db, run.workspace_id, agent_id)
        except Exception as e:
            # Non-fatal: a check that can't be made doesn't block dispatch
            logger.warning("Authority check failed (non-fatal): %s", e, exc_info=True)
            return None
        if allowed:
            if violations:
                logger.info("Task %s advisory warnings for agent %s: %s", task.id, agent_id, violations)
            return None
        reasons = "; ".join(violations)
        task.failure_reason_code = "authority_denied"
        task.failure_detail = f"Blueprint violation: {reasons}"
        transition_task(
            db=db,
            task=task,
            new_state=TaskState.FAILED,
            actor_type=ActorType.COORDINATOR,
            actor_id="dispatcher",
            reason="Authority denied by blueprint",
        )
        sync_board_status(db, task)
        logger.warning("Task %s failed authority check for agent %s: %s", task.id, agent_id, violations)
        return DispatchResult(dispatched=False, error=f"authority_denied: {reasons}")

    @staticmethod
    @waits_its_turn  # F267 (night 8): while a step is redone or waits for the owner, no other starts
    @runs_on_the_cards_agent  # F287 (night 8): a step goes to the agent its card was given to
    def _dispatch_single(
        db: Session,
        run: OrchestrationRun,
        task: OrchestrationTask,
        agents: Sequence[Agent],
    ) -> DispatchResult:
        """
        Dispatch a single task: transition to queued, match agent, claim, emit event.

        Extracted from dispatch_next() so both dispatch_next() and dispatch_ready()
        share identical dispatch logic.

        Args:
            db: SQLAlchemy session (caller manages transaction).
            run: The OrchestrationRun.
            task: The task to dispatch (must be PENDING, QUEUED, or RETRYING).
            agents: Candidate roster agents.

        Returns:
            DispatchResult with dispatch outcome.
        """
        run_id = run.id

        # If task is pending, transition to queued first
        if task.state == TaskState.PENDING.value:
            try:
                transition_task(
                    db=db,
                    task=task,
                    new_state=TaskState.QUEUED,
                    actor_type=ActorType.COORDINATOR,
                    actor_id="dispatcher",
                )
            except ConflictError:
                logger.warning("Conflict transitioning task %s to queued", task.id)
                return DispatchResult(
                    dispatched=False,
                    skipped_reason="conflict_on_queue",
                )

        # --- Agent matching ---
        # PRD-164 S2 (Q21): blend in capability-card similarity + live field
        # signal — one embedding call per dispatch, fail-open to lexical-only.
        semantic_signals = AgentMatcher.compute_semantic_signals_sync(
            task=task,
            agents=agents,
            workspace_id=run.workspace_id,
        )
        match_result: Optional[MatchResult] = AgentMatcher.match(
            db=db,
            task=task,
            agents=agents,
            task_spec={
                "agent_role": task.agent_role,
                "required_tools": (
                    task.input_context.get("required_tools", [])
                    if isinstance(task.input_context, dict)
                    else []
                ),
            },
            semantic=semantic_signals,
        )

        if match_result is None:
            return MissionDispatcher._no_agent_fits(db, task, agents, semantic_signals)
        stop_waiting(task)
        db.flush()  # the claim below expires the step, and the app's sessions don't autoflush

        # --- Authority check (blueprint enforcement) ---
        refused = MissionDispatcher._refused_by_blueprint(db, run, task, match_result.agent_id)
        if refused is not None:
            return refused

        # --- Optimistic claim (queued → assigned) ---
        claimed = MissionDispatcher.claim_task(db, task, match_result.agent_id)
        if not claimed:
            return DispatchResult(
                dispatched=False,
                skipped_reason="claim_failed",
            )

        # PRD-164 S2: persist the dispatch decision + reason on the task row
        # (supersedes the plan-time preview) so the approval card / mission
        # views can show WHY this agent ran the task.
        task.input_context = {
            **(task.input_context if isinstance(task.input_context, dict) else {}),
            "agent_match": {
                "agent_id": match_result.agent_id,
                "agent_name": match_result.agent_name,
                "score": match_result.total_score,
                "reason": match_result.reason,
                "is_override": match_result.is_override,
                "decided_at": "dispatch",
            },
        }

        # --- Emit TASK_ASSIGNED event ---
        emit_event(
            db=db,
            run_id=run_id,
            event_type=EventType.TASK_ASSIGNED,
            actor_type=ActorType.COORDINATOR,
            actor_id="dispatcher",
            task_id=task.id,
            payload={
                "agent_id": match_result.agent_id,
                "agent_name": match_result.agent_name,
                "match_score": match_result.total_score,
                "match_reason": match_result.reason,
                "match_is_override": match_result.is_override,
            },
        )

        # --- Create board task for kanban visibility ---
        try:
            create_task_board_task(db, run, task)
        except Exception:
            logger.warning(
                "Failed to create board task for orchestration task %s",
                task.id,
                exc_info=True,
            )

        sync_board_status(db, task)

        logger.info(
            "Dispatched task %s (seq=%d) to agent %s (id=%d, score=%.3f)",
            task.id,
            task.sequence_number,
            match_result.agent_name,
            match_result.agent_id,
            match_result.total_score,
        )

        return DispatchResult(
            dispatched=True,
            task_id=task.id,
            agent_id=match_result.agent_id,
            agent_name=match_result.agent_name,
        )

    @staticmethod
    def _budget_ceiling_usd(run: OrchestrationRun) -> float:
        """PRD-163 S5: the run's DOLLAR budget ceiling, the owner's ``config['cost_ceiling']``;
        0 = unlimited. F285 (night 8): with none set, the plan's token estimate, priced, was the
        ceiling, so #0356, #0383 (twice) and #0400 paused on a budget nobody set ("spent $0.16
        of the $0.14 budget (the plan's 45,000-token estimate)"). The estimate is never a cap."""
        ceiling = (run.config or {}).get("cost_ceiling")
        if isinstance(ceiling, (int, float)) and ceiling > 0:
            return float(ceiling)
        return 0.0

    @staticmethod
    def _budget_pause_detail(run: OrchestrationRun, db: Optional[Session] = None) -> str:
        """F153: what a budget pause tells the owner — the spend the gate
        measured against the ceiling they set, in dollars."""
        spent = MissionDispatcher._cost_used_usd(run, db)
        detail = f"Paused: spent ${spent:,.2f} of the ${MissionDispatcher._budget_ceiling_usd(run):,.2f} budget"
        free = session_tokens(run)
        if free:
            detail += f"; {free:,} tokens ran in Claude Code sessions at no cost"
        return detail + " — raise the budget or resume"

    @staticmethod
    def _cost_used_usd(run: OrchestrationRun, db: Optional[Session] = None) -> float:
        """F153: the run's real spend so far, in dollars. Its API calls count at
        their ``llm_usage`` cost (the reconciler's and verifier's included), and
        any API tokens ``llm_usage`` has not booked at the flat rate (the one
        pricing source, PRD-192 S3). A runtime (Claude Code session) task runs
        on the owner's subscription: its tokens are recorded, never spent."""
        from modules.policy import pricing as _pricing

        booked_cost, booked_tokens = _booked_spend(db, run)
        api_tokens = max(0, (run.tokens_used or 0) - session_tokens(run))
        return booked_cost + _pricing.price_total_tokens_usd(None, None, max(0, api_tokens - booked_tokens))

    @staticmethod
    def _get_budget_status(run: OrchestrationRun, db: Optional[Session] = None,
                           used_usd: Optional[float] = None) -> BudgetStatus:
        """Budget health as a fraction of the DOLLAR ceiling consumed (PRD-163 S5:
        $ ceilings replace the token-estimate pause). HEALTHY when no ceiling is
        set (unlimited).

        PRD-181 S2: the band arithmetic is delegated to the shared
        ``services.budget_ceiling`` helper so missions, board tasks, and playbook
        runs all read the SAME ceiling definition (F060 — no parallel plane). The
        OrchestrationRun-specific ceiling/used accessors stay here.
        """
        from services.budget_ceiling import BudgetBand, budget_status

        band = budget_status(
            ceiling_usd=MissionDispatcher._budget_ceiling_usd(run),
            used_usd=MissionDispatcher._cost_used_usd(run, db) if used_usd is None else used_usd,
        )
        # Map the shared band onto the mission's BudgetStatus enum (same tiers).
        return {
            BudgetBand.HEALTHY: BudgetStatus.HEALTHY,
            BudgetBand.WARNING: BudgetStatus.WARNING,
            BudgetBand.CRITICAL: BudgetStatus.CRITICAL,
            BudgetBand.EXCEEDED: BudgetStatus.EXCEEDED,
        }[band]

    @staticmethod
    def _pre_dispatch_budget_check(
        db: Session,
        run: OrchestrationRun,
        task: OrchestrationTask,
    ) -> str:
        """
        Budget admission gate — check if the run can afford this task.

        Returns:
            'allow' — dispatch the task.
            'defer' — skip this task but continue checking others.
            'block' — stop dispatching entirely, pause the run.
        """
        ceiling_usd = MissionDispatcher._budget_ceiling_usd(run)
        if ceiling_usd <= 0:
            return "allow"

        used_usd = MissionDispatcher._cost_used_usd(run, db)
        status = MissionDispatcher._get_budget_status(run, used_usd=used_usd)
        task_type = getattr(task, "task_type", None) or ""

        # Priority task types that dispatch even at CRITICAL budget
        priority_types = {TaskType.SYNTHESIS.value, TaskType.REVIEW.value}

        if status == BudgetStatus.HEALTHY:
            return "allow"

        if status == BudgetStatus.WARNING:
            logger.warning(
                "Budget WARNING for run %s: $%.2f/$%.2f used — dispatching task %s anyway",
                run.id, used_usd, ceiling_usd, task.id,
            )
            emit_event(
                db=db,
                run_id=run.id,
                event_type=EventType.RUN_BUDGET_WARNING,
                actor_type=ActorType.COORDINATOR,
                actor_id="dispatcher",
                payload={
                    "cost_used_usd": round(used_usd, 4),
                    "cost_ceiling_usd": round(ceiling_usd, 4),
                    "tokens_used": run.tokens_used or 0,
                    "task_id": str(task.id),
                },
            )
            return "allow"

        if status == BudgetStatus.CRITICAL:
            if task_type in priority_types:
                logger.warning(
                    "Budget CRITICAL for run %s — allowing priority task %s (type=%s)",
                    run.id, task.id, task_type,
                )
                return "allow"
            logger.warning(
                "Budget CRITICAL for run %s — deferring non-priority task %s (type=%s)",
                run.id, task.id, task_type,
            )
            return "defer"

        # EXCEEDED
        logger.warning(
            "Budget EXCEEDED for run %s: $%.2f/$%.2f — blocking dispatch",
            run.id, used_usd, ceiling_usd,
        )
        return "block"

    @staticmethod
    @one_step_at_a_time  # F267 (7b): a mission that checks each step runs one at a time
    def dispatch_ready(
        db: Session,
        run: OrchestrationRun,
        agents: Sequence[Agent],
    ) -> List[DispatchResult]:
        """
        Dispatch up to (max_concurrent - active_count) ready tasks.

        Parallel dispatch: finds all ready tasks (dependencies met), dispatches
        up to the available slot count. Each task gets its own agent via
        AgentMatcher.

        Args:
            db: SQLAlchemy session (caller manages transaction).
            run: The OrchestrationRun to dispatch for.
            agents: Candidate roster agents for the workspace.

        Returns:
            List of DispatchResult — one per dispatch attempt.
        """
        run_id = run.id
        max_concurrent = run.max_concurrent or 1

        # --- Calculate available slots ---
        active_count = MissionDispatcher.count_active_tasks(db, run_id)
        available_slots = max_concurrent - active_count

        if available_slots <= 0:
            return [
                DispatchResult(
                    dispatched=False,
                    skipped_reason="max_concurrent_reached",
                )
            ]

        # --- Find already-queued or retrying tasks ---
        actionable = (
            db.query(OrchestrationTask)
            .filter(
                and_(
                    OrchestrationTask.run_id == run_id,
                    OrchestrationTask.state.in_([
                        TaskState.QUEUED.value,
                        TaskState.RETRYING.value,
                    ]),
                )
            )
            .order_by(OrchestrationTask.sequence_number)
            .all()
        )

        # --- Find ready tasks (pending with all deps met) ---
        ready_tasks = DependencyResolver.get_ready_tasks(db, run_id)

        # Combine: actionable first, then ready (deduplicated)
        seen_ids = set()
        candidates: List[OrchestrationTask] = []
        for task in actionable:
            if task.id not in seen_ids:
                seen_ids.add(task.id)
                candidates.append(task)
        for task in ready_tasks:
            if task.id not in seen_ids:
                seen_ids.add(task.id)
                candidates.append(task)

        # PRD-229 US-005/RVW-6 HOLD: a task parked awaiting a human answer carries
        # PENDING_KEY in input_context — it is NOT ready work. Hold it OUT of
        # dispatch (never re-dispatch a parked task) without failing it or counting
        # it as a stall; it re-enters only after the answer clears the marker (the
        # resume bridge). The ladder stays vertical — this is a scheduling skip, not
        # lateral messaging.
        from services.clarification_ladder import pending_ask_id

        held_count = sum(1 for t in candidates if pending_ask_id(t) is not None)
        if held_count:
            candidates = [t for t in candidates if pending_ask_id(t) is None]
            logger.info(
                "dispatch_ready(run=%s): holding %d task(s) parked awaiting a human answer",
                run_id, held_count,
            )

        candidates = with_their_own_agent(run, candidates, agents)  # PRD-320
        if not candidates:
            return [
                DispatchResult(
                    dispatched=False,
                    skipped_reason="no_ready_tasks",
                )
            ]

        # --- Dispatch up to available_slots with budget gate ---
        results: List[DispatchResult] = []
        dispatched_count = 0
        for task in candidates:
            if dispatched_count >= available_slots:
                break

            # Budget admission gate
            budget_decision = MissionDispatcher._pre_dispatch_budget_check(
                db, run, task,
            )

            if budget_decision == "block":
                # Pause the run and stop dispatching
                emit_event(
                    db=db,
                    run_id=run_id,
                    event_type=EventType.RUN_BUDGET_EXCEEDED,
                    actor_type=ActorType.COORDINATOR,
                    actor_id="dispatcher",
                    payload={
                        "tokens_used": run.tokens_used or 0,
                        "token_budget_estimate": run.token_budget_estimate,
                        "blocked_task_id": str(task.id),
                    },
                )
                transition_run(
                    db=db,
                    run=run,
                    new_state=RunState.PAUSED,
                    actor_type=ActorType.COORDINATOR,
                    actor_id="dispatcher",
                    reason="Budget exceeded — mission paused",
                    stop_reason=StopReason.BUDGET_EXHAUSTED.value,
                    stop_detail=MissionDispatcher._budget_pause_detail(run, db),
                )
                results.append(DispatchResult(
                    dispatched=False,
                    task_id=task.id,
                    skipped_reason="budget_exceeded",
                ))
                break

            if budget_decision == "defer":
                results.append(DispatchResult(
                    dispatched=False,
                    task_id=task.id,
                    skipped_reason="budget_critical_deferred",
                ))
                continue

            # budget_decision == "allow"
            result = MissionDispatcher._dispatch_single(db, run, task, agents)
            results.append(result)
            if result.dispatched:
                dispatched_count += 1
            elif (task.state, task.failure_reason_code) == (TaskState.FAILED.value, FailureReasonCode.NO_AGENT_AVAILABLE.value):
                break  # #2102: this ends the mission when it is reconciled, so nothing more starts

        # If every candidate was deferred (budget critical, none dispatched),
        # pause the run so the user can resume with extended budget.
        all_deferred = (
            dispatched_count == 0
            and len(results) > 0
            and all(r.skipped_reason == "budget_critical_deferred" for r in results)
        )
        if all_deferred:
            logger.warning(
                "All %d candidates deferred for run %s — pausing (budget critical stall)",
                len(results), run_id,
            )
            emit_event(
                db=db,
                run_id=run_id,
                event_type=EventType.RUN_BUDGET_EXCEEDED,
                actor_type=ActorType.COORDINATOR,
                actor_id="dispatcher",
                payload={
                    "tokens_used": run.tokens_used or 0,
                    "token_budget_estimate": run.token_budget_estimate,
                    "reason": "all_tasks_deferred_budget_critical",
                },
            )
            transition_run(
                db=db,
                run=run,
                new_state=RunState.PAUSED,
                actor_type=ActorType.COORDINATOR,
                actor_id="dispatcher",
                reason="Budget critical — all remaining tasks deferred, mission paused",
                stop_reason=StopReason.BUDGET_EXHAUSTED.value,
                stop_detail=MissionDispatcher._budget_pause_detail(run, db),
            )

        logger.info(
            "dispatch_ready(run=%s): %d candidates, %d slots, %d dispatched",
            run_id,
            len(candidates),
            available_slots,
            dispatched_count,
        )

        return results if results else [
            DispatchResult(dispatched=False, skipped_reason="no_ready_tasks")
        ]

    @staticmethod
    @runs_again_after_a_redo  # F286 (night 8): a run built from a step sent back meanwhile runs again
    @pauses_when_credit_runs_out  # F247: a step stopped by the credit pauses its mission, attempt unspent
    @a_mission_steps_answer_is_on_brand  # brand kit at generation (night 9b): the kit's sign-off, banned words said
    def record_task_completion(
        db: Session,
        task: OrchestrationTask,
        result: Dict[str, Any],
    ) -> None:
        """
        Record the output from execute_with_prompt() on a task.

        Called by the CoordinatorService after async execution completes.
        Transitions the task from RUNNING → COMPLETED and records output + tokens.

        Args:
            db: SQLAlchemy session (caller manages transaction).
            task: The OrchestrationTask that completed.
            result: The dict returned by execute_with_prompt().
        """
        status = result.get("status", "error")

        if status == "success":
            # PRD-229 (P229-RVW-6): a task that parked itself mid-run to await a
            # human answer (platform_ask_orchestrator escalation) must NOT be
            # finalized here. The normal success path below FULL-REPLACES
            # output_metadata (wiping the clarification_draft) and transitions the
            # task to COMPLETED — which would ORPHAN the durable human ask and
            # DESTROY Gerard's baked draft-on-park (the finding's reachable harm).
            # Instead: MERGE the execution metadata (keep DRAFT_KEY intact,
            # rebuild-don't-mutate) and HOLD the task QUEUED — re-dispatchable, but
            # skipped by dispatch_ready's PENDING_KEY hold — so the human answer can
            # later resume it. This closes the clobber/complete reachability only;
            # the answer→resume BRIDGE (apply_answered_clarification on 225's answer
            # path) + the resume re-dispatch are US-005's (Gerard-authorized) — not
            # wired blind here (US-003 AC5 flagged the dispatch-loop interactions).
            from services.clarification_ladder import pending_ask_id

            held_ask_id = pending_ask_id(task)
            if held_ask_id is not None:
                exec_meta = result.get("execution", {}) or {}
                task.output_metadata = {
                    **(task.output_metadata or {}),  # preserve clarification_draft
                    "model": exec_meta.get("model"),
                    "provider": exec_meta.get("provider"),
                    "execution_time": exec_meta.get("time"),
                    "attempt": exec_meta.get("attempt"),
                    "tool_iterations": exec_meta.get("tool_iterations"),
                }
                task.tokens_used = (task.tokens_used or 0) + exec_meta.get("tokens_used", 0)
                transition_task(
                    db=db,
                    task=task,
                    new_state=TaskState.QUEUED,
                    actor_type=ActorType.AGENT,
                    actor_id=str(task.assigned_agent_id or "unknown"),
                    reason=f"Parked awaiting human answer (ask #{held_ask_id}) — held, draft preserved",
                )
                logger.info(
                    "Task %s parked awaiting human answer (ask #%s) — held QUEUED, draft preserved",
                    task.id, held_ask_id,
                )
                sync_board_status(db, task)
                return

            # Store output
            task.output = result.get("result", "")
            task.output_metadata = {
                "model": result.get("execution", {}).get("model"),
                "provider": result.get("execution", {}).get("provider"),
                "execution_time": result.get("execution", {}).get("time"),
                "attempt": result.get("execution", {}).get("attempt"),
                "tool_iterations": result.get("execution", {}).get("tool_iterations"),
            }

            # Token tracking (PRD-82A Section 9)
            tokens = result.get("execution", {}).get("tokens_used", 0)
            task.tokens_used = (task.tokens_used or 0) + tokens

            transition_task(
                db=db,
                task=task,
                new_state=TaskState.COMPLETED,
                actor_type=ActorType.AGENT,
                actor_id=str(task.assigned_agent_id),
            )

            logger.info(
                "Task %s completed: %d tokens used",
                task.id,
                tokens,
            )
        else:
            # Agent error — retry if attempts remain, else fail permanently
            error_msg = result.get("error", "Unknown error")
            max_retries = task.max_retries or Config.COORDINATOR_MAX_TASK_RETRIES
            current_attempt = (task.attempt_number or 0) + 1
            task.attempt_number = current_attempt

            # A session ticket that outran the wait is NOT a failed attempt: the
            # Claude Code session is still working and its result still lands on
            # the board. Re-queuing it launches a SECOND session on the same work
            # beside the first (night 1, finding 21). Fail the mission task once,
            # naming the ticket, and never spawn a duplicate.
            if result.get("timed_out") and result.get("still_running"):
                task.failure_reason_code = FailureReasonCode.AGENT_ERROR.value
                task.failure_detail = error_msg[:2000]
                transition_task(
                    db=db,
                    task=task,
                    new_state=TaskState.FAILED,
                    actor_type=ActorType.AGENT,
                    actor_id=str(task.assigned_agent_id),
                    reason=f"Session still running past the wait; not retried: {error_msg[:200]}",
                )
                logger.warning(
                    "Task %s: session ticket still running past the wait — failed without a "
                    "retry so no second session is spawned: %s", task.id, error_msg[:200],
                )
                # F094: the step's card stays the session's; it says the mission stopped waiting.
                note_open_step_cards(db, orchestration_task_id=task.id,
                                     note_for=stopped_waiting_note(result.get("waited_s")))
            elif current_attempt < max_retries:
                # Re-queue for retry
                task.assigned_agent_id = None
                task.failure_detail = error_msg[:2000]
                transition_task(
                    db=db,
                    task=task,
                    new_state=TaskState.QUEUED,
                    actor_type=ActorType.AGENT,
                    actor_id=str(task.assigned_agent_id or "unknown"),
                    reason=f"Agent error, retrying (attempt {current_attempt}/{max_retries}): {error_msg[:200]}",
                )
                logger.warning(
                    "Task %s agent error → re-queued (attempt %d/%d): %s",
                    task.id, current_attempt, max_retries, error_msg[:200],
                )
            else:
                # Retries exhausted
                task.failure_reason_code = FailureReasonCode.AGENT_ERROR.value
                task.failure_detail = error_msg[:2000]
                transition_task(
                    db=db,
                    task=task,
                    new_state=TaskState.FAILED,
                    actor_type=ActorType.AGENT,
                    actor_id=str(task.assigned_agent_id),
                    reason=f"Agent error after {current_attempt} attempts: {error_msg[:200]}",
                )
                logger.warning(
                    "Task %s failed after %d attempts: %s",
                    task.id, current_attempt, error_msg[:200],
                )

        sync_board_status(db, task)

    @staticmethod
    def record_task_running(
        db: Session,
        task: OrchestrationTask,
    ) -> None:
        """
        Transition task from ASSIGNED → RUNNING when execute_with_prompt() is called.

        Args:
            db: SQLAlchemy session (caller manages transaction).
            task: The OrchestrationTask being executed.
        """
        transition_task(
            db=db,
            task=task,
            new_state=TaskState.RUNNING,
            actor_type=ActorType.COORDINATOR,
            actor_id="dispatcher",
        )
        sync_board_status(db, task)

    @staticmethod
    @a_steps_prompt_carries_the_brand_rules  # brand kit at generation (night 9b): the brand's rules
    @a_steps_prompt_carries_its_lessons  # F249/F269 (7b): the agent's lessons; the answer goes on the card
    @with_its_inputs  # F248: the last step's whole results, and the documents it names
    @a_steps_prompt_carries_the_owners_note  # F291: the owner's note on the plan, after the goal
    def build_task_prompt(
        task: OrchestrationTask,
        goal: Optional[str] = None,
    ) -> str:
        """
        Build the user prompt for execute_with_prompt() from task data.

        Includes task title, description, and input context (the PRD-164 S4
        dispatch digest, retry feedback, field instructions). F142 (d1): and
        the mission's goal, in the owner's words (capped), so the agent keeps
        to the names, limits and figures it gives: the planner's task text
        alone turned "20-minute visits" into two hours.

        Upstream dependency outputs are NOT stuffed here (Q22): they arrive
        as the token-budgeted ``field_digest`` block that _prepare_task pins
        via _attach_field_digest, with platform_field_query for the rest.

        PRD-127: Attachments are no longer injected here — they're passed
        as attachment_ids to execute_with_prompt() → build_context().
        """
        parts = [f"# Task: {task.title}"]

        if task.description:
            parts.append(f"\n{task.description}")

        # Include input context (dispatch digest, retry feedback, etc.)
        if isinstance(task.input_context, dict):
            # Check if this is a revision retry (has previous output)
            previous_output = task.input_context.get("previous_output")
            verification_feedback = task.input_context.get("verification_feedback")

            if previous_output and verification_feedback:
                # REVISION MODE: Give the LLM its own output back with
                # targeted feedback. Much cheaper than a full rewrite.
                failures = verification_feedback.get("failures", [])
                reasoning = verification_feedback.get("reasoning", "Unknown")
                attempt = verification_feedback.get("attempt", "?")

                parts = [
                    f"# Revision Request: {task.title}",
                    f"\nYour previous output (attempt {attempt}) needs revision. "
                    f"Do NOT rewrite from scratch — revise the content below to address the feedback.",
                    f"\n## Issues to Fix\n{reasoning}",
                ]
                if failures:
                    parts.append(
                        "Failed checks: " + ", ".join(failures)
                    )
                parts.append(
                    f"\n## Your Previous Output (revise this)\n\n{previous_output}"
                )
            else:
                # FIRST ATTEMPT: Standard prompt construction
                retry_feedback = task.input_context.get("retry_feedback")
                if retry_feedback:
                    parts.append(
                        f"\n## Feedback from Previous Attempt\n"
                        f"Your previous output was rejected. Here is the feedback:\n"
                        f"{retry_feedback}"
                    )

                verification_criteria = task.input_context.get("verification_criteria_hint")
                if verification_criteria:
                    parts.append(
                        f"\n## Quality Requirements\n{verification_criteria}"
                    )

            # PRD-166 S3: pinned field digest — accumulated knowledge relevant to
            # this task, surfaced up front so the agent doesn't have to query for it.
            field_digest = task.input_context.get("field_digest") if isinstance(task.input_context, dict) else None
            if field_digest:
                parts.append(f"\n{field_digest}")

            # PRD-108: Tell agents about the shared field
            field_id = task.input_context.get("field_id") if isinstance(task.input_context, dict) else None
            if field_id:
                parts.append(
                    "\n## Shared Mission Field\n"
                    "You have access to a shared semantic field where all mission agents "
                    "store and retrieve knowledge. Use these tools:\n"
                    "- **platform_field_query**: Search for what other agents have found "
                    "(e.g. research findings, analysis results). Query BEFORE starting work "
                    "to see what's already known.\n"
                    "- **platform_field_inject**: Share your key findings, conclusions, or "
                    "intermediate results so other agents can discover them.\n"
                    "The field ranks results by relevance — important, frequently-accessed "
                    "findings surface first. Stale information fades naturally."
                )

            # PRD-229: a re-run after a parked clarification injects the human's
            # answer + the preserved draft, so the agent continues from where it
            # stopped rather than restarting blind. Present only when the ask was
            # answered (apply_answered_clarification bridged it into input_context).
            try:
                from services.clarification_ladder import render_resume_block
                resume_block = render_resume_block(task)
                if resume_block:
                    parts.append(resume_block)
            except Exception:  # noqa: BLE001 — a resume-render fault never breaks dispatch
                pass

        # PRD-127: Attachments are now handled via attachment_ids → build_context()
        # Not injected directly into prompt anymore.

        goal = (goal or "").strip()
        if goal:
            if len(goal) > MISSION_GOAL_PROMPT_CHARS:
                goal = goal[:MISSION_GOAL_PROMPT_CHARS].rstrip() + " …"
            parts.append(
                "\n## The mission's goal\n"
                "This task is part of a mission. The owner's goal, in their words: keep to "
                "any names, limits and figures it gives.\n\n" + goal
            )

        # Inject required output format from verification_criteria
        vc = task.verification_criteria if hasattr(task, 'verification_criteria') else None
        if isinstance(vc, list):
            section_checks = [
                c for c in vc
                if c.get("type") == "required_sections" and isinstance(c.get("value"), list)
            ]
            if section_checks:
                sections = section_checks[0]["value"]
                parts.append(
                    "\n## Required Output Format\n"
                    "Your response MUST include these markdown sections:\n"
                    + "\n".join(f"- {s}" for s in sections)
                    + "\n\nWrite comprehensive, detailed content under each section."
                )

        return "\n".join(parts)
