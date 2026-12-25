"""
Orchestration Enums — PRD-82A Sequential Mission Coordinator
=============================================================

Canonical StrEnums, state mappings, transition dicts, and terminal frozensets
for the orchestration subsystem.

Source: PRD-82A Sections 4.1-4.3, 8; PRD-101 Section 3.2, 3.10, 6.2
"""

from enum import Enum


# ---------------------------------------------------------------------------
# StateType — coarse-grained categories the coordinator switches on
# ---------------------------------------------------------------------------

class StateType(str, Enum):
    INITIAL = "initial"
    ACTIVE = "active"
    BLOCKED = "blocked"
    TERMINAL = "terminal"


# ---------------------------------------------------------------------------
# RunState — top-level mission states (10 values, PRD-82A Section 4.1)
# ---------------------------------------------------------------------------

class RunState(str, Enum):
    PENDING = "pending"
    PLANNING = "planning"
    AWAITING_APPROVAL = "awaiting_approval"
    RUNNING = "running"
    PAUSED = "paused"
    REPLANNING = "replanning"
    VERIFYING = "verifying"
    AWAITING_HUMAN = "awaiting_human"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


# ---------------------------------------------------------------------------
# TaskState — per-task states (11 values, PRD-82A Section 4.1)
# CRITICAL: `completed` is NOT terminal — only verified/failed/skipped are.
# ---------------------------------------------------------------------------

class TaskState(str, Enum):
    PENDING = "pending"
    QUEUED = "queued"
    ASSIGNED = "assigned"
    RUNNING = "running"
    COMPLETED = "completed"
    VERIFYING = "verifying"
    VERIFIED = "verified"
    FAILED = "failed"
    SKIPPED = "skipped"
    STALLED = "stalled"
    RETRYING = "retrying"


# Canonical "busy" derivation: an agent is busy when it holds an ASSIGNED or
# RUNNING orchestration task. Single source of truth shared by the dispatcher's
# matcher (``agent_matcher._get_busy_agent_ids``) and the fleet read-model
# (PRD-228 ``services/fleet_state``) so "busy" has exactly one definition.
BUSY_TASK_STATES: tuple[str, ...] = (TaskState.ASSIGNED.value, TaskState.RUNNING.value)


# ---------------------------------------------------------------------------
# EventType — typed events for orchestration_events (30+ values)
# Source: PRD-101 Section 6.2
# ---------------------------------------------------------------------------

class EventType(str, Enum):
    # Run lifecycle
    RUN_CREATED = "run_created"
    RUN_PLANNING_STARTED = "run_planning_started"
    RUN_PLAN_READY = "run_plan_ready"
    RUN_PLAN_EDITED = "run_plan_edited"  # PRD-163 S4/Q57: approval-time task/agent edit (audit)
    RUN_APPROVED = "run_approved"
    RUN_AUTO_APPROVED = "run_auto_approved"  # PRD-163 S3: policy auto-approval (distinct audit)
    RUN_REJECTED = "run_rejected"
    RUN_STARTED = "run_started"
    RUN_WAITING = "run_waiting"  # F170: its steps wait behind another mission's Claude Code step
    RUN_PAUSED = "run_paused"
    RUN_RESUMED = "run_resumed"
    RUN_REPLANNING = "run_replanning"
    RUN_REPLANNED = "run_replanned"
    RUN_BUDGET_WARNING = "run_budget_warning"
    RUN_BUDGET_EXCEEDED = "run_budget_exceeded"
    RUN_BUDGET_INCREASED = "run_budget_increased"
    RUN_FIELD_CONTEXT_DROPPED = "run_field_context_dropped"  # PRD-166 S3: field digest dropped for budget
    RUN_COMPLETED = "run_completed"
    RUN_FAILED = "run_failed"
    RUN_CANCELLED = "run_cancelled"
    RUN_VERIFYING = "run_verifying"
    RUN_AWAITING_HUMAN = "run_awaiting_human"

    # Task lifecycle
    TASK_CREATED = "task_created"
    TASK_QUEUED = "task_queued"
    TASK_ASSIGNED = "task_assigned"
    TASK_STARTED = "task_started"
    TASK_CONTINUING = "task_continuing"
    TASK_RESUMED = "task_resumed"
    TASK_OUTPUT_SUBMITTED = "task_output_submitted"
    TASK_VERIFICATION_STARTED = "task_verification_started"
    TASK_VERIFICATION_PASSED = "task_verification_passed"
    TASK_VERIFICATION_FAILED = "task_verification_failed"
    TASK_VERIFICATION_COMPLETED = "task_verification_completed"
    TASK_HUMAN_REVIEW_REQUESTED = "task_human_review_requested"
    TASK_HUMAN_APPROVED = "task_human_approved"
    TASK_HUMAN_REJECTED = "task_human_rejected"
    TASK_RETRYING = "task_retrying"
    TASK_CRASHED = "task_crashed"
    TASK_FAILED = "task_failed"
    TASK_SKIPPED = "task_skipped"
    TASK_CANCELLED = "task_cancelled"
    TASK_STALLED = "task_stalled"

    # System
    STALL_DETECTED = "stall_detected"
    # PRD-164 S4: joiner verdict from the run-level progress ledger
    # (replan-or-halt on a mission looping without forward progress).
    RUN_STALL_LEDGER = "run_stall_ledger"
    MODEL_FALLBACK = "model_fallback"
    COST_SNAPSHOT = "cost_snapshot"
    BUDGET_WARNING = "budget_warning"

    # Cross-task consistency (PRD-82B US-006)
    CONSISTENCY_CHECKED = "consistency_checked"

    # Archival (PRD-82B US-009)
    RUN_ARCHIVED = "run_archived"

    # Permission (PRD-123 Pattern #5)
    PERMISSION_DENIED = "permission_denied"

    # Mid-run clarifications (PRD-229 — ask_orchestrator ladder). Recorded on the
    # run event trail; ANSWERED counts against CLARIFICATION_BUDGET, ESCALATED
    # (cannot_answer / governance) does not. Stored in the String(50) event_type
    # column — no migration.
    CLARIFICATION_ANSWERED = "clarification_answered"
    CLARIFICATION_ESCALATED = "clarification_escalated"


# ---------------------------------------------------------------------------
# ActorType — who triggered an orchestration event
# ---------------------------------------------------------------------------

class ActorType(str, Enum):
    SYSTEM = "system"
    COORDINATOR = "coordinator"
    AGENT = "agent"
    VERIFIER = "verifier"
    HUMAN = "human"
    SCHEDULER = "scheduler"
    RECONCILER = "reconciler"


# ---------------------------------------------------------------------------
# TaskType — classification of orchestration task work
# ---------------------------------------------------------------------------

class TaskType(str, Enum):
    LLM_GENERATION = "llm_generation"
    TOOL_EXECUTION = "tool_execution"
    ANALYSIS = "analysis"
    SYNTHESIS = "synthesis"
    REVIEW = "review"


# ---------------------------------------------------------------------------
# ComplexityTier — task complexity classification (PRD-82C)
# ---------------------------------------------------------------------------

class ComplexityTier(str, Enum):
    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"


# ---------------------------------------------------------------------------
# BudgetStatus — mission budget health indicator (PRD-82C)
# ---------------------------------------------------------------------------

class BudgetStatus(str, Enum):
    HEALTHY = "healthy"
    WARNING = "warning"
    CRITICAL = "critical"
    EXCEEDED = "exceeded"


# ---------------------------------------------------------------------------
# StopReason — why a mission stopped (PRD-123 Pattern #6)
# ---------------------------------------------------------------------------

class StopReason(str, Enum):
    COMPLETED = "completed"                    # All tasks verified successfully
    BUDGET_EXHAUSTED = "budget_exhausted"      # tokens_used >= token_budget_estimate
    MAX_RETRIES_EXCEEDED = "max_retries"       # Task hit retry limit, no recovery
    TIMEOUT = "timeout"                        # Wall-clock deadline exceeded
    HUMAN_CANCELLED = "human_cancelled"        # User cancelled via API/UI
    COORDINATOR_ERROR = "coordinator_error"    # Internal coordinator failure
    NO_CAPABLE_AGENT = "no_capable_agent"      # No agent matched task requirements
    DEPENDENCY_FAILED = "dependency_failed"    # Upstream task failed, downstream can't run
    STALLED = "stalled"                        # PRD-164 S4: joiner halt — loop without progress, replans exhausted
    OUT_OF_CREDIT = "out_of_credit"            # F247: paused (never failed) when the AI credit ran out; Resume carries on
    SPENDING_LIMIT = "spending_limit"          # PRD-307: paused at the workspace's spending limit; it resumes by itself
    SPENDING_LIMIT_ASKS = "spending_limit_asks"  # PRD-307: the limit stopped a step a person must restart: Resume


# ---------------------------------------------------------------------------
# TriggerRule — when a task's dependencies are considered met
# ---------------------------------------------------------------------------

class TriggerRule(str, Enum):
    ALL_SUCCESS = "all_success"
    ANY_SUCCESS = "any_success"
    ALL_COMPLETE = "all_complete"


# ---------------------------------------------------------------------------
# FailureReasonCode — structured failure classification (PRD-82A Section 8)
# ---------------------------------------------------------------------------

class FailureReasonCode(str, Enum):
    AGENT_ERROR = "agent_error"
    AGENT_TIMEOUT = "agent_timeout"
    VERIFICATION_FAIL = "verification_fail"
    VERIFICATION_REJECT = "verification_reject"
    NO_AGENT_AVAILABLE = "no_agent_available"
    DEPENDENCY_FAILED = "dependency_failed"
    CANCELLED = "cancelled"
    MAX_RETRIES_EXHAUSTED = "max_retries_exhausted"


# ===========================================================================
# State → StateType mappings
# ===========================================================================

RUN_STATE_TYPE: dict[RunState, StateType] = {
    RunState.PENDING: StateType.INITIAL,
    RunState.PLANNING: StateType.ACTIVE,
    RunState.AWAITING_APPROVAL: StateType.BLOCKED,
    RunState.RUNNING: StateType.ACTIVE,
    RunState.PAUSED: StateType.BLOCKED,
    RunState.REPLANNING: StateType.ACTIVE,
    RunState.VERIFYING: StateType.ACTIVE,
    RunState.AWAITING_HUMAN: StateType.BLOCKED,
    RunState.COMPLETED: StateType.TERMINAL,
    RunState.FAILED: StateType.TERMINAL,
    RunState.CANCELLED: StateType.TERMINAL,
}

TASK_STATE_TYPE: dict[TaskState, StateType] = {
    TaskState.PENDING: StateType.INITIAL,
    TaskState.QUEUED: StateType.ACTIVE,
    TaskState.ASSIGNED: StateType.ACTIVE,
    TaskState.RUNNING: StateType.ACTIVE,
    TaskState.COMPLETED: StateType.ACTIVE,      # NOT terminal — awaiting verification
    TaskState.VERIFYING: StateType.ACTIVE,
    TaskState.VERIFIED: StateType.BLOCKED,     # done, but human can reject → RETRYING
    TaskState.FAILED: StateType.TERMINAL,
    TaskState.SKIPPED: StateType.TERMINAL,
    TaskState.STALLED: StateType.ACTIVE,
    TaskState.RETRYING: StateType.ACTIVE,
}


# ===========================================================================
# Terminal state frozensets
# ===========================================================================

TERMINAL_RUN_STATES: frozenset[RunState] = frozenset(
    s for s, t in RUN_STATE_TYPE.items() if t == StateType.TERMINAL
)

TERMINAL_TASK_STATES: frozenset[TaskState] = frozenset(
    s for s, t in TASK_STATE_TYPE.items() if t == StateType.TERMINAL
)

# Tasks that count as "done" for dependency resolution and mission completion.
# VERIFIED is not TERMINAL (human can reject it back to RETRYING), but it IS
# a success state for downstream dependency satisfaction.
DONE_TASK_STATES: frozenset[TaskState] = frozenset(
    {TaskState.VERIFIED, TaskState.FAILED, TaskState.SKIPPED}
)


# ===========================================================================
# Allowed state transitions (PRD-82A Section 4.2)
# ===========================================================================

ALLOWED_TASK_TRANSITIONS: dict[TaskState, frozenset[TaskState]] = {
    TaskState.PENDING: frozenset({TaskState.QUEUED, TaskState.SKIPPED}),
    # FAILED (#2102): no agent fits the step, or a strict blueprint refuses the one that does. PENDING: F286, below
    TaskState.QUEUED: frozenset({TaskState.ASSIGNED, TaskState.SKIPPED, TaskState.PENDING, TaskState.FAILED}),
    TaskState.ASSIGNED: frozenset({TaskState.RUNNING, TaskState.STALLED, TaskState.SKIPPED}),
    TaskState.RUNNING: frozenset({TaskState.COMPLETED, TaskState.STALLED, TaskState.FAILED, TaskState.SKIPPED, TaskState.QUEUED}),
    # F286 (night 8): a step built from one the owner sent back waits for that redo, then runs
    # again (modules/coordination/redo_dependents), from QUEUED, COMPLETED, VERIFYING, VERIFIED or RETRYING
    TaskState.COMPLETED: frozenset({TaskState.VERIFYING, TaskState.SKIPPED, TaskState.PENDING}),
    # PRD-307: a check the spending limit refused gave no verdict; the step waits to be checked again
    TaskState.VERIFYING: frozenset({TaskState.VERIFIED, TaskState.RETRYING, TaskState.FAILED, TaskState.SKIPPED,
                                    TaskState.PENDING, TaskState.COMPLETED}),
    TaskState.VERIFIED: frozenset({TaskState.RETRYING, TaskState.PENDING}),  # human rejection re-queues for retry
    # skip during replan; F247: a retried mission's failed step waits to run again
    TaskState.FAILED: frozenset({TaskState.SKIPPED, TaskState.PENDING}),
    # F268: a retried mission's step skipped for a failed one waits to run again
    TaskState.SKIPPED: frozenset({TaskState.PENDING}),
    # FAILED: a step that stalled with its attempts spent
    TaskState.STALLED: frozenset({TaskState.QUEUED, TaskState.ASSIGNED, TaskState.SKIPPED, TaskState.FAILED}),
    TaskState.RETRYING: frozenset({TaskState.ASSIGNED, TaskState.SKIPPED, TaskState.PENDING, TaskState.FAILED}),  # as QUEUED
}

ALLOWED_RUN_TRANSITIONS: dict[RunState, frozenset[RunState]] = {
    RunState.PENDING: frozenset({RunState.PLANNING, RunState.CANCELLED}),
    RunState.PLANNING: frozenset({RunState.AWAITING_APPROVAL, RunState.RUNNING, RunState.FAILED, RunState.CANCELLED}),
    RunState.AWAITING_APPROVAL: frozenset({RunState.RUNNING, RunState.FAILED, RunState.CANCELLED}),
    # PRD-299 Wave 2: a plan a server key changes or has replanned waits for a person's approval again
    RunState.RUNNING: frozenset({RunState.PAUSED, RunState.REPLANNING, RunState.VERIFYING, RunState.FAILED, RunState.CANCELLED,
                                 RunState.AWAITING_APPROVAL}),
    RunState.PAUSED: frozenset({RunState.RUNNING, RunState.CANCELLED, RunState.AWAITING_APPROVAL}),
    RunState.REPLANNING: frozenset({RunState.RUNNING, RunState.FAILED}),
    # F284 (night 8): a step the owner sends back opens a mission that finished (or stopped while
    # verifying) again, and it runs (services/mission_reopen); a cancelled one never does
    RunState.VERIFYING: frozenset({RunState.COMPLETED, RunState.AWAITING_HUMAN, RunState.FAILED, RunState.CANCELLED,
                                   RunState.RUNNING}),
    RunState.AWAITING_HUMAN: frozenset({RunState.COMPLETED, RunState.RUNNING, RunState.CANCELLED}),
    RunState.COMPLETED: frozenset({RunState.RUNNING}),
    # replannable (PRD-82B US-005); F247: a retry pauses it, and Resume runs it again
    RunState.FAILED: frozenset({RunState.REPLANNING, RunState.PAUSED}),
    RunState.CANCELLED: frozenset(),   # terminal
}


# ===========================================================================
# Board status mapping (PRD-82A Section 4.3)
# Maps TaskState → board_tasks.status string for kanban visibility.
# CRITICAL: completed → in_review (NOT done). Only verified → done.
# ===========================================================================

BOARD_STATUS_MAP: dict[TaskState, str] = {
    TaskState.PENDING: "backlog",
    TaskState.QUEUED: "todo",
    TaskState.ASSIGNED: "in_progress",
    TaskState.RUNNING: "in_progress",
    TaskState.COMPLETED: "in_review",
    TaskState.VERIFYING: "in_review",
    TaskState.VERIFIED: "done",
    TaskState.FAILED: "blocked",
    TaskState.STALLED: "blocked",
    TaskState.RETRYING: "in_progress",
    TaskState.SKIPPED: "cancelled",
}
