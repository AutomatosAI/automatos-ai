"""Board task ActionDefinitions (create, list, get, assign, update status, summary)."""

from typing import Any, Dict

from .action_registry import ActionDefinition, ActionRegistry
from .agent_refs import agent_id_property
from .send_backs import REBRIEF_WAITS


def _board_statuses() -> list:
    """The board's real status vocabulary, from the HTTP path's single source of
    truth (api.board_tasks.VALID_STATUSES). PRD-227 gave the agent HANDLER parity
    with it, but these SCHEMAS still listed five of seven: 'blocked' and 'failed'
    were invisible to the model, so "close all the blocked tickets" could not even
    list them (2026-09-02). Sorted for a stable schema; the fallback is the same
    set spelled out, so a registry build never depends on the API module importing."""
    try:
        from api.board_tasks import VALID_STATUSES
        return sorted(VALID_STATUSES)
    except Exception:  # pragma: no cover — import-order safety only
        return ["assigned", "blocked", "done", "failed", "in_progress", "inbox", "review"]


def register_board_task_actions(registry: ActionRegistry) -> None:
    """Register board task actions (PRD-72), one tool each, in this order. Each
    ActionDefinition is built inside registry.register(...), where
    scripts/check_hierarchy_gate.py reads it."""
    _register_create_task(registry)
    _register_list_tasks(registry)
    _register_board_snapshot(registry)
    _register_board_summary(registry)
    _register_get_task(registry)
    _register_wait_for_task(registry)
    _register_assign_task(registry)
    _register_update_task(registry)
    _register_update_task_status(registry)


def _review_mode(default_note: str) -> dict:
    """PRD-252 R3 (D7): no 'llm' until a model reviewer exists. It had none and
    behaved exactly as 'human', while this told Auto a model would review it."""
    return {
        "type": "string",
        "enum": ["human", "auto"],
        "description": (
            "Who signs the work off: 'human' parks the finished ticket in Review until a "
            f"person approves it; 'auto'{default_note} closes it Done."
        ),
    }


def _ticket_ref(what: str) -> dict:
    """PRD-252 R4: a ticket by its number as the board shows it; its id still works."""
    return {"type": "string",
            "description": f"{what}: its number as the board shows it, e.g. #0042 (a mission step: #0051.3)."}


def _register_create_task(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_create_task",
        description=(
            "Create a new task on the board. Use this to raise work items for yourself "
            "or another agent. Tasks appear in the Inbox and agents pick them up on their "
            "next heartbeat. Use for bug reports, follow-ups, sub-tasks from recipes."
        ),
        category="tasks",
        parameters={
            "type": "object",
            "properties": _create_task_properties(),
            "required": ["title", "description"],
        },
        permission_level="write",
        promoted=True,  # PRD-256 US-006: a first-class tool, pinned
        requires_confirmation=False,
        tags=["tasks", "write", "board", "bug", "follow-up"],
        examples=[
            "create a task to fix the login bug",
            "raise a task for the researcher to check competitor pricing",
            "create sub-tasks for each test failure",
        ],
    ))


def _approval_action() -> dict:
    """The two actions an approval can run (api/board_tasks._run_approval_action)."""
    return {
        "type": "object",
        "description": (
            "If set, the task waits in Review behind an approval gate and the action runs when "
            "the owner approves. publish_blog publishes an existing draft post; create_blog "
            "starts a blog mission on a topic. No other action exists."
        ),
        "properties": {
            "type": {"type": "string", "enum": ["publish_blog", "create_blog"]},
            "post_id": {"type": "string", "description": "publish_blog: the draft post's id."},
            "topic": {"type": "string", "description": "create_blog: what the post is about."},
            "category": {"type": "string", "description": "create_blog: the blog category (default 'AI & Automation')."},
        },
        "required": ["type"],
    }


def _create_task_properties() -> dict:
    return {
        "title": {
            "type": "string",
            "description": "Short task title",
        },
        "description": {
            "type": "string",
            "description": "Detailed task description / prompt for the agent",
        },
        "priority": {
            "type": "string",
            "enum": ["urgent", "high", "medium", "low"],
            "description": "Task priority",
        },
        "assigned_agent_name": {
            "type": "string",
            "description": "Name of agent to assign (default: unassigned)",
        },
        "agent_id": agent_id_property("The agent to assign, by id instead of assigned_agent_name"),
        "tags": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Tags for categorization",
        },
        "parent_task_id": _ticket_ref("The parent ticket, if this is a sub-task"),
        "review_mode": _review_mode(" (default)"),
        "sla_deadline": {
            "type": "string",
            "description": "PRD-234: due date/time as ISO 8601 (e.g. 2026-09-05T17:00:00Z). Shows on the board and the calendar.",
        },
        "approval_action": _approval_action(),
        "status": {
            "type": "string",
            "enum": ["inbox", "assigned", "review"],
            "description": "Initial task status. Auto-set to 'review' if approval_action is provided.",
        },
        "auto_approve": {
            "type": "boolean",
            "description": (
                "If true and approval_action is publish_blog, publish at once and mark the task "
                "done instead of waiting for review. Any other approval action still waits for "
                "the owner. Use for automated pipelines."
            ),
        },
    }


# ── Board read tools ────────────────────────────────────────────

def _list_tasks_parameters() -> Dict[str, Any]:
    """F424: filters plus a page (offset, limit); the result's total is the filter's."""
    return {
        "type": "object",
        "properties": {
            "status": {
                "type": "string",
                "enum": _board_statuses(),
                "description": "Filter by status (omit for all)",
            },
            "priority": {
                "type": "string",
                "enum": ["urgent", "high", "medium", "low"],
                "description": "Filter by priority",
            },
            "assigned_agent_name": {
                "type": "string",
                "description": "Filter by assigned agent name",
            },
            "search": {
                "type": "string",
                "description": (
                    "The name of a piece of work (a draft, quote, invoice, post), e.g. "
                    "'Guji blog draft': keeps the tasks whose title, or a deliverable on "
                    "them (its title or file name), holds every word of it, in any order."
                ),
            },
            "completed_after": {
                "type": "string",
                "description": ("Keep the tasks finished on or after this date (YYYY-MM-DD, UTC). Last "
                                "week's done cards: status done, completed_after last Monday, completed_before "
                                "this Monday."),
            },
            "completed_before": {
                "type": "string",
                "description": "Keep the tasks finished before this date (YYYY-MM-DD, UTC; that day itself left out).",
            },
            "limit": {
                "type": "integer",
                "description": "Page size (default 20, max 200).",
            },
            "offset": {
                "type": "integer",
                "description": (
                    "How many matching tasks to skip (default 0). For the next page, "
                    "pass the result's 'next_offset'; it is null on the last page."
                ),
            },
        },
        "required": [],
    }


def _register_list_tasks(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_list_tasks",
        description=(
            "List tasks on the board with optional filters, one page at a time. Returns task "
            "titles, statuses, priorities, assigned agents, and dates. Use when the user asks "
            "about their tasks, board status, what's in progress, or what's in the queue. "
            "The result's 'total' is how many tasks match the filter, on every page: that is "
            "the count to give. When 'next_offset' is not null there are more: call again with "
            "offset=next_offset (same filters) until it is null before listing every one. "
            "A page lists as many cards as fit; while next_offset is not null, call again with "
            "offset=next_offset, never with offsets worked out ahead from limit. "
            "Each ticket has a number (#0042): name tickets by it, never by their place in a list. "
            "When the owner names a piece of work without its number ('the Guji blog draft', "
            "'the Westmoor invoice'), pass search with its name: work waiting on the owner is "
            "in Review, and a ticket's deliverables are searched by title and file name too."
        ),
        category="tasks",
        parameters=_list_tasks_parameters(),
        permission_level="read",
        tags=["tasks", "read", "board", "list"],
        examples=[
            "what tasks are on the board?",
            "show me in-progress tasks",
            "what's assigned to the researcher?",
            "list urgent tasks",
            "how many cards are in review?",
            "show me the next page of tasks",
            "show me the Guji blog draft",
        ],
        accepts=("tags",),
    ))


def _register_board_snapshot(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_board_snapshot",
        description=(
            "The whole picture of the board in ONE call: counts by status and "
            "priority, the open tickets with their agent, what finished recently, "
            "and what is scheduled. Use this for any 'how are things going / what "
            "is the status / what is happening' question instead of calling "
            "platform_list_tasks and platform_board_summary separately."
        ),
        category="tasks",
        parameters={
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "description": (
                        "Maximum open tickets to list, most recently updated first. Defaults to 200 "
                        "(50 for a server key's call); at most 200."
                    ),
                },
            },
            "required": [],
        },
        permission_level="read",
        tags=["tasks", "board", "status", "summary"],
        examples=[
            "how are things going?",
            "what is the status of the board?",
            "what is everyone working on?",
        ],
    ))


def _register_board_summary(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_board_summary",
        description=(
            "Get a summary of the task board: counts by status, by priority, "
            "busiest agents, recent completions, and any failed tasks. "
            "Use when the user asks for a board overview, daily standup, "
            "or how the team is doing."
        ),
        category="tasks",
        parameters={
            "type": "object",
            "properties": {},
            "required": [],
        },
        permission_level="read",
        tags=["tasks", "read", "board", "summary", "analytics", "standup"],
        examples=[
            "how's the board looking?",
            "give me a board summary",
            "daily standup",
            "how many tasks are in progress?",
            "which agent is busiest?",
            "any failed tasks?",
        ],
    ))


def _register_get_task(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_get_task",
        description=(
            "Get full details of a specific task by ID. Returns title, description, "
            "status, assigned agent, result, error message, and timestamps. "
            # P256-FIX-N17-6 (F445): "did that go through?" was answered from the status alone.
            "On the owner's own chat it also says whether the card was sent back (times_sent_back; "
            "sent_back: when, by whom, the notes, and `said`) and the newest send-back asked for on it, "
            "with its approval approved, declined, lapsed or still waiting (send_back_card). Answer "
            "\"did that go through?\" from sent_back.said and send_back_card, never from the status alone. "
            "For the clicks on several cards use platform_my_actions {ticket}."
        ),
        category="tasks",
        parameters={
            "type": "object",
            "properties": {
                "task_id": _ticket_ref("The ticket to look up"),
            },
            "required": ["task_id"],
        },
        permission_level="read",
        promoted=True,  # PRD-256 US-006: a first-class tool, pinned
        tags=["tasks", "read", "details"],
        examples=[
            "show me task 42",
            "what's the status of task 15?",
            "get details for task 7",
        ],
    ))


def _register_wait_for_task(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_wait_for_task",
        description=(
            "Wait for a board task to finish and report how it ended. Re-checks the "
            "ticket every few seconds for up to a bounded budget, narrating progress "
            "(last tool, files touched) while it runs. Returns the final status when "
            "the task ends, or 'still running' when the budget is used up — say so "
            "and let the watcher report back later."
        ),
        category="tasks",
        parameters={
            "type": "object",
            "properties": {
                "task_id": _ticket_ref("The ticket to wait for"),
                "max_wait_seconds": {
                    "type": "integer",
                    "description": "Upper bound on the wait in seconds (capped by the workspace budget)",
                },
            },
            "required": ["task_id"],
        },
        permission_level="read",
        tags=["tasks", "read", "wait", "progress"],
        examples=[
            "wait for task 92 to finish",
            "keep checking ticket 92 until it's done",
            "let me know when task 15 completes",
        ],
    ))


# ── Board write tools ───────────────────────────────────────────

def _register_assign_task(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_assign_task",
        description=(
            "Assign a board task to an agent, by agent_id or by name (when several agents share the "
            "name, the refusal lists their ids: call again with agent_id). A task still in the inbox moves to "
            "'assigned' so the agent picks it up on its next heartbeat; a task past the "
            "inbox keeps its status and changes owner."
        ),
        category="tasks",
        parameters={
            "type": "object",
            "properties": {
                "task_id": _ticket_ref("The ticket to assign"),
                "agent_name": {
                    "type": "string",
                    "description": "Name of the agent to assign, when agent_id isn't given",
                },
                "agent_id": agent_id_property("The agent to assign"),
            },
            "required": ["task_id"],
        },
        permission_level="write",
        promoted=True,  # PRD-256 US-006: a first-class tool, pinned
        requires_confirmation=False,
        tags=["tasks", "write", "assign", "agent"],
        examples=[
            "assign task 12 to the researcher",
            "give task 5 to devops",
        ],
    ))


def _update_task_moves() -> dict:
    """platform_update_task's two ways to move the card: a status (F309), with why when it is 'blocked', and
    send_back (F241 night 7b)."""
    return {
        # F309 (night 9): "approve card 1866 with this note" came as {notes, status: "done"}, was
        # refused here, and became a plain note and a bare move: the approval's note was lost.
        "status": {
            "type": "string",
            "enum": _board_statuses(),  # PRD-256 US-006: the board's own words, never free text
            "description": (
                "Moves the card after any other edit, exactly as platform_update_task_status does, with note "
                "kept as that move keeps it: 'done' approves it and note is the owner's approval note "
                "('approve #0019 with this note: …'). Never with a new description on a card already worked "
                "on: the Re-brief sends it back itself."
            ),
        },
        "blocked_reason": {
            "type": "string",
            "description": "Why the card is blocked: required with status 'blocked', as platform_update_task_status asks.",
        },
        "send_back": {
            "type": "boolean",
            "description": (
                "True sends the card back to its agent the way the board's Reject does: its brief stays, "
                "and note (the owner's words, as they wrote them) is what the redo fixes, on the same "
                "card. For 'send #0347 back: take out …'. Never with a description: for a new brief, "
                "send description without send_back."
            ),
        },
    }


def _update_task_parameters() -> dict:
    """platform_update_task's parameters: the fields it edits, a note, a status (F309) and send_back (F241 night 7b)."""
    return {
        "type": "object",
        "properties": {
            "task_id": _ticket_ref("The ticket to edit"),
            "title": {"type": "string", "description": "New title."},
            "description": {
                "type": "string",
                "description": (
                    "A new brief, in the owner's words. On a card its agent has already worked on, this is the "
                    "board's Re-brief: the card goes back to its agent to redo it from this brief, and the old "
                    "brief and the last draft stay on record. For 'update #0377 with this brief: …'. "
                    + REBRIEF_WAITS   # P256-FIX-N17-1 (F438)
                ),
            },
            "priority": {
                "type": "string",
                "enum": ["urgent", "high", "medium", "low"],
                "description": "New priority.",
            },
            "review_mode": _review_mode(""),
            "tags": {
                "type": "array", "items": {"type": "string"},
                "description": "Replaces the task's tags.",
            },
            "note": {
                "type": "string",
                "description": ("A remark to add to the ticket, in the owner's own words. With send_back, the "
                                "owner's words that the redo fixes."),
            },
            **_update_task_moves(),
            "agent_id": agent_id_property("Gives the card to this agent, as platform_assign_task does"),
            "agent_name": {"type": "string", "description": "Gives the card to the agent of this name, when agent_id "
                                                            "isn't given, as platform_assign_task does."},
        },
        "required": ["task_id"],
    }


def _register_update_task(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_update_task",
        description=(
            "Edit a board task's details — title, description, priority, tags, "
            "review_mode — or add a note to it without rejecting it. Use this to "
            "correct or refine a ticket. It moves a card only as the board does: status "
            "moves it as platform_update_task_status does, its note kept with the move; "
            "send_back is the board's Reject (the owner's words in note, the brief kept); "
            "a new description on a card already worked on is its Re-brief; and agent_id "
            "(or agent_name) gives the card to that agent as platform_assign_task does. "
            + REBRIEF_WAITS   # P256-FIX-N17-1 (F438)
        ),
        category="tasks",
        parameters=_update_task_parameters(),
        permission_level="write",
        promoted=True,  # PRD-256 US-006: a first-class tool, pinned
        requires_confirmation=False,
        tags=["tasks", "write", "edit"],
        examples=[
            "rename task 12 to 'Compare three compostable bag suppliers'",
            "bump task 5 to high priority",
            "add a note to task 9 that the supplier replied",
        ],
    ))


def _register_update_task_status(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_update_task_status",
        description=(
            "Change a task's status — one task via task_id, or MANY tasks to the "
            "same status in ONE call via task_ids (use this for 'close all …'; "
            "never loop one call per task). Moving to 'in_progress' starts the "
            "assigned agent at once; a task with no agent is refused, so assign one "
            "first (platform_assign_task). Moving to 'done' completes it. "
            "'blocked' requires blocked_reason. To cancel a ticket set 'cancelled', never 'done' "
            "(platform_cancel_scheduled_task is for timers, not tickets). A closed ticket is never changed. "
            "Cancelling a playbook's or a mission's card stops its run; a mission's step is the mission's to stop. "
            "A ticket in review moved to 'done' is approved; moved to 'assigned' it is sent back for a redo "
            "with its draft kept — put what to fix in 'note'. A ticket in progress moved to 'assigned' is "
            "queued to start again with its agent, not stopped (cancel stops it); moving it back is a "
            "send-back too, as from review. A ticket with no work on it can't go to "
            "review or done, and a running one can only be cancelled: the refusal says what the owner can press."
        ),
        category="tasks",
        parameters=_status_tool_parameters(),
        permission_level="write",
        promoted=True,  # PRD-256 US-006: a first-class tool, pinned
        requires_confirmation=False,
        tags=["tasks", "write", "status", "trigger", "run"],
        examples=[
            "move task 8 to in progress",
            "mark task 3 as done",
            "start task 12",
            "run task 5 now",
        ],
    ))


def _status_tool_parameters() -> Dict[str, Any]:
    """platform_update_task_status's parameters: one ticket or many, the status, a
    block's reason, and the owner's note (F259/F278)."""
    return {
        "type": "object",
        "properties": {
            "task_id": _ticket_ref("The ticket (one ticket)"),
            "task_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Several tickets (numbers like #0042) to move to the same status in one call "
                    "(max 100). The result lists 'updated' and 'failed' ids — "
                    "report both to the user."
                ),
            },
            "status": {
                "type": "string",
                "enum": _board_statuses(),
                "description": "New status",
            },
            "blocked_reason": {
                "type": "string",
                "description": "Why the task is blocked (required when status is 'blocked')",
            },
            "note": {
                "type": "string",
                "description": (
                    "What the owner said with this move, kept on the ticket as theirs: their approval note "
                    "on 'done', or what to fix on a send-back to 'assigned' (the redo works from it)."
                ),
            },
        },
        "required": ["status"],
    }
