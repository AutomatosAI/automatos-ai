"""PRD-225 — the agent-facing ask tool: ``platform_ask_human``.

Work on a Board Task that can only move with a human decision raises a short markdown question. The tool PARKS the subject and
returns immediately — it never idle-waits for the answer (PRD-226's doctrine
tells agents to park-and-move-on; this is the mechanism). The answer arrives
later through the Questions tab or a Telegram reply and resumes the work.
"""

from .action_registry import ActionDefinition, ActionRegistry


_ASK_PARAMETERS = {
    "type": "object",
    "properties": {
        "subject_type": {
            "type": "string",
            "enum": ["board_task"],
            "description": "What the answer unblocks: a Board Task, the only work an answer resumes.",
        },
        "subject_id": {
            "type": "string",
            "description": (
                "The Board Task to park, by its number as the board shows it (#0042). "
                "Must belong to your workspace."
            ),
        },
        "question": {
            "type": "string",
            "description": (
                "The ask, as short markdown. A decision, not a status report."
            ),
        },
        "options": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Optional discrete choices, rendered as buttons. Free text is "
                "always allowed in addition."
            ),
        },
        "expires_hours": {
            "type": "integer",
            "description": (
                "Optional: hours until the ask lapses if unanswered. Omit for "
                "the workspace default."
            ),
        },
    },
    "required": ["subject_type", "subject_id", "question"],
}


def register_asks_actions(registry: ActionRegistry) -> None:
    """Register the human-question platform action."""

    registry.register(ActionDefinition(
        name="platform_ask_human",
        description=(
            "Ask a human a question when the work genuinely cannot proceed without a "
            "human decision, credential, or approval — then STOP and move on to other "
            "work. Use only to park an asynchronous Board Task question; in `/chat` or a "
            "Room, ask the person directly in your reply. This PARKS the Board Task you "
            "name and returns immediately with an ask id; it does NOT wait for the "
            "answer. Keep the question a short markdown decision (a sentence or two, "
            "options if there are discrete choices) — never paste a report. Use it "
            "sparingly: prefer deciding yourself when you reasonably can. In a playbook "
            "step the run is the subject: pass only the question; the run stops after "
            "that step, and the owner's answer runs the playbook again from step 1."
        ),
        category="governance",
        parameters=_ASK_PARAMETERS,
        permission_level="write",
        tags=["human", "question", "ask", "approval", "blocked", "clarification"],
        examples=[
            "ask the human which vendor to use before I place the order",
            "I need the API credentials to continue — ask the operator",
            "park this task and ask whether to ship variant A or B",
        ],
    ))
