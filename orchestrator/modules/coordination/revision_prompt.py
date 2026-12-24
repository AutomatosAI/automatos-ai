"""The prompt for a step that is done again: its brief, what was wrong, and its last answer to revise.

The brief is in it because the agent starts a redo with an empty memory. Without it the agent saw only its old
answer and the complaint, and could not know what the step had asked for.
"""
from __future__ import annotations

from typing import Any, List, Optional

REVISE = ("\nYour previous {what} (attempt {attempt}) needs revision. Do NOT rewrite from scratch — "
          "revise the content below to address the feedback{keep}.")


def revision_parts(task: Any, *, what: str = "output", keep: str = "") -> Optional[List[str]]:
    """The parts of ``task``'s prompt when it revises its last answer, or None when it starts afresh."""
    context = task.input_context if isinstance(task.input_context, dict) else {}
    previous_output, feedback = context.get("previous_output"), context.get("verification_feedback")
    if not (previous_output and feedback):
        return None
    failures = feedback.get("failures", [])
    return [
        f"# Revision Request: {task.title}",
        REVISE.format(what=what, attempt=feedback.get("attempt", "?"), keep=keep),
        *([f"\n## The Brief\n{task.description}"] if task.description else []),
        f"\n## Issues to Fix\n{feedback.get('reasoning', 'Unknown')}",
        *(["Failed checks: " + ", ".join(failures)] if failures else []),
        f"\n## Your Previous Output (revise this)\n\n{previous_output}",
    ]


__all__ = ["revision_parts"]
