"""Task planning's model calls (``POST /api/v1/tasks/plan`` and ``/plan/refine``): their messages.

The system message is the stored prompt's text ("task-plan-questions", "task-plan-refine": PRD-294 §4.2), the
request after it. The routes read the store and call the model; a prompt test builds the same messages here with
a draft in place of the live text (§4.5). Kept out of api/board_tasks.py, which is over 800 lines and does not grow.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

# Told to the model after the planning pack, when the pack has anything in it (PRD-164 S1, Q61).
PLANNING_CONTEXT_NOTE = (
    "Use this platform context: ground your questions in the "
    "workspace's actual documents and agents, and if similar work "
    "previously failed, ask questions that steer the task away "
    "from the failed approach."
)


def plan_questions_messages(system_text: str, raw_prompt: str, planning_context: str = "") -> List[Dict[str, str]]:
    """The questions call: ``system_text``, the planning pack with its note when there is one, then the request."""
    pack = [{"role": "system", "content": f"{planning_context}\n\n{PLANNING_CONTEXT_NOTE}"}] if planning_context else []
    return [
        {"role": "system", "content": system_text},
        *pack,
        {"role": "user", "content": f"Plan this task: {raw_prompt}"},
    ]


def answers_text(answers: Sequence[Dict[str, Any]]) -> str:
    """The person's answers to the questions, one ``Q: … -> A: …`` line each."""
    return "\n".join([f"Q: {a.get('question', '')} -> A: {a.get('answer', '')}" for a in answers])


def plan_refine_messages(system_text: str, raw_prompt: str, answers: str) -> List[Dict[str, str]]:
    """The refine call: ``system_text``, then the request and ``answers`` (written by ``answers_text``)."""
    return [
        {"role": "system", "content": system_text},
        {"role": "user", "content": f"Original request: {raw_prompt}\n\nAnswers:\n{answers}"},
    ]
