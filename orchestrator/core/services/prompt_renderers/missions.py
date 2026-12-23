"""Renderers for Missions and Task planning (PRD-294 §4.2, rows 17-21).

* ``task-decomposer`` / ``mission-replanner``: the planner's first attempt: the given text filled with the case's
  plan size as the system message, then the planner's own user prompt (``_build_decomposition_prompt`` /
  ``_build_replan_prompt``) from the goal, the roster and, for a replan, the done work and the failed Task. The
  output schema is appended by that code.
* ``clarification-answer``: ``clarification_messages``: the given text with the case's no-answer token, then the
  question and its numbered context blocks as written.
* ``task-plan-questions`` / ``task-plan-refine``: the board's own builders (``api.board_task_planning``).
"""
from __future__ import annotations

from typing import Any, Mapping

from core.services.prompt_contracts import fill_prompt
from core.services.prompt_renderers.call import RenderedCall, placeholders_of, system_user


async def render_task_decomposer(text: str, case: Mapping[str, str], workspace_id: Any) -> RenderedCall:
    """The planner's system prompt from ``text``, then its decomposition prompt for the case's goal and roster."""
    from modules.coordination import planner

    system = fill_prompt("task-decomposer", text, **placeholders_of("task-decomposer", case))
    user = planner._build_decomposition_prompt(goal=case["goal"], agent_roster=case["agent_roster"])
    return RenderedCall(messages=system_user(system, user))


async def render_mission_replanner(text: str, case: Mapping[str, str], workspace_id: Any) -> RenderedCall:
    """The replanner's system prompt from ``text``, then its replan prompt, the done work's block as written."""
    from modules.coordination import planner

    system = fill_prompt("mission-replanner", text, **placeholders_of("mission-replanner", case))
    user = planner._build_replan_prompt(
        goal=case["goal"], agent_roster=case["agent_roster"], completed_outputs=[],
        failed_task_title=case["failed_task"], failed_task_reason=case["failure_reason"],
        completed_summary=case["completed_tasks"],
    )
    return RenderedCall(messages=system_user(system, user))


async def render_clarification_answer(text: str, case: Mapping[str, str], workspace_id: Any) -> RenderedCall:
    """Auto's answer to a worker agent: ``text`` with the no-answer token, then the question and its context."""
    from services.orchestrator_answers import clarification_messages

    return RenderedCall(messages=tuple(clarification_messages(
        text, case["question"], case["context"], no_answer=case["no_answer"])))


async def render_task_plan_questions(text: str, case: Mapping[str, str], workspace_id: Any) -> RenderedCall:
    """The questions call from ``text`` and the request (the planning pack is not built: it searches by model)."""
    from api.board_task_planning import plan_questions_messages

    return RenderedCall(messages=tuple(plan_questions_messages(text, case["raw_prompt"])))


async def render_task_plan_refine(text: str, case: Mapping[str, str], workspace_id: Any) -> RenderedCall:
    """The refine call from ``text``, the request and the answers as written."""
    from api.board_task_planning import plan_refine_messages

    return RenderedCall(messages=tuple(plan_refine_messages(text, case["raw_prompt"], case["answers"])))
