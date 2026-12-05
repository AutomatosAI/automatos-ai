"""One renderer per stored prompt, by slug, and the one way to render a test case (PRD-294 §4.5).

``RENDERERS`` maps every contract's slug to the renderer that rebuilds its call site's call. ``render_case``
checks a case's input against the keys the prompt takes (``case_input_keys``) and renders it with the given text.
"""
from __future__ import annotations

import functools
from types import MappingProxyType
from typing import Any, Awaitable, Callable, Mapping

from core.services.prompt_contracts.case_input import AUTO_SECTION_SLUGS
import core.services.prompt_renderers.harness as harness
import core.services.prompt_renderers.missions as missions
import core.services.prompt_renderers.reviews as reviews
import core.services.prompt_renderers.routing as routing
import core.services.prompt_renderers.summaries as summaries
import core.services.prompt_renderers.workspace_content as workspace_content
from core.services.prompt_renderers.auto_chat import render_auto_section
from core.services.prompt_renderers.call import RenderedCall, RenderError, checked_input

Renderer = Callable[[str, Mapping[str, str], Any], Awaitable[RenderedCall]]

_WHOLE_PROMPTS: Mapping[str, Renderer] = {
    "routing-classifier": routing.render_routing_classifier,
    "complexity-analyzer": routing.render_complexity_analyzer,
    "agent-identity": routing.render_agent_identity,
    "task-decomposer": missions.render_task_decomposer,
    "mission-replanner": missions.render_mission_replanner,
    "clarification-answer": missions.render_clarification_answer,
    "task-plan-questions": missions.render_task_plan_questions,
    "task-plan-refine": missions.render_task_plan_refine,
    "quality-assessor": reviews.render_quality_assessor,
    "mission-consistency": reviews.render_mission_consistency,
    "run-judge": reviews.render_run_judge,
    "watch-diagnosis": reviews.render_watch_diagnosis,
    "watch-tweak": reviews.render_watch_tweak,
    "workspace-digest": summaries.render_workspace_digest,
    "conversation-summary": summaries.render_conversation_summary,
    "thread-checkpoint": summaries.render_thread_checkpoint,
    "memory-distill": summaries.render_memory_distill,
    "calibration": workspace_content.render_calibration,
    "check-in-rules": workspace_content.render_check_in_rules,
    "socials-compose": workspace_content.render_socials_compose,
    "harness-prompt-draft": harness.render_harness_prompt_draft,
}

RENDERERS: Mapping[str, Renderer] = MappingProxyType({
    **{slug: functools.partial(render_auto_section, slug) for slug in sorted(AUTO_SECTION_SLUGS)},
    **_WHOLE_PROMPTS,
})

NO_RENDERER = "No renderer rebuilds the call of the prompt {slug!r}."


async def render_case(slug: str, text: str, case_input: Mapping[str, str], *, workspace_id: Any) -> RenderedCall:
    """The call ``slug``'s call site makes for ``case_input``, with ``text`` in place of the stored prompt.

    A slug with no renderer raises ``RenderError``; an input that names other keys than the prompt takes raises
    ``CaseInputError``, naming the keys it takes. Nothing here calls a model, writes, notifies or runs a tool.
    """
    renderer = RENDERERS.get(slug)
    if renderer is None:
        raise RenderError(NO_RENDERER.format(slug=slug))
    return await renderer(text, checked_input(slug, case_input), workspace_id)
