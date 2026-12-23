"""Renderers for routing and an agent's identity (PRD-294 §4.2, rows 14-16).

* ``routing-classifier``: the router's Tier 3 call (``core.routing.engine.router_call``): the ROUTER-mode system
  prompt built in the operator's workspace, then ``classification_message`` from the given text and the case's
  message, agent list and semantic hint.
* ``complexity-analyzer``: AutoBrain's Tier 3 call, one user message, ``build_assessment_prompt`` from the given
  text and the case's message, turn and roster block.
* ``agent-identity``: the identity section's own fill (``IdentitySection.agent_identity``) of the case's five
  names, the AI-identity rule after it as ContextService appends it in an agent's modes, then the case's task as
  the agent's message.
"""
from __future__ import annotations

from typing import Any, Mapping

from core.services.prompt_renderers.call import RenderedCall, placeholders_of, system_user, user_only, workspace_session


async def render_routing_classifier(text: str, case: Mapping[str, str], workspace_id: Any) -> RenderedCall:
    """The router's system prompt in the workspace, then the classification built from ``text``."""
    from core.routing import engine

    message = engine.classification_message(text, case["message"], case["available_routes"], case["semantic_hint"])
    with workspace_session() as db:
        _, messages = await engine.router_call(db, workspace_id, message)
    return RenderedCall(messages=tuple(messages))


async def render_complexity_analyzer(text: str, case: Mapping[str, str], workspace_id: Any) -> RenderedCall:
    """The assessor's one user message, built from ``text``."""
    from consumers.chatbot.auto import build_assessment_prompt

    return RenderedCall(messages=user_only(build_assessment_prompt(
        text, case["message"], case["conversation_turn"], case["platform_context"])))


async def render_agent_identity(text: str, case: Mapping[str, str], workspace_id: Any) -> RenderedCall:
    """The identity section from ``text`` and the case's names, the AI-identity rule last, then the task."""
    from modules.context.ai_identity_rule import with_rule_for_mode
    from modules.context.modes import ContextMode
    from modules.context.sections.identity import IdentitySection

    block = IdentitySection().agent_identity(text, **placeholders_of("agent-identity", case))
    with workspace_session() as db:
        system = with_rule_for_mode(block, ContextMode.TASK_EXECUTION, db, workspace_id, False)
    return RenderedCall(messages=system_user(system, case["task"]))
