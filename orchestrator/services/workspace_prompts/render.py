"""How a test case of a workspace's own prompt becomes the model call its agent makes (PRD-307 §4.3).

* **An agent's persona**: the agent's chat turn on the case's message, built by the chat's own path with the given
  words as its persona (``prompt_renderers.auto_chat.full_turn``), its own tools and the brand's rules at the end.
* **A Playbook step**: the step as its run sends it (``api.recipe_executor``): the given words with the case's values
  filled in, what the run was given and what the earlier steps answered, the agent's lessons, the brand's rules, a
  review gate's ask, and the agent's own tools with its connected apps' actions.

As every renderer (``core.services.prompt_renderers``) it calls no model, writes nothing and runs no tool: memory is
not searched and no message is ranked against the catalogue. A tool call in the answer is shown, never run. A step's
``pre_exec`` command is not run either, so the output a run would put in the prompt is not in a test's.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple
from uuid import UUID

from core.services.playbook_placeholders import placeholder_names, step_prompt
from core.services.prompt_contracts.case_input import CHAT_MESSAGE_KEY
from core.services.prompt_renderers.call import RenderedCall, workspace_session
from core.services.prompt_test_runner import CaseRefused
from services.playbook_missing_inputs import inputs_not_given
from services.workspace_prompts.cases import PREVIOUS_STEPS, STEP_INPUT

logger = logging.getLogger(__name__)

AGENT_GONE = "The agent this prompt belongs to no longer exists in this workspace."
CASE_LEAVES_OUT = "This version reads {names}, which this case does not give. Edit the case and give a value."
RUN_CONTENT = "content"  # a run's own text, as a trigger or an upload gives it
GENERIC_APP_TOOL = "composio_execute"  # replaced by the connected apps' own actions, as in a run


@dataclass(frozen=True)
class StepCall:
    """A Playbook's step as its run would send it, less its words: plain values, read when the run is claimed."""

    agent_id: int
    playbook_id: Optional[int]
    playbook_name: str
    steps: Tuple[Mapping[str, Any], ...]  # in run order
    place: int
    output_keys: Tuple[str, ...]  # the names the earlier steps' answers are stored under

    @property
    def step(self) -> Mapping[str, Any]:
        """The step itself."""
        return self.steps[self.place]

    @property
    def order(self) -> Any:
        """The step's number in its run."""
        return self.step.get("order", self.place + 1)


def _agent_row(db: Any, agent_id: int, workspace_id: str) -> Any:
    from core.models.core import Agent

    row = db.query(Agent).filter(Agent.id == agent_id, Agent.workspace_id == UUID(workspace_id)).first()
    if row is None:
        raise CaseRefused(AGENT_GONE)
    return row


async def render_persona(agent_id: int, workspace_id: str, text: str, case: Mapping[str, str]) -> RenderedCall:
    """The agent's chat turn on the case's message, speaking with ``text``."""
    from consumers.chatbot.brand_turn import system_prompt_with_rules
    from consumers.chatbot.service import StreamingChatService
    from core.services.prompt_renderers.auto_chat import SpeakingWith, full_turn
    from services.brand_rules import kit_off_loop

    with workspace_session() as db:
        row = _agent_row(db, agent_id, workspace_id)
        chat = StreamingChatService(db, workspace_id=workspace_id)
        tools = list(await chat._get_tools(row.id) or [])
        messages, sent = await full_turn(chat, db, workspace_id, SpeakingWith(row, text), case[CHAT_MESSAGE_KEY],
                                         tools, {})
        kit = await kit_off_loop(db, workspace_id)
    return RenderedCall(messages=tuple(system_prompt_with_rules(messages, kit)), tools=sent)


def step_values(call: StepCall, text: str, case: Mapping[str, str]) -> Tuple[Dict[str, str], Dict[str, str]]:
    """(what the run was given, what the earlier steps answered by name), out of the case. Refused when the words
    read a name the case does not give."""
    names = placeholder_names(text, call.output_keys)
    missing = sorted(names - frozenset(case))
    if missing:
        raise CaseRefused(CASE_LEAVES_OUT.format(names=", ".join(missing)))
    answers = {name: case[name] for name in names if name in call.output_keys}
    given = {name: case[name] for name in names if name not in call.output_keys}
    content = case.get(STEP_INPUT, "")
    return ({RUN_CONTENT: content, **given} if content.strip() else given), answers


def _filled(call: StepCall, text: str, case: Mapping[str, str]) -> Tuple[str, Dict[str, str]]:
    """The step's own prompt with the case's values in it, and what the run was given."""
    from core.playbook_review_gate import GatedRun

    given, answers = step_values(call, text, case)
    left = inputs_not_given(text, given)  # as the run asks: of the words, not of the values put in them
    if left:
        raise CaseRefused(CASE_LEAVES_OUT.format(names=", ".join(left)))
    prompt = step_prompt(text.strip(), given, answers)
    return prompt + GatedRun([dict(step) for step in call.steps]).take_prompt_tail(call.place, dict(call.step)), given


async def _whole_prompt(call: StepCall, prompt: str, db: Any, row: Any, workspace_id: str) -> str:
    """The step's prompt with what its agent is told besides: its lessons, the Playbook's standing notes, where the
    answer goes, the brand."""
    from services.brand_rules import with_brand_rules_off_loop
    from services.step_lessons import playbook_step_prompt

    told = await asyncio.to_thread(playbook_step_prompt, {
        "db": db, "workspace_id": workspace_id, "agent": row, "clean_prompt": prompt, "recipe_execution_id": None,
        "playbook_id": call.playbook_id, "step_order": call.order, "total_steps": len(call.steps)})
    return await with_brand_rules_off_loop(told, db, workspace_id)


async def _looked_up(call: StepCall, what: str, look: Callable[[Any], Any]) -> Tuple[Any, bool]:
    """(what ``look`` finds of the agent's connected apps, whether it answered in time). One that broke found nothing:
    the step goes on without, as a run does."""
    from core.composio.off_loop import ComposioLookupTimeout, composio_lookup

    try:
        return await composio_lookup(look, step=f"test of a playbook step (agent {call.agent_id}): {what}"), True
    except ComposioLookupTimeout:
        return None, False
    except Exception:
        logger.exception("[prompt-test] the connected apps of agent %s could not be looked up", call.agent_id)
        return None, True


async def _connected_apps(call: StepCall, text: str, workspace_id: str) -> Tuple[Optional[Any], str]:
    """(the actions of the agent's connected apps that fit the step's words, what the agent is told of its apps), found
    as a run finds them (``api.recipe_executor``): with no action found, it is told the hints a run falls back to."""
    from api.recipe_executor import _composio_scope_message
    from core.composio.gate import composio_allowed
    from modules.tools.services.composio_hint_service import ComposioHintService
    from modules.tools.services.composio_tool_service import ComposioToolService

    if not composio_allowed():
        return None, ""
    asked = {"agent_id": call.agent_id, "workspace_id": UUID(workspace_id)}
    found, in_time = await _looked_up(call, "tool search", lambda session: ComposioToolService(
        session).get_tools_for_step(**asked, task_prompt=text))
    if found and found.tools:
        return found, _composio_scope_message(found.app_names)
    if not in_time:
        return None, ""
    hints, _ = await _looked_up(call, "action hints", lambda session: ComposioHintService(session).build_hints(
        **asked, prompt=text, recipe_mode=True))
    return None, "\n".join(hints.hint_lines) if hints else ""


def _tools(call: StepCall, base: List[Dict[str, Any]], apps: Optional[Any]) -> Tuple[Mapping[str, Any], ...]:
    """The tools the step's agent is offered: its own, its connected apps' actions, and the run's scratchpad."""
    from modules.tools.builtin.scratchpad_tool import SCRATCHPAD_READ_TOOL_DEF, SCRATCHPAD_WRITE_TOOL_DEF

    own = [tool for tool in base if tool.get("function", {}).get("name") != GENERIC_APP_TOOL] if apps else base
    reads = [SCRATCHPAD_READ_TOOL_DEF] if call.place else []
    return (*own, *(apps.tools if apps else ()), SCRATCHPAD_WRITE_TOOL_DEF, *reads)


async def render_step(call: StepCall, workspace_id: str, text: str, case: Mapping[str, str]) -> RenderedCall:
    """The step's first call in a run given the case's values, with ``text`` as its words."""
    from modules.context import ContextMode, ContextService

    prompt, given = _filled(call, text, case)
    with workspace_session() as db:
        row = _agent_row(db, call.agent_id, workspace_id)
        told = await _whole_prompt(call, prompt, db, row, workspace_id)
        context = await ContextService(db).build_context(
            mode=ContextMode.RECIPE, agent=row, workspace_id=workspace_id, input_data=given, skip_memory=True,
            recipe_step={"name": call.playbook_name, "step_number": call.order, "total_steps": len(call.steps),
                         "instructions": told, "previous_output": case.get(PREVIOUS_STEPS, "")})
        apps, about_apps = await _connected_apps(call, text, workspace_id)
    scope = [{"role": "system", "content": about_apps}] if about_apps else []
    messages = ({"role": "system", "content": context.system_prompt}, *scope, {"role": "user", "content": told})
    return RenderedCall(messages=messages, tools=_tools(call, list(context.tools or []), apps))


__all__ = ["AGENT_GONE", "StepCall", "render_persona", "render_step", "step_values"]
