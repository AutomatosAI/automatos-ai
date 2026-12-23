"""Renderers for the sections of Auto's system prompt (PRD-294 §4.2, rows 1-13).

A section is tested inside the prompt it belongs to: Auto's chat turn is built in the operator's workspace through
the chat's own path, with that one section's text replaced by the given text, and the case's message as the
person's turn. The text is replaced with ``given_prompt_text`` (``core.services.prompt_registry``): for this build
only, in this task and the tasks and worker threads it starts; the registry's cache is never touched, and a chat
turn or another test, each in a context of its own, never sees it.

* The full path (rows 1-11): the tools the chat offers Auto (``StreamingChatService._get_tools``), the chat's
  messages for the turn, then ContextService's CHATBOT build with them, as the chat orchestrator asks for it.
  A personality preset (rows 1-3) is sent only when Auto has no soul and the workspace chose that personality,
  so its build is Auto's with no soul and that personality.
* Plan mode (row 12): the full path, then ``with_plan_mode``; plan mode sends no tools.
* Short replies (row 13): the ATOM path, ``StreamingChatService._prepare_atom_path``.
* Then, as on the owner's every turn, the brand kit's rules end the system prompt.

The build calls no model: memory is not searched (``skip_memory``), no message is ranked against the catalogue
(no ``query``), and no intent or complexity verdict is asked for. A tool call in the answer is shown, never run.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType, SimpleNamespace
from typing import Any, Dict, List, Mapping, Tuple

from core.services.prompt_contracts.case_input import CHAT_MESSAGE_KEY
from core.services.prompt_registry import given_prompt_text
from core.services.prompt_renderers.call import RenderedCall, RenderError, workspace_session

# The personality each preset is chosen by (consumers.chatbot.personality._PERSONALITY_MAP).
PERSONALITY_MODES: Mapping[str, str] = MappingProxyType({
    "chatbot-friendly": "friendly",
    "chatbot-professional": "professional",
    "chatbot-technical": "technical",
})
SHORT_REPLY = "auto-short-reply"
PLAN_MODE = "auto-plan-mode"
NO_AUTO = "This workspace has no Auto yet, so Auto's prompt cannot be built in it."

Messages = List[Dict[str, Any]]
Tools = Tuple[Mapping[str, Any], ...]


@dataclass(frozen=True)
class SpeakingWith:
    """An agent's row as the chat reads it, with ``words`` for its persona. With none it has no persona, and Auto's
    personality block is then the preset."""

    row: Any
    words: str = ""

    def __getattr__(self, name: str) -> Any:
        if name == "use_custom_persona":
            return bool(self.words.strip())
        if name == "custom_persona_prompt":
            return self.words if self.words.strip() else None
        if name in ("persona", "persona_id"):
            return None
        return getattr(self.row, name)


def _auto_row(db: Any, workspace_id: Any) -> Any:
    """The workspace's own Auto, or ``RenderError`` when it has none."""
    from services.orchestrator_auto_agent import auto_row

    row = auto_row(db, workspace_id)
    if row is None:
        raise RenderError(NO_AUTO)
    return row


def _chat_agent(slug: str, workspace_id: Any, row: Any) -> Tuple[Any, Dict[str, Any]]:
    """The agent the build is for and the settings it is given: a preset's build has no soul and its personality."""
    mode = PERSONALITY_MODES.get(slug)
    if mode is None:
        return row, {}
    from consumers.chatbot.personality import load_orchestrator_settings

    settings = {**load_orchestrator_settings(str(workspace_id)), "personality_mode": mode}
    return SpeakingWith(row), {"orchestrator_settings": settings}


def _person_turn(message: str) -> Dict[str, str]:
    return {"role": "user", "content": message}


async def full_turn(chat: Any, db: Any, workspace_id: Any, agent: Any, message: str, tools: List[Any],
                    settings: Dict[str, Any]) -> Tuple[Messages, Tools]:
    """The chat's full path: the turn's messages, then the CHATBOT build with the chat's own tools."""
    from consumers.chatbot.integration import apply_orchestration_to_messages
    from modules.context import ContextMode, ContextService

    llm_messages = chat.prompt_analyzer.convert_to_llm_messages(
        [_person_turn(message)], system_prompt="", available_tools=tools)
    context = await ContextService(db).build_context(
        mode=ContextMode.CHATBOT, agent=agent, workspace_id=str(workspace_id), messages=llm_messages,
        widget_mode=False, skip_memory=True, chat_id=None, agent_id=agent.id, prebuilt_tools=tools or None,
        agent_name=agent.name, user_name=None, viewer_subject_id=None, llm_manager=None, **settings,
    )
    return apply_orchestration_to_messages(context), tuple(context.tools or ())


async def _atom_turn(chat: Any, row: Any, message: str, tools: List[Any]) -> Tuple[Messages, Tools]:
    """The chat's ATOM path, for a person whose name the turn does not know and with no memory searched."""
    from modules.agents.factory.agent_factory import AgentFactory

    runtime = SimpleNamespace(agent_id=row.id, metadata=AgentFactory._activation_metadata(row), llm_manager=None)
    smart_chat = SimpleNamespace(get_user_name=lambda: None, orchestrator=None)
    llm_messages, use_tools, _ = await chat._prepare_atom_path(
        [_person_turn(message)], runtime, smart_chat, atom_tools=list(tools))
    return llm_messages, tuple(use_tools or ())


async def _section_turn(slug: str, chat: Any, db: Any, workspace_id: Any, row: Any,
                        message: str) -> Tuple[Messages, Tools]:
    """The turn whose prompt holds ``slug``'s section: the short-reply lane, plan mode, or the full path."""
    from consumers.chatbot.plan_mode import with_plan_mode

    tools = list(await chat._get_tools(row.id) or [])
    if slug == SHORT_REPLY:
        return await _atom_turn(chat, row, message, tools)
    agent, settings = _chat_agent(slug, workspace_id, row)
    messages, sent_tools = await full_turn(chat, db, workspace_id, agent, message, tools, settings)
    if slug == PLAN_MODE:
        return await with_plan_mode(messages), ()
    return messages, sent_tools


async def render_auto_section(slug: str, text: str, case: Mapping[str, str], workspace_id: Any) -> RenderedCall:
    """Auto's turn on the case's message, built in the workspace with ``text`` as the section ``slug``."""
    from consumers.chatbot.brand_turn import system_prompt_with_rules
    from consumers.chatbot.service import StreamingChatService
    from services.brand_rules import kit_off_loop

    with workspace_session() as db, given_prompt_text(slug, text):
        row = _auto_row(db, workspace_id)
        chat = StreamingChatService(db, workspace_id=workspace_id)
        messages, tools = await _section_turn(slug, chat, db, workspace_id, row, case[CHAT_MESSAGE_KEY])
        kit = await kit_off_loop(db, workspace_id)
    return RenderedCall(messages=tuple(system_prompt_with_rules(messages, kit)), tools=tools)
