"""PRD-294 §4.5 (US-204): what the renderer tests replace, so a render reads no database and calls no model.

* ``store``: the prompt store, every contract's slug live as ``live_text(slug)`` (version 3), in a fresh process
  registry; each read is kept with the thread it ran on.
* ``offline``: everything outside the builders. A session whose every use but rollback and close fails the test
  (so a render that queried or wrote would fail); a ContextService that builds Auto's CHATBOT prompt with the real
  ``IdentitySection`` (the sections the stored prompts are in), a check-in's with its task, a router's with a fixed
  prompt; the chat service with the chat's own ``_prepare_atom_path`` and a fixed tool list; Auto's row, the
  workspace's settings, its brand kit, its public name, its date and the product facts given; a model that fails
  the test if it is called.

PURE: no database, no model, no socket.
"""
from __future__ import annotations

import threading
from types import SimpleNamespace as NS
from typing import Any, Callable, Dict, List, Optional
from uuid import UUID

import pytest

from consumers.chatbot import atom_prompt, personality
from consumers.chatbot import service as service_module
from consumers.chatbot.prompt_analyzer import get_prompt_analyzer
from core.routing import engine
from core.services import prompt_registry as registry_module
from core.services.prompt_contracts import CONTRACTS, get_contract
from core.services.prompt_registry import PromptRegistry
from modules.context.modes import ContextMode
from modules.context.sections.base import SectionContext
from modules.context.sections.identity import IdentitySection
from services.orchestrator_auto_agent import AUTO_SLUG
from tests.helpers_prd294_store import replace_store_read

WORKSPACE = UUID("00000000-0000-4000-8000-000000000294")
TOOL = {"type": "function", "function": {"name": "platform_execute", "description": "Run a platform action.",
                                         "parameters": {"type": "object", "properties": {}}}}
CHECK_IN_TOOL = {"type": "function", "function": {"name": "platform_suggest", "description": "Suggest one thing.",
                                                  "parameters": {"type": "object", "properties": {}}}}
TODAY = "Today is Saturday 5 December 2026. "
FACTS = "## Automatos itself\nThe local edition."
ROUTER_PROMPT = "The router's system prompt."
CHECK_IN_HEAD = "The check-in's context."
PUBLIC_NAME = "Example Workspace"
SKILLS = {"Hooks": "Open with the reader's problem."}


def _names(slug: str) -> str:
    return "".join("{" + name + "}" for name in sorted(get_contract(slug).placeholders))


def live_text(slug: str) -> str:
    """The text the store holds live for ``slug`` in these tests: a marker, then every name the prompt fills."""
    return f"LIVE[{slug}] {_names(slug)}"


def draft_text(slug: str) -> str:
    """A draft of ``slug`` under test: another marker, the same names."""
    return f"DRAFT[{slug}] {_names(slug)}"


def auto_row(soul: Optional[str] = None) -> NS:
    """The workspace's Auto as the chat reads its row; ``soul`` is its custom persona."""
    return NS(id=11, name="Auto", workspace_id=WORKSPACE, slug=AUTO_SLUG.format(workspace_id=WORKSPACE),
              is_system_agent=True, use_custom_persona=bool(soul), custom_persona_prompt=soul, persona=None,
              description="", agent_type="orchestrator", configuration={})


def content(messages: Any) -> str:
    """Every message's text, one after another."""
    return "\n".join(str(message.get("content", "")) for message in messages)


@pytest.fixture
def store(monkeypatch):
    """Every contract's slug live as ``live_text(slug)``; ``store.reads`` holds (slug, thread id) per read."""
    saved = {slug: live_text(slug) for slug in CONTRACTS}
    reads: List[tuple] = []

    def _load(slug):
        reads.append((slug, threading.get_ident()))
        return (saved[slug], 3) if slug in saved else None

    monkeypatch.setattr(registry_module, "prompt_registry", PromptRegistry())
    replace_store_read(monkeypatch, _load)
    return NS(saved=saved, reads=reads)


class FakeSession:
    """A session a render may only roll back and close: any other use is a read or write it must not make."""

    def __init__(self) -> None:
        self.ended: List[str] = []

    def rollback(self) -> None:
        self.ended.append("rollback")

    def close(self) -> None:
        self.ended.append("close")

    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"a render used the session's {name!r}")


class NoModel:
    """A model a render must never call."""

    config = NS(model="no-model")

    async def generate_response(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a render called a model")


def _context_service(calls: List[Dict[str, Any]]) -> type:
    """ContextService as the renderers use it, keeping each build's arguments in ``calls``."""

    class _ContextService:
        def __init__(self, db: Any) -> None:
            self.db = db

        async def build_context(self, *, mode: Any, agent: Any, workspace_id: Any, **kwargs: Any) -> NS:
            calls.append({"mode": mode, "agent": agent, "workspace_id": workspace_id, **kwargs})
            if mode == ContextMode.ROUTER:
                return NS(system_prompt=ROUTER_PROMPT, tools=[])
            if mode == ContextMode.CHECK_IN:
                return NS(system_prompt=f"{CHECK_IN_HEAD}\n\n{kwargs['task_description']}", tools=[CHECK_IN_TOOL])
            assert mode == ContextMode.CHATBOT, f"no build for {mode}"
            return await chatbot_context(agent, workspace_id, kwargs)

    return _ContextService


async def chatbot_context(agent: Any, workspace_id: Any, kwargs: Dict[str, Any]) -> NS:
    """Auto's CHATBOT prompt from the identity section (where every stored section of it is), on its messages."""
    messages = kwargs.get("messages") or []
    section_context = SectionContext(agent=agent, workspace_id=str(workspace_id), messages=messages,
                                     context_mode=ContextMode.CHATBOT.value, kwargs={**kwargs, "personality": True})
    system = await IdentitySection().render(section_context)
    return NS(system_prompt=system, messages=messages, tools=list(kwargs.get("prebuilt_tools") or []),
              cacheable_prefix=None)


def _light_chat(state: NS) -> type:
    """The chat service with its own message paths, built without its model, tool and history services."""

    class _LightChat(service_module.StreamingChatService):
        def __init__(self, db: Any, workspace_id: Any = None, **_ignored: Any) -> None:
            self.db = db
            self.workspace_id = workspace_id
            self.widget_mode = False
            self.prompt_analyzer = get_prompt_analyzer()

        async def _get_tools(self, agent_id: int, skill_tools: Any = None, query: Optional[str] = None,
                             is_super_admin: bool = False, page_actions: Any = None) -> List[Dict[str, Any]]:
            state.tools_asked.append({"agent_id": agent_id, "query": query})
            if state.gate is not None:
                await state.gate()
            return [TOOL]

    return _LightChat


async def _no_memory(*_args: Any, **_kwargs: Any) -> str:
    return ""


async def _today(*_args: Any, **_kwargs: Any) -> str:
    return TODAY


async def _same_tools(tools: Any, *_args: Any) -> Any:
    return tools


def _sessions(state: NS) -> Callable[[], FakeSession]:
    def _open() -> FakeSession:
        session = FakeSession()
        state.sessions.append(session)
        return session

    return _open


@pytest.fixture
def offline(monkeypatch, store):
    """Everything outside the builders replaced; ``offline.row`` is Auto's row, ``offline.kit`` its brand kit."""
    state = NS(sessions=[], context_calls=[], tools_asked=[], gate=None, row=auto_row(), kit=None, store=store)
    context_service = _context_service(state.context_calls)

    async def _kit(db, workspace_id):
        return state.kit

    monkeypatch.setattr("core.database.database.SessionLocal", _sessions(state))
    monkeypatch.setattr(engine, "ContextService", context_service)
    monkeypatch.setattr(engine, "create_llm_manager", lambda **kwargs: NoModel())
    monkeypatch.setattr("modules.context.ContextService", context_service)
    monkeypatch.setattr("services.proactive.runner.heartbeat_llm", lambda workspace_id, agent_id: NoModel())
    monkeypatch.setattr("services.orchestrator_auto_agent.auto_row", lambda db, workspace_id: state.row)
    monkeypatch.setattr(personality, "load_orchestrator_settings",
                        lambda workspace_id: dict(personality._ORCHESTRATOR_DEFAULTS))
    monkeypatch.setattr(service_module, "StreamingChatService", _light_chat(state))
    monkeypatch.setattr(service_module, "atom_memory_block", _no_memory)
    monkeypatch.setattr(service_module, "todays_line_off_loop", _today)
    monkeypatch.setattr("modules.context.sections.product_facts.product_facts", lambda db, workspace_id: FACTS)
    monkeypatch.setattr("modules.tools.data_routes.with_data_routes", _same_tools)
    monkeypatch.setattr("modules.tools.first_class_tools.with_first_class", lambda tools, *args, **kwargs: tools)
    monkeypatch.setattr(atom_prompt, "time_of_day", lambda: "Good morning")
    monkeypatch.setattr("services.brand_rules.kit_off_loop", _kit)
    monkeypatch.setattr("modules.context.ai_identity_rule.principal_for_turn",
                        lambda db, workspace_id, widget_mode: PUBLIC_NAME)
    monkeypatch.setattr("api.socials_compose.builtin_skills", lambda db: dict(SKILLS))
    return state
