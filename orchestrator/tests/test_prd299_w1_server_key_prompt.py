"""PRD-299 wave 1: what a server key's turn is shown is what a visitor is shown.

The executor refuses a server key's call its scopes do not grant, but the prompt
is no tool call. An agent turn that runs under the server key's mark (on the key's own
turn; since wave 2 the work a key starts runs later with no mark, as the workspace's
own) builds its prompt as a widget turn does:

- the context is a visitor's (ContextService's widget_mode): none of the owner's
  memory, field memory, planning history or standing rules;
- no skills, plugins, onboarding, product facts or connected apps, no owner-facing
  platform skill, and an action catalog of only what the key may call (nothing yet);
- no document names or report counts without a grant.

And it reads only what no team limits and no person keeps (PRD-299 section 5.4, the
rule PRD-274 set for a key and PRD-289 for a room, services.document_key_access): every
document read path narrowed for a room's turn is narrowed for a server key's.

The patterns are tests/test_f155_widget_born_work_remembers_as_a_widget_turn.py,
tests/test_f155_a_widget_turn_gets_no_skills_and_only_its_locked_agents_plugins.py,
tests/test_f155_a_widget_turns_prompt_carries_only_what_its_key_may_read.py and
tests/test_f155_a_widget_turn_is_told_where_it_is.py.
"""
from __future__ import annotations

import asyncio
import re
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from modules.context.sections.base import SectionContext

SCOPES = ("mcp:connect", "agents:read", "documents:read", "memory:read")


def _server_key():
    from core.security.surface import SERVER_KEY, turn_surface

    return turn_surface(SERVER_KEY, SCOPES)


def _both(render):
    """What ``render`` answers on a server key's turn, then on an owner's."""
    with _server_key():
        keyed = render()
    return keyed, render()


# ── the prompt ──────────────────────────────────────────────────────────────

def test_a_context_built_on_a_server_key_turn_is_a_visitors(monkeypatch, mock_db):
    from modules.context.modes import ContextMode
    from modules.context.sections.memory import MemorySection
    from modules.context.sections.tools import ToolsSection
    from modules.context.service import ContextService

    seen = []

    async def _render(self, ctx):
        seen.append(ctx.widget_mode)
        return ""

    monkeypatch.setattr(MemorySection, "render", _render)
    monkeypatch.setattr(ToolsSection, "load_tools", AsyncMock(return_value=([], "auto")))
    agent = NS(id=42, name="Scribe", agent_type="assistant", description="Drafts replies", use_custom_persona=False,
               custom_persona_prompt=None, persona=None, skills=[], team=None)

    def build():
        asyncio.run(ContextService(mock_db).build_context(mode=ContextMode.TASK_EXECUTION, agent=agent,
                                                          workspace_id=str(uuid4()), task_description="Draft it"))

    _both(build)
    assert seen == [True, False]


def _ctx(**fields):
    return SectionContext(agent=NS(id=7, skills=[], team="support"), workspace_id=str(uuid4()),
                          db_session=MagicMock(), **fields)


def _skills(monkeypatch):
    from modules.context.sections.skills import SkillsSection

    monkeypatch.setattr(SkillsSection, "_build", lambda self, ctx: "## Skills\n- platform-management")
    return lambda: asyncio.run(SkillsSection().render(_ctx()))


def _plugins(monkeypatch):
    from modules.context.sections.plugins import PluginsSection

    async def _build(self, ctx):
        return "## Plugins of agent 7"

    monkeypatch.setattr(PluginsSection, "_build", _build)
    return lambda: asyncio.run(PluginsSection().render(_ctx()))


def _onboarding(monkeypatch):
    from modules.context.sections.onboarding import OnboardingSection

    monkeypatch.setattr(OnboardingSection, "_build", AsyncMock(return_value="## Getting started"))
    return lambda: asyncio.run(OnboardingSection().render(_ctx(messages=[{"role": "user", "content": "Start"}])))


def _composio(monkeypatch):
    from modules.context.sections.composio import ComposioSection

    monkeypatch.setattr(ComposioSection, "_build", lambda self, ctx: "## Connected apps\n- Gmail")
    return lambda: asyncio.run(ComposioSection().render(_ctx()))


def _product_facts(monkeypatch):
    from modules.context.sections.product_facts import product_facts

    return lambda: product_facts(None, None)


@pytest.mark.parametrize("section", [_skills, _plugins, _onboarding, _composio, _product_facts])
def test_a_server_key_turn_is_given_none_of_the_owners_sections(monkeypatch, section):
    keyed, owner = _both(section(monkeypatch))
    assert keyed == "" and owner != ""


def test_a_server_key_turn_is_not_told_the_owners_platform_skill():
    from modules.context.sections.identity import WIDGET_CHAT_NOTE, IdentitySection

    ctx = SectionContext(agent=NS(id=7, name="Club Concierge", description="Answers members' questions.",
                                  use_custom_persona=False, custom_persona_prompt=None, persona=None),
                         workspace_id="ws-1", kwargs={"personality": True, "orchestrator_settings": {"tone": "warm"}})
    keyed, owner = _both(lambda: asyncio.run(IdentitySection().render(ctx)))
    for line in ("## Platform Skill", "## Memory — What to Remember"):
        assert line not in keyed and line in owner
    assert WIDGET_CHAT_NOTE.strip() not in keyed  # it is not a website visitor's chat either
    assert "Answers members' questions." in keyed


def test_a_server_key_turns_catalog_lists_nothing_it_may_not_call():
    from modules.context.sections.platform_actions import PlatformActionsSection

    from core.security.server_key_scopes import allowed_actions

    def named(text):
        return set(re.findall(r"`(platform_[a-z_]+)`", text)) - {"platform_execute"}

    ctx = SectionContext(agent=NS(id=7), workspace_id=str(uuid4()), context_mode="chatbot")
    keyed, owner = _both(lambda: asyncio.run(PlatformActionsSection().render(ctx)))
    assert named(keyed) <= allowed_actions(SCOPES)  # never the widget's tools, never the owner's catalogue
    assert bool(keyed) == bool(allowed_actions(SCOPES))  # and a key that is granted none is told of none
    assert named(owner) - allowed_actions(SCOPES)


def test_a_server_key_turn_is_not_given_the_owners_standing_rules(monkeypatch):
    from consumers.chatbot import knowledge_prefetch as kp

    asked = []

    async def _owners_rules(workspace_id, *, viewer_subject_id, widget_mode):
        asked.append(widget_mode)
        return NS(block=lambda: "", stated=[])

    monkeypatch.setattr("modules.context.sections.memory.owners_rules", _owners_rules)
    _both(lambda: asyncio.run(kp._rules_first("ws-1", "user_owner", [], [], "## Found")))
    assert asked == [True, False]


def test_a_server_key_turn_reads_the_graph_only_with_a_grant(monkeypatch):
    import networkx as nx

    from modules.context.sections.graph_context import GraphSection

    loads = []

    async def _load(workspace_id):
        loads.append(workspace_id)
        return nx.Graph()

    monkeypatch.setattr("modules.knowledge.graph_service.get_graph_service", lambda: NS(load_graph=_load))
    ctx = _ctx(messages=[{"role": "user", "content": "What is the margin target?"}])
    keyed, _owner = _both(lambda: asyncio.run(GraphSection().render(ctx)))
    assert keyed == "" and len(loads) == 1  # only the owner's turn read the graph


# ── what it reads: only what no team limits and no person keeps ─────────────

def test_a_server_key_turns_inventory_names_no_document_and_counts_no_report():
    from modules.context.sections.documents_inventory import _documents_held, _key_may
    from services.document_key_access import REACHABLE_WHERE

    def held():
        db = MagicMock()
        db.execute.return_value.fetchall.return_value = [(True, 2)]
        return _documents_held(db, uuid4()), " ".join(str(call.args[0]) for call in db.execute.call_args_list)

    (keyed, keyed_sql), (owner, owner_sql) = _both(held)
    assert keyed is None and owner == "2 reports its agents saved"
    assert REACHABLE_WHERE in keyed_sql and REACHABLE_WHERE not in owner_sql
    assert _both(lambda: _key_may("documents:read")) == (False, True)


def test_a_server_key_turns_searches_read_only_what_no_one_limits():
    from modules.rag.retrieval_filters import build_retrieval_filters, scope_where_clause
    from services.document_key_access import REACHABLE_WHERE, narrowed

    def scope():
        filters = build_retrieval_filters(workspace_id=str(uuid4()), team="support")
        return filters.shared_only, REACHABLE_WHERE in scope_where_clause(filters), narrowed(None)

    assert _both(scope) == ((True, True, True), (False, False, False))


def test_a_server_key_turns_knowledge_items_are_only_the_shared():
    from modules.rag.services.multimodal_knowledge_tools import ROOM_ITEMS_CLAUSE, MultimodalKnowledgeTools

    tools = MultimodalKnowledgeTools(db_session=None)
    keyed, owner = _both(lambda: tools._scope(str(uuid4()))[0])
    assert ROOM_ITEMS_CLAUSE in keyed and ROOM_ITEMS_CLAUSE not in owner


def test_a_server_key_turn_sees_the_graph_a_room_sees(monkeypatch):
    import networkx as nx

    from modules.knowledge import graph_service

    shown = nx.Graph()
    monkeypatch.setattr("modules.knowledge.room_graph.room_view", lambda graph: shown)
    whole = nx.Graph()
    whole.add_node("margin-target")
    keyed, owner = _both(lambda: graph_service.team_filtered_view(whole, None))
    assert keyed is shown and owner is whole


def test_a_server_key_turns_passages_and_pins_are_only_the_shared(monkeypatch):
    from modules.rag import pinned_context, room_documents

    monkeypatch.setattr(room_documents, "_narrowed", AsyncMock(return_value=[]))
    monkeypatch.setattr("modules.rag.retrieval_filters.allowed_document_ids", lambda db, ids, filters: set())

    async def _expand(self, candidates, expand_window=1, workspace_id=None):
        return candidates

    expand = room_documents.keeps_a_rooms_documents(_expand)
    candidates = [{"metadata": {"document_id": 3}}]
    keyed, owner = _both(lambda: asyncio.run(expand(NS(), candidates, workspace_id=str(uuid4()))))
    assert keyed == [] and owner == candidates

    rows = [NS(document_id=3)]
    keyed, owner = _both(lambda: pinned_context._readable_here(MagicMock(), rows, uuid4()))
    assert keyed == [] and owner == rows
