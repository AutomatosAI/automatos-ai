"""Every promoted platform action is callable on a short (ATOM) chat turn.

A promoted action has a schema of its own, but only the pinned ones carry it on a short turn. The
dispatcher's list used to leave all promoted actions out, so one that was not pinned was in neither
place and could not be called. What the workspace's plan turns off is offered in neither. The registry
is the real one; no database, no model.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace as NS

import pytest

import config as settings
from consumers.chatbot import atom_tools as short, service as svc
from modules.context.sections.tools import _pinned_names
from modules.tools import turn_narrowing
from modules.tools.discovery.action_registry import action_is_available, get_action_registry
from modules.tools.first_class_tools import with_first_class


CODE_GRAPH = "platform_codegraph_"        # promoted, not pinned: names in the dispatcher's list
QUERY_DATA = "platform_query_data"        # pinned: a schema of its own


@pytest.fixture(autouse=True)
def stable(monkeypatch):
    monkeypatch.setattr(turn_narrowing, "enum_is_cache_stable", lambda: True)


def _listed(tool):
    return set(tool["function"]["parameters"]["properties"]["action"]["enum"])


def _promoted_for_a_member():
    return {action.name for action in get_action_registry().get_all()
            if action.promoted and not action.admin_only and not action.super_admin_only
            and action_is_available(action)}


def _a_short_turns_dispatcher():
    atom = asyncio.run(short.atom_tools("hello", is_super_admin=False, text_only=False, workspace_id=None))
    (dispatcher,) = atom.tools
    return dispatcher


def test_a_promoted_action_is_in_the_list_or_carries_its_own_schema():
    dispatcher = _a_short_turns_dispatcher()
    own_schema = {tool["function"]["name"] for tool in with_first_class([dispatcher])} - {"platform_execute"}

    assert _promoted_for_a_member() <= _listed(dispatcher) | own_schema
    assert not _listed(dispatcher) & own_schema              # offered once, not twice


def test_a_promoted_action_that_is_not_pinned_is_in_the_list():
    registry = get_action_registry()
    not_pinned = _promoted_for_a_member() - _pinned_names(registry)

    assert not_pinned                                         # else this file proves nothing
    assert not_pinned <= _listed(_a_short_turns_dispatcher())


def test_an_admins_actions_stay_out_of_the_list():
    kept_back = {action.name for action in get_action_registry().get_all()
                 if action.admin_only or action.super_admin_only}

    assert kept_back and not kept_back & _listed(_a_short_turns_dispatcher())


def test_the_fallbacks_own_actions_can_be_named_when_the_ranking_is_the_list(monkeypatch):
    """With no ranking the turn is offered a few fixed actions; the pinned ones among them stay by name."""
    monkeypatch.setattr(turn_narrowing, "enum_is_cache_stable", lambda: False)
    pinned = sorted(_pinned_names(get_action_registry()) & _promoted_for_a_member())[:2]

    assert pinned
    assert _listed(short._dispatcher((pinned, "no ranking", True), False)) == set(pinned)


@pytest.fixture
def offered(monkeypatch):
    """What a short turn's model is offered in a workspace on the plan ``basic``: every name it can call."""
    async def nothing(*_args, **_given):
        return ""

    async def same(tools, *_args):
        return tools

    monkeypatch.setattr(svc, "atom_memory_block", nothing)
    monkeypatch.setattr(svc, "todays_line_off_loop", nothing)
    monkeypatch.setattr(svc, "atom_system_prompt", lambda metadata, **_given: "PROMPT")
    monkeypatch.setattr("modules.context.sections.product_facts.product_facts_off_loop", nothing)
    monkeypatch.setattr("modules.tools.data_routes.with_data_routes", same)
    row = NS(first=lambda: NS(plan="basic"))
    chat = NS(workspace_id="ws", db=NS(query=lambda *_: NS(filter=lambda *_: row)), widget_mode=False,
              prompt_analyzer=NS(convert_to_llm_messages=lambda messages, **_given: messages))

    def names():
        _messages, tools, _none = asyncio.run(svc.StreamingChatService._prepare_atom_path(
            chat, [{"role": "user", "content": "what calls this function?"}],
            NS(agent_id=7, metadata=NS(name="Auto")), NS(orchestrator=None, get_user_name=lambda: None),
            atom_tools=[_a_short_turns_dispatcher()]))
        return _listed(tools[0]) | {tool["function"]["name"] for tool in tools}

    return names


def test_what_the_plan_turns_off_is_offered_neither_in_the_list_nor_on_its_own(offered, monkeypatch):
    def of_the_families(names):
        return {name for name in names if name.startswith(CODE_GRAPH) or name == QUERY_DATA}

    everything = offered()
    assert QUERY_DATA in everything and len(of_the_families(everything)) > 1      # else this proves nothing

    off = json.dumps({"basic": {"families": {"codegraph": False, "nl2sql": False}}})
    monkeypatch.setattr(settings, "PLAN_TIERS", settings.load_plan_tiers(env_override=off))
    left = offered()

    assert of_the_families(left) == set()
    assert "platform_create_task" in left                                         # the rest is still there
