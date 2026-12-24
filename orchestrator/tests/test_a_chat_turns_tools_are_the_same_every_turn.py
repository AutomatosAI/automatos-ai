"""A chat's tools do not change with what each message asks.

The tools lead the request, so one more or one less makes the provider read everything after them
(the system prompt, the history) again at full price. The intent router dropped some on a greeting,
others on a search, others on a question about data.

What the router would offer on any turn is now offered on every one. A tool it offers only when a
message calls for it (the database ones, a command, a web request) still comes only then, last.
"""
from __future__ import annotations

import asyncio

import pytest

from config import config
from modules.context.sections.tools import ToolLoadingStrategy, ToolsSection


def _tool(name, description=""):
    return {"type": "function", "function": {
        "name": name, "description": description, "parameters": {"type": "object", "properties": {}}}}


ONLY_WHEN_ASKED = ["query_database", "smart_query_database", "execute_command", "ssh_execute", "http_request"]
EVERY_TURN = ["platform_execute", "search_knowledge", "composio_execute", "generate_document",
              "platform_find_tools", "platform_some_later_action"]
SURFACE = [_tool(name) for name in [*EVERY_TURN[:2], *ONLY_WHEN_ASKED, *EVERY_TURN[2:]]]

GREETING = "hello"
FACT = "what is a flat white"
SEARCH = "search our documents for the refund policy"
CREATION = "create a pdf invoice"
DATA = "how many orders did we have in total"


@pytest.fixture(autouse=True)
def _dials(monkeypatch):
    monkeypatch.setattr(config, "TOOL_ENUM_CACHE_STABLE", True)
    monkeypatch.setattr(config, "TOOL_ROUTING_GRAPH", False)


def _offered(question, **kwargs):
    """The names offered for ``question``. No database session: no data route joins the surface."""
    tools, choice = asyncio.run(ToolsSection().load_tools(
        agent_id=None, workspace_id="ws-1", strategy=ToolLoadingStrategy.FILTERED, db_session=None,
        query=question, prebuilt_tools=[dict(tool) for tool in SURFACE], **kwargs))
    return [tool["function"]["name"] for tool in tools], choice


@pytest.mark.parametrize("question", [GREETING, FACT, SEARCH, CREATION])
def test_every_kind_of_message_is_offered_the_same_tools(question):
    names, choice = _offered(question)
    assert names == EVERY_TURN
    assert choice != "none"


def test_a_question_about_data_adds_its_tool_after_the_ones_every_turn_has():
    names, _choice = _offered(DATA)
    assert names[:len(EVERY_TURN)] == EVERY_TURN
    assert names[len(EVERY_TURN):] == ["smart_query_database"]


def test_a_tool_named_by_the_turns_hints_is_still_reached():
    names, choice = _offered(FACT, tool_hints=["ssh"])
    assert names == [*EVERY_TURN, "ssh_execute"]
    assert choice == "auto"


def test_a_small_server_of_your_own_is_sent_only_what_the_message_needs():
    names, _choice = _offered(GREETING, own_server=True)
    assert names == [name for name in EVERY_TURN if name.startswith("platform_")]


def test_a_tool_block_that_may_change_is_filtered_as_before(monkeypatch):
    monkeypatch.setattr(config, "TOOL_ENUM_CACHE_STABLE", False)
    names, _choice = _offered(GREETING)
    assert names == [name for name in EVERY_TURN if name.startswith("platform_")]


def test_the_dispatcher_alone_still_lists_a_promoted_action_with_no_tool_of_its_own(monkeypatch):
    """The dispatcher-only load attaches the pinned actions and nothing else that is promoted, so
    the others are reached by name or not at all."""
    from modules.tools.discovery.action_registry import get_action_registry
    import modules.tools.tool_router as tool_router

    async def _ranked(query, is_admin, is_super_admin, **_scope):
        return ["platform_list_tasks"], "ranked", False

    monkeypatch.setattr(tool_router, "_narrow_dispatcher_actions_async", _ranked)
    tools, _choice = asyncio.run(ToolsSection().load_tools(
        agent_id=None, workspace_id="ws-1", strategy=ToolLoadingStrategy.DISPATCHER_ONLY, db_session=None,
        query="look at the board"))
    listed = set(tools[0]["function"]["parameters"]["properties"]["action"]["enum"])
    attached = {tool["function"]["name"] for tool in tools[1:]}

    pins = tool_router._promotion_pins()
    promoted = {action.name for action in get_action_registry().get_all() if action.promoted}
    assert "workspace_read_file" in listed and "workspace_read_file" in promoted - pins
    assert attached and not attached & listed
