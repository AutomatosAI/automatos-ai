"""PRD-289 §5.11: in a room's later run every tool is refused unless it is known to only read.

The seam is ``UnifiedToolExecutor.execute_tool``, the one every tool call passes
(``modules.tools.discovery.later_run_tools``). In a later run a tool runs only when it is a platform action (the
platform executor then judges it by ``READ_IN_A_LATER_RUN``: ``test_prd289_room_later_runs_read_only``) or is on
the short list of tools whose reads are narrowed to the room. Every family the executor routes is walked here, so
a family added later is refused in a later run until someone lists it. A room's live turn and every turn outside a room run as before.

No database: the seam is called on an executor whose routes are recorded. Not run locally: CI is the first run.
"""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest

from core.security.room_turn import RoomTurn, room_turn
from modules.tools.discovery.later_run_tools import READS_NARROWED_TO_THE_ROOM, known_to_only_read
from modules.tools.discovery.room_reads import LATER_READS_ONLY
from modules.tools.execution.unified_executor import TOOL_ALIASES, UnifiedToolExecutor

ROOM_ID = "5d1c2f9e-0000-4000-8000-000000000291"
LIVE = RoomTurn(room_id=ROOM_ID, workspace_id="ws-1", asker_id=9, agent_id=42)
LATER = RoomTurn(room_id=ROOM_ID, workspace_id="ws-1", asker_id=9, agent_id=42, later=True)
LISTED = {"semantic_search", "search_multimodal", "search_tables", "search_images", "search_formulas"}
# The families execute_tool routes besides its route table: app actions (per-action names, the legacy dispatcher,
# the router meta-tools), the workspace's files, a partner pack's tool, and the F088 aliases.
OTHER_FAMILIES = ["GMAIL_SEND_EMAIL", "GMAIL_FETCH_EMAILS", "COMPOSIO_SEARCH_WEB", "composio_execute",
                  "composio_execute_tool", "composio_search_tools", "workspace_read_file", "workspace_write_file",
                  "acme__get_orders", *TOOL_ALIASES]


def _every_routed_tool() -> list:
    executor = UnifiedToolExecutor(db_session=None)
    return sorted({*executor.tool_routes, *OTHER_FAMILIES})


def test_the_list_is_short_named_and_each_is_a_routed_read():
    assert READS_NARROWED_TO_THE_ROOM == LISTED
    assert LISTED <= set(UnifiedToolExecutor(db_session=None).tool_routes)
    assert "search_knowledge" not in LISTED  # its past_work scope reads the board, which no room rule narrows


@pytest.mark.parametrize("tool", _every_routed_tool())
def test_every_tool_family_is_refused_in_a_later_run_unless_it_is_listed(tool):
    resolved = TOOL_ALIASES.get(tool, tool)
    assert known_to_only_read(tool) is (resolved in LISTED or resolved.startswith("platform_"))
    if tool in {"create_pdf", "create_docx", "create_xlsx", "create_pptx", "generate_document", "query_database",
                "smart_query_database", "write_file", "delete_file", "execute_command", "http_request",
                "ssh_execute", "composio_execute", "GMAIL_SEND_EMAIL", "acme__get_orders", "search_knowledge",
                "workspace_write_file"}:
        assert not known_to_only_read(tool)


def test_platform_actions_are_left_to_the_platform_executor():
    assert known_to_only_read("platform_list_agents") and known_to_only_read("platform_execute")
    assert known_to_only_read("search_documents")  # an alias of platform_search_documents


def test_a_name_that_is_not_text_is_refused():
    assert not known_to_only_read(None) and not known_to_only_read(42)


@pytest.fixture
def executor(monkeypatch):
    """An executor whose policy gate and partner seam are recorded: anything past the refusal reaches them."""
    import modules.tools.partner.runner as partner_runner

    reached = AsyncMock(return_value=None)
    monkeypatch.setattr(partner_runner, "_resolved_for", reached)
    unified = UnifiedToolExecutor(db_session=None)
    gate = []

    def _gate(tool_name, parameters, **kw):
        gate.append(tool_name)
        return {"success": False, "error": "stopped at the gate", "tool": tool_name}

    monkeypatch.setattr(unified, "_policy_gate_check", _gate)
    monkeypatch.setattr(unified, "_widget_gate", lambda *a, **kw: None)
    unified.reached, unified.gate = reached, gate
    return unified


def _run(executor, mark, tool, params=None):
    with room_turn(mark):
        return asyncio.run(executor.execute_tool(tool, params or {"query": "launch"}, agent_id=42,
                                                 workspace_id="ws-1", caller_context={}))


@pytest.mark.parametrize("tool", ["create_pdf", "generate_document", "query_database", "GMAIL_SEND_EMAIL",
                                  "acme__get_orders", "search_knowledge", "workspace_read_file"])
def test_a_tool_not_known_to_only_read_is_refused_before_anything_routes_it(executor, tool):
    answer = _run(executor, LATER, tool)

    assert answer == {"success": False, "error": LATER_READS_ONLY, "tool": tool}
    executor.reached.assert_not_called()
    assert executor.gate == []


def _seam():
    """The seam around a recorded ``execute_tool``: the tools that got past it."""
    from modules.tools.discovery.later_run_tools import reads_only_in_a_later_run

    passed = []

    async def execute_tool(self, tool_name, parameters, agent_id=0, tenant_id=None, workspace_id=None,
                           trace_id=None, caller_context=None):
        passed.append(tool_name)
        return {"success": True}

    return reads_only_in_a_later_run(execute_tool), passed


def _through(seam, mark, tool):
    with room_turn(mark):
        return asyncio.run(seam(None, tool, {"query": "launch"}, agent_id=42, workspace_id="ws-1"))


@pytest.mark.parametrize("tool", ["semantic_search", "search_tables", "platform_list_agents", "platform_execute"])
def test_a_listed_read_or_a_platform_action_goes_on_in_a_later_run(tool):
    seam, passed = _seam()

    assert _through(seam, LATER, tool) == {"success": True} and passed == [tool]


@pytest.mark.parametrize("mark", [LIVE, None], ids=["a room's live turn", "outside a room"])
def test_a_live_turn_and_a_turn_outside_a_room_run_as_before(mark):
    seam, passed = _seam()

    assert _through(seam, mark, "create_pdf") == {"success": True} and passed == ["create_pdf"]
