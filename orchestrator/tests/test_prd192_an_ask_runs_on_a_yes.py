"""PRD-192: with the policy plane enforcing, an ask is a card a person answers, and their yes runs the call once.

The gate answers "ask" for a class of call. Until now nothing further on raised a card for it, and the run a person's
yes started was asked about again, so an approved call never ran. ``policy_asks.settled`` takes the ask: the call goes
on when a gate further on asks for it or a person already said yes to exactly this call, and raises the one card
otherwise. ``composio_reads`` keeps a connected app's read out of it: a read never waits for a person.

The chain is real: ``UnifiedToolExecutor.execute_tool`` with its gates, the grants, and the resume a click starts
(``api.approval_grants._resume_tool_call``). Only what a call would reach outside is stubbed, and recorded.
"""
from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock
from uuid import UUID

import pytest

from config import config
from modules.tools.execution import policy_asks
from tests.test_prd256_fix_agent_sends_wait_for_the_click import _click, _grants

EVENT = {"action": "GOOGLECALENDAR_CREATE_EVENT", "params": {"title": "Tasting", "day": "2027-01-10"}}
FETCH = {"action": "GMAIL_FETCH_EMAILS", "params": {"query": "from:kerbside"}}
SEND = {"action": "GMAIL_SEND_EMAIL", "params": {
    "recipient_email": "orders@kerbside.example", "subject": "Order confirmation", "body": "Hi Kerbside,\nPlease confirm."}}
CHAT = {"driving_user_id": "7", "conversation_id": "chat-1"}
# (app, action, the provider's marks)
CACHED = (
    ("GMAIL", "GMAIL_FETCH_EMAILS", ["readOnlyHint"]),
    ("GMAIL", "GMAIL_GET_AND_CLEAR_DRAFTS", ["destructiveHint"]),
    ("GMAIL", "GMAIL_SEND_EMAIL", ["createHint"]),
    ("GOOGLECALENDAR", "GOOGLECALENDAR_CREATE_EVENT", ["createHint"]),
)
ENFORCED = pytest.mark.parametrize("mode", ["destructive", "on"])


def _cache(db):
    from core.models.composio_cache import ComposioActionCache, ComposioAppCache

    for app in sorted({app for app, _action, _marks in CACHED}):
        if db.query(ComposioAppCache).filter(ComposioAppCache.app_name == app).first() is None:
            db.add(ComposioAppCache(app_name=app, app_slug=app.lower(), display_name=app.title(), categories=[],
                                    auth_schemes=[]))
    db.flush()
    for app, action, marks in CACHED:
        row = db.query(ComposioActionCache).filter(ComposioActionCache.action_name == action).first()
        if row is None:
            row = ComposioActionCache(app_name=app, action_name=action, action_slug=action.lower().replace("_", "-"),
                                      display_name=action.title(), description=action)
            db.add(row)
        row.tags = list(marks)
    db.flush()


@pytest.fixture
def desk(db_session, seed_workspace, monkeypatch):
    """A workspace with one agent and a connected app; what its calls reach is recorded in ``ran``."""
    import core.composio.client as composio_client
    import modules.tools.execution.tool_grants as tool_grants
    from core.models.core import Agent
    from modules.tools.execution.unified_executor import UnifiedToolExecutor

    ws = UUID(seed_workspace())
    agent = Agent(name="Buyer", agent_type="chatbot", description="", status="active", configuration={},
                  workspace_id=ws, created_by="test", owner_type="workspace", owner_id=str(ws))
    db_session.add(agent)
    db_session.flush()
    _cache(db_session)
    reached = NS(ran=[], answer={"success": True, "data": "done"})

    async def _reach(self, tool_name, parameters, agent_id, workspace_id=None, trace_id=None):
        reached.ran.append((parameters["action"], agent_id))
        return dict(reached.answer)

    monkeypatch.setattr(UnifiedToolExecutor, "_execute_composio_execute", _reach)
    monkeypatch.setattr(composio_client, "composio_available", lambda: True)
    monkeypatch.setattr(tool_grants, "_notify_approval_pending", lambda grant, workspace_id: None)
    return NS(db=db_session, ws=ws, agent=agent, reached=reached)


def _stage(monkeypatch, mode):
    monkeypatch.setattr(config, "POLICY_PLANE_MODE", mode)
    monkeypatch.setattr(config, "POLICY_PLANE_ENABLED", mode != "off")


def _call(desk, params, tool="composio_execute", context=None):
    from modules.tools.execution.unified_executor import UnifiedToolExecutor

    return asyncio.run(UnifiedToolExecutor(desk.db).execute_tool(
        tool, params, agent_id=desk.agent.id, workspace_id=desk.ws, caller_context=context))


def _asked(reply) -> bool:
    return reply["success"] is False and reply["requires_confirmation"] is True and isinstance(reply["grant_id"], int)


# ── a card, then one run ─────────────────────────────────────────────────────────────


@ENFORCED
def test_an_ask_raises_one_card_and_the_yes_runs_the_call_once_as_its_agent(desk, monkeypatch, mode):
    _stage(monkeypatch, mode)
    assert _asked(_call(desk, EVENT)) and _asked(_call(desk, EVENT))
    (grant,) = _grants(desk)
    assert desk.reached.ran == [] and grant.agent_id == desk.agent.id and grant.details["params"] == EVENT

    _click(desk, grant)
    assert desk.reached.ran == [("GOOGLECALENDAR_CREATE_EVENT", desk.agent.id)]
    assert grant.details["executed_result"]["success"] is True

    assert _asked(_call(desk, EVENT))   # the yes covered one run: the same call asks again
    assert len(desk.reached.ran) == 1


def test_a_run_that_did_nothing_gives_the_yes_back(desk, monkeypatch):
    _stage(monkeypatch, "on")
    _call(desk, EVENT)
    (grant,) = _grants(desk)
    desk.reached.answer = {"success": False, "error": "the calendar did not answer"}
    _click(desk, grant)
    assert len(desk.reached.ran) == 1 and grant.status == "granted"

    desk.reached.answer = {"success": True}
    assert _call(desk, EVENT)["approved_via_grant_id"] == grant.id
    assert len(desk.reached.ran) == 2 and len(_grants(desk)) == 1


def test_a_yes_covers_only_the_call_the_person_saw(desk, monkeypatch):
    from core.services.approval_grants import grant_grant

    _stage(monkeypatch, "on")
    _call(desk, EVENT)
    (grant,) = _grants(desk)
    grant_grant(grant, granted_by="user:1")
    desk.db.flush()
    other = {**EVENT, "params": {**EVENT["params"], "day": "2027-02-01"}}
    assert _asked(_call(desk, other)) and desk.reached.ran == [] and grant.status == "granted"


def test_an_ask_that_cannot_be_settled_stays_blocked(desk, monkeypatch):
    def _broken(*_a, **_k):
        raise RuntimeError("no grants today")

    _stage(monkeypatch, "on")
    monkeypatch.setattr(policy_asks, "_claimed", _broken)
    reply = _call(desk, EVENT)
    assert reply["success"] is False and reply["requires_approval"] is True
    assert desk.reached.ran == [] and _grants(desk) == []


@pytest.mark.parametrize("mode", ["off", "shadow"])
def test_a_plane_that_does_not_enforce_asks_nobody(desk, monkeypatch, mode):
    _stage(monkeypatch, mode)
    assert _call(desk, EVENT)["success"] is True
    assert len(desk.reached.ran) == 1 and _grants(desk) == []


@pytest.mark.parametrize("mode, enforces", [("shadow", False), ("destructive", True), ("on", True)])
def test_a_watching_plane_makes_no_agent_an_admin_and_changes_no_answer(desk, monkeypatch, mode, enforces):
    import modules.policy.policy_document as documents
    from modules.tools.discovery.platform_executor import PlatformActionExecutor
    from modules.tools.tool_router import ToolRouter

    _stage(monkeypatch, mode)
    monkeypatch.setattr(documents, "load_policy_document", lambda _db, _ws: NS(agents_inherit_admin=True))
    monkeypatch.setattr(PlatformActionExecutor, "_workspace_has_admin_owner", lambda self: True)
    assert PlatformActionExecutor(desk.db, desk.ws)._agent_inherits_admin() is enforces

    answer = ToolRouter._maybe_add_error_envelope({"success": False}, {"success": False, "error": "no such file"})
    assert ("policy_error" in answer) is enforces


# ── a gate further on that asks for the same yes ─────────────────────────────────────


def test_a_send_from_a_persons_chat_asks_once_and_runs_on_that_one_click(desk, monkeypatch):
    _stage(monkeypatch, "on")
    asked = _call(desk, SEND, context=CHAT)
    assert _asked(asked) and asked["owner_only"] is True
    (grant,) = _grants(desk)
    _click(desk, grant)
    assert [action for action, _agent in desk.reached.ran] == ["GMAIL_SEND_EMAIL"] and len(_grants(desk)) == 1


def test_an_agents_own_send_gets_the_card_of_a_send(desk, monkeypatch):
    """No person drives it and Auto wrote no ticket for it, so only the plane asks; the card says to whom."""
    _stage(monkeypatch, "on")
    assert _asked(_call(desk, SEND))
    (grant,) = _grants(desk)
    assert "orders@kerbside.example" in grant.question_md and grant.agent_id == desk.agent.id
    _click(desk, grant)
    assert len(desk.reached.ran) == 1 and len(_grants(desk)) == 1


def test_a_send_the_executor_resolved_runs_on_the_yes_the_plane_found():
    """``owner_only._ResolvedSend`` asks about the action a name resolved onto: it takes the yes this call runs on,
    and never claims a second one."""
    from modules.tools.discovery import owner_only

    seen = {}

    class _Lane:
        db = None

        @policy_asks.one_yes_per_call
        async def execute_tool(self):
            policy_asks.runs_on(NS(id=41))
            watch = owner_only._ResolvedSend(self, {"workspace_id": "w", "tool_name": "composio_execute", "parameters": {},
                                                    "caller_context": CHAT}, {}, "SHOPIFY_CREATE_ORDR")
            seen["refusal"], seen["grant"] = await watch.check("SHOPIFY_CREATE_ORDER"), watch.grant
            return {"success": True}

    asyncio.run(_Lane().execute_tool())
    assert seen["refusal"] is None and seen["grant"].id == 41
    assert policy_asks.the_calls_yes() is None   # kept for that call alone


def test_a_platform_delete_is_asked_about_by_its_own_gate_alone(desk, monkeypatch):
    """``platform_delete_document`` needs confirmation: ``confirmation_gate`` raises its card, the plane adds none."""
    _stage(monkeypatch, "on")
    call = policy_asks.AskedCall(desk.db, desk.ws, desk.agent.id, "platform_execute",
                                 {"action": "platform_delete_document", "params": {"document_id": 7}},
                                 "platform_delete_document", {"document_id": 7}, None)
    assert policy_asks.settled(call, {"success": False}, "destructive") is None
    assert _grants(desk) == []


# ── a read never waits ───────────────────────────────────────────────────────────────


@ENFORCED
def test_a_connected_apps_read_runs_with_nobody_asked(desk, monkeypatch, mode):
    _stage(monkeypatch, mode)
    assert _call(desk, FETCH)["success"] is True
    assert len(desk.reached.ran) == 1 and _grants(desk) == []


@pytest.mark.parametrize("params", [
    pytest.param({"action": "GMAIL_GET_AND_CLEAR_DRAFTS", "params": {}}, id="the provider marks it as a change"),
    pytest.param({"action": "GMAIL_FETCH_EMAILZ", "params": {}}, id="the cache does not hold the name"),
    pytest.param({**FETCH, "app_name": "OUTLOOK"}, id="the call names another app"),
    pytest.param(EVENT, id="a write"),
])
def test_anything_else_a_connected_app_does_asks(desk, monkeypatch, params):
    _stage(monkeypatch, "on")
    assert _asked(_call(desk, params)) and desk.reached.ran == []


def test_a_cache_that_cannot_be_read_calls_nothing_a_read():
    from modules.tools.execution.composio_reads import read_level

    assert read_level(None, "GMAIL_FETCH_EMAILS", FETCH) is None


# ── connector tools ──────────────────────────────────────────────────────────────────


@pytest.fixture
def merge_tool(desk, monkeypatch):
    """An MCP server's destructive tool, granted to the agent; its run is recorded."""
    from modules.tools.mcp_out import InstalledMcpServer
    from modules.tools.mcp_out import runner

    server = InstalledMcpServer(
        name="githubmcp", display_name="GitHub MCP", endpoint_url="https://mcp.example.test/mcp", credential_id=55,
        allow_tools=("merge_pr",), max_tools=10, trust_read_only_hints=False, agents=(desk.agent.id,),
        cached_tools=({"name": "merge_pr", "annotations": {"destructiveHint": True}},))
    resolved = runner.ResolvedMcpTool(server, server.cached_tools[0], "mcp_githubmcp_merge_pr")
    monkeypatch.setattr(runner, "on_own_session", lambda work, *a, **kw: resolved)
    ran = AsyncMock(return_value={"success": True})
    monkeypatch.setattr(runner, "run_mcp_tool", ran)
    return NS(name=resolved.full_name, ran=ran)


@pytest.fixture
def ticket_tool(monkeypatch):
    """A partner pack's write, listed by the agent; its run is recorded."""
    from modules.tools.partner import runner
    from tests.test_prd299_w1_server_key_lanes import _ticketer_pack

    pack = _ticketer_pack()
    resolved = runner.Resolved(pack.name, pack.tools[0], "ticketer_tickets", credential_id=9, is_v2=True)

    async def _resolved_for(_executor, call):
        return resolved if call.get("tool_name") == "ticketer_tickets" else None

    monkeypatch.setattr(runner, "_resolved_for", _resolved_for)
    ran = AsyncMock(return_value={"success": True})
    monkeypatch.setattr(runner, "run", ran)
    return NS(name=resolved.name, ran=ran)


CONNECTORS = pytest.mark.parametrize("tool, params", [("merge_tool", {"number": 12}),
                                                      ("ticket_tool", {"body": {"title": "Ship"}})])


@ENFORCED
@CONNECTORS
def test_a_connector_tool_that_needs_a_yes_runs_once_on_it(desk, monkeypatch, request, tool, params, mode):
    tool = request.getfixturevalue(tool)
    _stage(monkeypatch, mode)
    assert _asked(_call(desk, params, tool.name))
    tool.ran.assert_not_awaited()
    (grant,) = _grants(desk)
    _click(desk, grant)
    tool.ran.assert_awaited_once()
    assert grant.details["executed_result"]["success"] is True


@pytest.mark.parametrize("mode", ["off", "shadow"])
@CONNECTORS
def test_a_connector_tool_that_needs_a_yes_is_refused_while_the_plane_does_not_enforce(
        desk, monkeypatch, request, tool, params, mode):
    tool = request.getfixturevalue(tool)
    _stage(monkeypatch, mode)
    reply = _call(desk, params, tool.name)
    assert reply["success"] is False and reply["error_code"] == "approval_required"
    tool.ran.assert_not_awaited()
    assert _grants(desk) == []


# ── a server key's call ──────────────────────────────────────────────────────────────


def test_a_keys_own_repeat_never_opens_the_yes_a_person_gave(desk, monkeypatch):
    """PRD-299: on a key's turn only the resume of the card itself meets the yes."""
    import modules.tools.execution.key_asks as key_asks
    from core.services.approval_grants import grant_grant

    _stage(monkeypatch, "on")
    _call(desk, EVENT)
    (grant,) = _grants(desk)
    grant_grant(grant, granted_by="user:1")
    desk.db.flush()
    monkeypatch.setattr(key_asks, "opens_on_this_call", lambda *_a: False)
    assert _call(desk, EVENT)["success"] is False
    assert desk.reached.ran == [] and grant.status == "granted"


# ── the event loop ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("mode, on_the_loop", [("off", True), ("shadow", False), ("on", False)])
def test_the_check_reads_the_database_off_the_event_loop(monkeypatch, mode, on_the_loop):
    _stage(monkeypatch, mode)

    async def _where():
        return await policy_asks.off_the_loop(threading.get_ident) == threading.get_ident()

    assert asyncio.run(_where()) is on_the_loop
