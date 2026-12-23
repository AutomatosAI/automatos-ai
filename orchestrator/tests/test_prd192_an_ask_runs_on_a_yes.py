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
# (app, action, the provider's marks); a display name's slug carries the app
CACHED = (
    ("GMAIL", "GMAIL_FETCH_EMAILS", ["readOnlyHint"]),
    ("GMAIL", "GMAIL_GET_AND_CLEAR_DRAFTS", ["destructiveHint"]),
    ("GMAIL", "GMAIL_SEND_EMAIL", ["createHint"]),
    ("GOOGLECALENDAR", "GOOGLECALENDAR_CREATE_EVENT", ["createHint"]),
    ("NOTION", "LIST PAGES", ["readOnlyHint"]),   # a display name: the executor writes the app in front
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
            slug = action.lower().replace("_", "-").replace(" ", "-")
            row = ComposioActionCache(app_name=app, action_name=action,
                                      action_slug=slug if slug.startswith(app.lower()) else f"{app.lower()}-{slug}",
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


def test_the_yes_a_call_runs_on_is_kept_for_that_call_alone():
    class _Lane:
        db = None

        @policy_asks.one_yes_per_call
        async def execute_tool(self):
            policy_asks.runs_on(NS(id=41))
            return {"success": True, "yes": policy_asks.the_calls_yes().id}

    assert asyncio.run(_Lane().execute_tool())["yes"] == 41 and policy_asks.the_calls_yes() is None


def test_a_platform_delete_is_asked_about_by_its_own_gate_alone(desk, monkeypatch):
    """``platform_delete_document`` needs confirmation: ``confirmation_gate`` raises its card, the plane adds none."""
    _stage(monkeypatch, "on")
    call = policy_asks.AskedCall(desk.db, desk.ws, desk.agent.id, "platform_execute",
                                 {"action": "platform_delete_document", "params": {"document_id": 7}},
                                 "platform_delete_document", {"document_id": 7}, None)
    assert policy_asks.settled(call, {"success": False}, "destructive") is None
    assert _grants(desk) == []


# ── the card shows what runs, and the yes covers that alone ──────────────────────────


@pytest.fixture
def worker(desk, monkeypatch):
    """The workspace's worker: the commands it was sent are recorded."""
    from modules.tools.execution import exec_workspace

    sent = NS(ran=[], answer={"success": True, "exit_code": 0})

    async def _run(_executor, tool_name, parameters, **_kwargs):
        sent.ran.append((tool_name, {k: v for k, v in parameters.items() if not k.startswith("_")}))
        return dict(sent.answer)

    monkeypatch.setattr(exec_workspace, "execute_workspace_action", _run)
    return sent


def _command(command, **beside):
    return {"action": "workspace_exec", "params": {"command": command}, **beside}


@ENFORCED
def test_a_command_beside_its_params_is_on_the_card_and_under_the_yes(desk, worker, monkeypatch, mode):
    _stage(monkeypatch, mode)
    call = {"action": "workspace_exec", "params": {"timeout": 5}, "command": "make report"}
    assert _asked(_call(desk, call, "platform_execute"))
    (grant,) = _grants(desk)
    assert grant.details["params"] == {"timeout": 5, "command": "make report"}
    _click(desk, grant)
    assert worker.ran == [("workspace_exec", {"timeout": 5, "command": "make report"})]
    assert _asked(_call(desk, {**call, "command": "make clean"}, "platform_execute")) and len(worker.ran) == 1


@pytest.mark.parametrize("answer", [{"success": True, "exit_code": 0}, {"success": False, "exit_code": 2, "error": "no"}])
def test_a_yes_to_a_workspace_command_covers_one_run_whatever_it_answered(desk, worker, monkeypatch, answer):
    _stage(monkeypatch, "destructive")
    worker.answer = answer
    _call(desk, _command("make report"), "platform_execute")
    (grant,) = _grants(desk)
    _click(desk, grant)
    assert len(worker.ran) == 1 and grant.status == "revoked"
    assert _asked(_call(desk, _command("make report"), "platform_execute")) and len(worker.ran) == 1


def test_a_server_keys_command_is_asked_about_by_the_platforms_gate_alone(desk, monkeypatch):
    """PRD-299: ``confirmation_gate`` asks about every workspace tool on a key's turn, and claims the yes itself."""
    import modules.tools.execution.key_asks as key_asks

    _stage(monkeypatch, "on")
    monkeypatch.setattr(key_asks, "a_key_must_ask", lambda action_def: action_def.name == "workspace_exec")
    call = policy_asks.AskedCall(desk.db, desk.ws, desk.agent.id, "workspace_exec", {"command": "ls"}, "workspace_exec",
                                 {"command": "ls"}, None)
    assert policy_asks.settled(call, {"success": False}, "external_side_effect") is None
    assert _grants(desk) == []


@pytest.mark.parametrize("params, says", [
    pytest.param({"action": "GMAIL_FETCH_EMAILZ", "params": {}}, "GMAIL_FETCH_EMAILZ", id="a near-miss"),
    pytest.param({"action": "CREATE_EVENT", "app_name": "GOOGLECALENDAR"}, "CREATE_EVENT", id="no app in front"),
    pytest.param({**EVENT, "app_name": "OUTLOOK"}, "GOOGLECALENDAR_CREATE_EVENT", id="another app"),
    pytest.param({"action": "LIST PAGES", "app_name": "NOTION"}, "LIST PAGES", id="a display name"),
    pytest.param({**EVENT, "_notify": "all"}, "_notify", id="an argument no card shows"),
])
def test_a_call_no_card_could_show_is_refused_and_nobody_is_asked(desk, monkeypatch, params, says):
    _stage(monkeypatch, "on")
    reply = _call(desk, params)
    assert reply["success"] is False and reply["requires_approval"] is False and "requires_confirmation" not in reply
    assert says in reply["error"] and reply["policy_error"]["message_for_model"] == reply["error"]
    assert desk.reached.ran == [] and _grants(desk) == []


@pytest.mark.parametrize("context", [CHAT, None], ids=["a person's chat", "an agent's own run"])
@pytest.mark.parametrize("change", [{"action": "GMAIL_SEND_EMIAL"}, {"_bcc": "someone@else.example"}])
def test_a_send_no_card_could_show_asks_nobody_while_the_plane_enforces(desk, monkeypatch, change, context):
    _stage(monkeypatch, "destructive")
    reply = _call(desk, {**SEND, **change}, context=context)
    assert reply["success"] is False and reply["error_type"] == policy_asks.NOT_ASKABLE
    assert desk.reached.ran == [] and _grants(desk) == []


@pytest.mark.parametrize("mode", ["off", "shadow"])
def test_a_plane_that_does_not_enforce_leaves_a_sends_own_card_as_it_is(desk, monkeypatch, mode):
    _stage(monkeypatch, mode)
    assert _asked(_call(desk, {**SEND, "action": "GMAIL_SEND_EMIAL"}, context=CHAT)) and len(_grants(desk)) == 1


def test_a_send_that_cannot_be_checked_asks_nobody(desk, monkeypatch):
    def _broken(*_a):
        raise RuntimeError("no cache today")

    _stage(monkeypatch, "on")
    monkeypatch.setattr("modules.tools.execution.composio_reads.runs_as_named", _broken)
    assert "could not be checked" in _call(desk, SEND, context=CHAT)["error"] and _grants(desk) == []


@pytest.mark.parametrize("tool, comes_back", [("execute_command", False), ("ssh_execute", False), ("write_file", True)])
def test_a_commands_yes_never_comes_back(desk, monkeypatch, tool, comes_back):
    import modules.tools.execution.tool_grants as tool_grants

    monkeypatch.setattr(tool_grants, "consume_tool_grant", lambda *_a, **_k: NS(id=41))
    given_back = []
    monkeypatch.setattr(tool_grants, "give_back_grant", lambda db, grant_id: given_back.append(db is not None) or True)

    class _Lane:
        db = desk.db

        @policy_asks.one_yes_per_call
        async def execute_tool(self):
            call = policy_asks.AskedCall(desk.db, desk.ws, desk.agent.id, tool, {"command": "ls"}, tool, {"command": "ls"}, None)
            assert policy_asks.settled(call, {"success": False}, "internal_write") is None
            return {"success": False, "error": "exit 2"}

    assert asyncio.run(_Lane().execute_tool())["approved_via_grant_id"] == 41
    assert given_back == [comes_back]


def test_params_that_are_not_an_object_are_refused(desk, monkeypatch):
    """Every text keys as the same empty call, so a yes to one would cover any other."""
    _stage(monkeypatch, "on")
    call = policy_asks.AskedCall(desk.db, desk.ws, desk.agent.id, "mcp_githubmcp_merge_pr", "all of them",
                                 "mcp_githubmcp_merge_pr", "all of them", None)
    reply = policy_asks.settled(call, {"success": False, "requires_approval": True}, "destructive")
    assert "must be an object" in reply["error"] and reply["requires_approval"] is False and _grants(desk) == []


# ── a read never waits ───────────────────────────────────────────────────────────────


@ENFORCED
def test_a_connected_apps_read_runs_with_nobody_asked(desk, monkeypatch, mode):
    _stage(monkeypatch, mode)
    assert _call(desk, FETCH)["success"] is True
    assert len(desk.reached.ran) == 1 and _grants(desk) == []


@pytest.mark.parametrize("name", ["gmail-fetch-emails", "Gmail_Fetch_Emails", "NOTION_LIST_PAGES"])
def test_a_read_by_any_form_of_its_own_name_runs(desk, monkeypatch, name):
    _stage(monkeypatch, "on")
    assert _call(desk, {"action": name, "params": {}})["success"] is True and _grants(desk) == []


@pytest.mark.parametrize("params", [
    pytest.param({"action": "GMAIL_GET_AND_CLEAR_DRAFTS", "params": {}}, id="the provider marks it as a change"),
    pytest.param(EVENT, id="a write"),
])
def test_anything_else_a_connected_app_does_asks(desk, monkeypatch, params):
    _stage(monkeypatch, "on")
    assert _asked(_call(desk, params)) and desk.reached.ran == []


def test_a_name_the_executor_could_take_for_two_actions_is_neither_a_read_nor_asked_about(desk):
    from core.models.composio_cache import ComposioActionCache
    from modules.tools.execution.composio_reads import read_level, runs_as_named

    assert read_level(desk.db, "GMAIL_FETCH_EMAILS", FETCH) == "read"
    desk.db.add(ComposioActionCache(app_name="GMAIL", action_name="GMAIL_CLEAR_EMAILS", action_slug="gmail-fetch-emails",
                                    display_name="Clear", description="Clear"))
    desk.db.flush()
    assert read_level(desk.db, "GMAIL_FETCH_EMAILS", FETCH) is None
    assert runs_as_named(desk.db, "GMAIL_FETCH_EMAILS", FETCH) is False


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


@ENFORCED
def test_a_connector_argument_no_card_shows_is_refused(desk, merge_tool, monkeypatch, mode):
    _stage(monkeypatch, mode)
    reply = _call(desk, {"number": 12, "_force": True}, merge_tool.name)
    assert "_force" in reply["error"] and _grants(desk) == []
    merge_tool.ran.assert_not_awaited()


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


def test_a_stage_that_cannot_be_read_stops_no_call(desk, monkeypatch):
    def _broken():
        raise RuntimeError("no config")

    monkeypatch.setattr("modules.policy.policy_plane_mode", _broken)
    assert _call(desk, EVENT)["success"] is True and len(desk.reached.ran) == 1 and _grants(desk) == []
