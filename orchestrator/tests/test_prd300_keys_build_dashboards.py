"""PRD-300 §5.9 (the owner's decision of 15 Dec 2026): a server key and an agent build dashboards.

With real keys in a committed workspace, through POST /api/v1/mcp and the dashboard routes, and an agent through the
tools' own executor:

* a key holding ``dashboards:write`` makes a dashboard, makes a small change, changes its title and goes back to the
  version before; each is shown on the call and nobody is asked;
* a key holding ``dashboards:read`` reads the list, the history (which names the key) and how each feed goes, never a
  figure's messages; it changes nothing, and a key with neither scope reaches none of it;
* a key's delete waits for a person, whose yes runs it; one that names no dashboard of the workspace asks nobody; on
  the route a delete, an approval and a refusal of a version are refused with a sentence;
* another workspace's dashboard is not found;
* an agent's save, change of audience and small change wait for a person on any work (23 Dec 2026), whoever filed or
  started it, and the yes builds the dashboard as the agent; its delete waits the same way; it changes and deletes
  its own dashboards; its reads of a dashboard the whole workspace sees follow who asked for the work, keys that
  reworded it included; the same call with no run, or with a forged maker, is refused and stores nothing.

Where the edition asks for approval: tests/test_prd300_w1_dashboards_approval.py. Who a call is made by, without a
database: tests/test_prd300_keys_and_agents_standing.py. Stood in for: the approval's notice, the memory of a click
and the approval's own audit row (each its own store).
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import text

from api import dashboards as dashboards_api
from api.dashboards_common import DELETE_OVER_MCP, SERVER_KEY_REFUSED
from config import config
from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from services.dashboards.access import NO_DASHBOARD
from tests import helpers_prd300_dashboards as d
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_json, \
    tool_text
from tests.helpers_prd299_w2_playbooks import no_redis

READER = ("mcp:connect", "dashboards:read")
BUILDER = READER + ("dashboards:write",)
OTHER_SCOPE = ("mcp:connect", "tasks:read")
READ, HISTORY = "platform_read_dashboard", "platform_read_dashboard_history"
SAVE, CHANGE, UPDATE = "platform_save_dashboard", "platform_change_dashboard", "platform_update_dashboard"
RESTORE, DELETE = "platform_restore_dashboard_version", "platform_delete_dashboard"
DRAFT = "platform_draft_dashboard"
TABLES = ("approval_grants", "tool_execution_logs", "dashboard_feed_values", "page_documents", "dashboards",
          "board_tasks", "recipe_executions", "workflow_recipes", "workspace_members", "agents", "sdk_api_keys")
KEY_NAME, AGENT_NAME = "acme backend (server key)", "Scout (agent)"
TILE = "tile_fixed"


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


@pytest.fixture
def shop(new_session, monkeypatch):
    import api.approval_grants as ag

    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    monkeypatch.setattr("modules.tools.execution.tool_grants._notify_approval_pending", lambda grant, ws: None)
    monkeypatch.setattr("services.click_memory.remember_the_click", AsyncMock(return_value=None))
    monkeypatch.setattr(ag, "_audit", lambda *a, **k: None)
    no_redis(monkeypatch)
    ws, other = make_workspace(new_session, "prd300-keys"), make_workspace(new_session, "prd300-keys-other")
    yield NS(ws=ws, other=other, client=route_client(monkeypatch), new_session=new_session)
    drop_workspace(new_session, ws, TABLES)
    drop_workspace(new_session, other, TABLES)


def _key(shop, scopes=BUILDER, ws=None):
    return mint_server_key(shop.new_session, ws or shop.ws, scopes)["key"]


def _call(shop, key, action, **params):
    return call_tool(shop.client, key, "run_action", {"action": action, "params": params})


def _done(shop, key, action, **params):
    reply = _call(shop, key, action, **params)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _refused(shop, key, action, **params):
    reply = _call(shop, key, action, **params)
    assert reply["isError"] is True, tool_text(reply)
    return tool_text(reply)


def _rows(shop, sql, **params):
    s = shop.new_session()
    try:
        return [tuple(row) for row in s.execute(text(sql), {"w": shop.ws, **params})]
    finally:
        s.close()


def _count(shop, table):
    return _rows(shop, f"SELECT count(*) FROM {table} WHERE workspace_id = CAST(:w AS uuid)")[0][0]  # noqa: S608


def _made(shop, key):
    return _done(shop, key, SAVE, title=d.TITLE, document=d.document({"tasks": d.board_feed()}))["dashboard"]["id"]


def _approve(shop, grant_id):
    import api.approval_grants as ag

    ctx = NS(workspace_id=UUID(shop.ws), user=NS(id=7, clerk_user_id=None, email="owner@shop.test"))
    s = shop.new_session()
    try:
        return asyncio.run(ag.grant_approval(grant_id, ctx=ctx, db=s))
    finally:
        s.close()


def _tiles(read):
    return {part["id"]: part for part in read["document_data"]["createSurface"]["components"]}


# ── over MCP, with a server key ─────────────────────────────────────────────

def test_a_key_makes_changes_and_restores_a_dashboard_with_nobody_asked(shop):
    key = _key(shop)
    made = _done(shop, key, SAVE, title=d.TITLE, document=d.document())
    dashboard_id = made["dashboard"]["id"]
    assert made["waiting"] is False and made["dashboard"]["made_by_auto"] is False
    assert made["dashboard"]["created_by_name"] == KEY_NAME

    changed = _done(shop, key, CHANGE, dashboard_id=dashboard_id, tile=TILE, label="Orders")
    assert changed["waiting"] is False and "frontend_data" not in changed
    assert _tiles(_done(shop, key, READ, dashboard_id=dashboard_id))[TILE]["label"] == "Orders"

    assert _done(shop, key, UPDATE, dashboard_id=dashboard_id, title="Orders")["dashboard"]["title"] == "Orders"

    versions = _done(shop, key, HISTORY, dashboard_id=dashboard_id)["versions"]
    assert [(v["status"], v["saved_by_name"]) for v in versions] == [("shown", KEY_NAME), ("replaced", KEY_NAME)]
    _done(shop, key, RESTORE, dashboard_id=dashboard_id, version=versions[1]["version"])
    assert _tiles(_done(shop, key, READ, dashboard_id=dashboard_id))[TILE]["label"] == "Fixed"
    assert _count(shop, "approval_grants") == 0


def test_the_acts_of_a_key_are_audited_as_the_keys(shop):
    made = mint_server_key(shop.new_session, shop.ws, BUILDER)
    _made(shop, made["key"])
    rows = _rows(shop, "SELECT action, actor_type, user_id, details FROM audit_logs "
                       "WHERE workspace_id = CAST(:w AS uuid) AND resource_type = 'dashboard' ORDER BY id")
    assert [row[:3] for row in rows] == [("dashboard:made", "api_key", None)]
    # Since 23 Dec 2026 the row names who is answerable for the key: nobody is recorded as making this one.
    assert rows[0][3]["maker"] == {"kind": "api_key", "id": f"sdk:{made['id']}", "name": "acme backend",
                                   "accountable": ["?"]}


def test_a_key_reads_how_each_feed_goes_and_no_messages(shop):
    dashboard_id = _made(shop, _key(shop))
    read = _done(shop, _key(shop, READER), READ, dashboard_id=dashboard_id)
    assert set(read["feeds"]) == {"tasks"} and "status" in read["feeds"]["tasks"]
    assert "data" not in read["feeds"]["tasks"] and "messages" not in read
    listed = _done(shop, _key(shop, READER), READ)["dashboards"]
    assert [item["id"] for item in listed] == [dashboard_id]


def test_a_keys_draft_is_a_check_that_stores_nothing(shop):
    checked = _done(shop, _key(shop), DRAFT, title=d.TITLE, document=d.document({"tasks": d.board_feed()}))
    assert set(checked["feeds"]) == {"tasks"} and "frontend_data" not in checked
    assert _count(shop, "dashboards") == 0


def test_a_document_that_breaks_a_rule_is_refused_and_nothing_is_stored(shop):
    assert _refused(shop, _key(shop), SAVE, title=d.TITLE, document={"version": "1.0"})
    assert _count(shop, "dashboards") == 0


def test_the_scopes_decide_what_a_key_may_do(shop):
    dashboard_id, reader, stranger = _made(shop, _key(shop)), _key(shop, READER), _key(shop, OTHER_SCOPE)
    for action, params in ((SAVE, {"title": "Mine", "document": d.document()}),
                           (CHANGE, {"dashboard_id": dashboard_id, "tile": "tile_tasks", "label": "Mine"}),
                           (UPDATE, {"dashboard_id": dashboard_id, "title": "Mine"}),
                           (DELETE, {"dashboard_id": dashboard_id})):
        assert _refused(shop, reader, action, **params) == SERVER_KEY_REFUSAL, action
    assert _refused(shop, stranger, READ) == SERVER_KEY_REFUSAL
    assert (_count(shop, "dashboards"), _count(shop, "approval_grants")) == (1, 0)


def test_another_workspaces_dashboard_is_not_found(shop):
    theirs, key = _made(shop, _key(shop)), _key(shop, ws=shop.other)
    assert NO_DASHBOARD in _refused(shop, key, READ, dashboard_id=theirs)
    assert NO_DASHBOARD in _refused(shop, key, UPDATE, dashboard_id=theirs, title="Mine")
    assert NO_DASHBOARD in _refused(shop, key, DELETE, dashboard_id=theirs)
    assert _done(shop, key, READ)["dashboards"] == []
    assert _rows(shop, "SELECT title FROM dashboards WHERE workspace_id = CAST(:w AS uuid)") == [(d.TITLE,)]


def test_a_keys_delete_waits_for_a_person_and_their_yes_runs_it(shop):
    key = _key(shop)
    dashboard_id = _made(shop, key)
    asked = _done(shop, key, DELETE, dashboard_id=dashboard_id)
    assert (asked["waiting_on_a_person"], asked["action"]) == (True, DELETE)
    assert _count(shop, "dashboards") == 1

    _approve(shop, asked["approval_id"])

    assert (_count(shop, "dashboards"), _count(shop, "page_documents")) == (0, 0)


def test_a_delete_of_no_dashboard_asks_nobody(shop):
    assert NO_DASHBOARD in _refused(shop, _key(shop), DELETE, dashboard_id=d.NO_SUCH_ID)
    assert _count(shop, "approval_grants") == 0


# ── over the dashboard routes, with a server key ────────────────────────────

@pytest.fixture
def api(shop):
    app = FastAPI()
    app.include_router(dashboards_api.router)
    client = TestClient(app)

    def ask(key, method, path, **body):
        return client.request(method, path, headers={"Authorization": f"Bearer {key}"}, json=body or None)

    return ask


def test_a_key_builds_a_dashboard_over_the_routes(shop, api):
    key = _key(shop)
    made = api(key, "POST", d.DASHBOARDS, title=d.TITLE, document=d.document(), made_by_auto=True)
    assert made.status_code == 201, made.text
    record = made.json()["dashboard"]
    assert (record["created_by_name"], record["made_by_auto"]) == (KEY_NAME, False)

    saved = api(key, "PUT", d.url(record["id"], "/version"), document=d.document(heading="Second"))
    assert saved.status_code == 200 and saved.json()["waiting"] is None, saved.text
    assert api(key, "PATCH", d.url(record["id"]), title="Orders").json()["dashboard"]["title"] == "Orders"
    versions = api(key, "GET", d.url(record["id"], "/versions")).json()["versions"]
    assert [v["saved_by_name"] for v in versions] == [KEY_NAME, KEY_NAME]
    back = api(key, "POST", d.url(record["id"], f"/versions/{versions[1]['version']}/restore"))
    assert back.status_code == 200, back.text


def test_a_key_reads_outlines_over_the_routes_where_a_person_reads_figures(shop, api):
    key = _key(shop)
    dashboard_id = _made(shop, key)
    for path in (d.url(dashboard_id), d.url(dashboard_id, "/data")):
        read = api(_key(shop, READER), "GET", path)
        assert read.status_code == 200, read.text
        assert set(read.json()["feeds"]) == {"tasks"} and "messages" not in read.json()
        assert "data" not in read.json()["feeds"]["tasks"]
    tried = api(key, "POST", f"{d.DASHBOARDS}/feeds/try", feed=d.board_feed())
    assert tried.status_code == 200 and "data" not in tried.json() and "data_outline" in tried.json()


def test_the_routes_ask_for_the_keys_scope(shop, api):
    reader, stranger = _key(shop, READER), _key(shop, OTHER_SCOPE)
    assert api(reader, "GET", d.DASHBOARDS).status_code == 200
    assert api(reader, "POST", d.DASHBOARDS, title=d.TITLE, document=d.document()).status_code == 403
    assert api(stranger, "GET", d.DASHBOARDS).status_code == 403
    assert _count(shop, "dashboards") == 0


def test_a_delete_and_a_decision_stay_a_persons_on_the_routes(shop, api):
    key = _key(shop)
    dashboard_id = _made(shop, key)
    version = api(key, "GET", d.url(dashboard_id, "/versions")).json()["versions"][0]["version"]
    gone = api(key, "DELETE", d.url(dashboard_id))
    assert (gone.status_code, gone.json()["detail"]) == (403, DELETE_OVER_MCP)
    for decision in ("approve", "refuse"):
        answer = api(key, "POST", d.url(dashboard_id, f"/versions/{version}/{decision}"))
        assert (answer.status_code, answer.json()["detail"]) == (403, SERVER_KEY_REFUSED)
    assert _count(shop, "dashboards") == 1


# ── an agent on the workspace's own work ────────────────────────────────────

@pytest.fixture
def agent(shop):
    from core.models.core import Agent

    s = shop.new_session()
    row = Agent(name="Scout", agent_type="custom", owner_type="workspace", owner_id=shop.ws,
                workspace_id=UUID(shop.ws), status="active")
    s.add(row)
    s.commit()
    agent_id = row.id
    s.close()
    return agent_id


def _person(shop, role):
    """A member of the shop with ``role``: their ``users.id``, as a ticket names the person who filed it."""
    s = shop.new_session()
    name = f"prd300-{role}-{uuid4().hex[:8]}"
    pk = s.execute(text("INSERT INTO users (username, email, is_active) VALUES (:u, :e, true) RETURNING id"),
                   {"u": name, "e": f"{name}@shop.test"}).scalar()
    s.execute(text("INSERT INTO workspace_members (workspace_id, user_id, role, is_active) "
                   "VALUES (CAST(:w AS uuid), :u, :r, true)"), {"w": shop.ws, "u": pk, "r": role})
    s.commit()
    s.close()
    return str(pk)


def _ticket(shop, filed_by_type, filed_by, status="in_progress"):
    """The context of a run on a ticket ``filed_by`` filed, as the board's dispatcher builds it."""
    from core.models.core import BoardTask

    s = shop.new_session()
    row = BoardTask(workspace_id=UUID(shop.ws), title="Build the orders dashboard", status=status,
                    created_by_type=filed_by_type, created_by_id=filed_by)
    s.add(row)
    s.commit()
    task_id = row.id
    s.close()
    return {"board_task_id": task_id}


def _as_agent(shop, agent_id, action, context=None, **params):
    from modules.tools.execution.unified_executor import UnifiedToolExecutor

    s = shop.new_session()
    try:
        return asyncio.run(UnifiedToolExecutor(s).execute_tool(
            tool_name=action, parameters=params, agent_id=agent_id, workspace_id=UUID(shop.ws),
            caller_context=_ticket(shop, "user", _person(shop, "owner")) if context is None else context))
    finally:
        s.commit()
        s.close()


def _key_id(shop, scopes):
    return f"sdk:{mint_server_key(shop.new_session, shop.ws, scopes)['id']}"


def _one_card(shop):
    [(grant_id,)] = _rows(shop, "SELECT id FROM approval_grants WHERE workspace_id = CAST(:w AS uuid) "
                                "AND status = 'pending'")
    return grant_id


def _agents_own(shop, agent):
    """A dashboard the agent made, on its card's yes: an agent on a run changes no manager's dashboard but its own
    (and those the whole workspace sees)."""
    _as_agent(shop, agent, SAVE, title=d.TITLE, document=d.document())
    _approve(shop, _one_card(shop))
    [(dashboard_id,)] = _rows(shop, "SELECT CAST(id AS text) FROM dashboards WHERE workspace_id = CAST(:w AS uuid)")
    return dashboard_id


@pytest.mark.parametrize("filer", ["admin", "builder key", "editor", "key", "agent", "missing"])
def test_an_agents_save_on_any_work_waits_for_a_person_and_their_yes_saves_it(shop, agent, filer):
    # Since 23 Dec 2026 a manager's work saves with a card too: only a manager's own chat saves with none.
    context = {
        "admin": lambda: _ticket(shop, "user", _person(shop, "admin")),
        "builder key": lambda: _ticket(shop, "api_key", _key_id(shop, BUILDER)),
        "editor": lambda: _ticket(shop, "user", _person(shop, "editor")),
        "key": lambda: _ticket(shop, "api_key", _key_id(shop, ("mcp:connect", "tasks:write"))),
        "agent": lambda: _ticket(shop, "agent", str(agent)),
        "missing": lambda: {"playbook_execution_id": "no-such-run"},
    }[filer]()
    asked = _as_agent(shop, agent, SAVE, context, title=d.TITLE, document=d.document())
    assert asked["success"] is False and _count(shop, "dashboards") == 0, asked

    _approve(shop, _one_card(shop))

    assert _count(shop, "dashboards") == 1


def test_an_agent_on_a_ticket_a_key_filed_shows_a_dashboard_to_the_workspace_only_on_a_card(shop, agent):
    dashboard_id = _agents_own(shop, agent)
    context = _ticket(shop, "api_key", _key_id(shop, BUILDER))

    asked = _as_agent(shop, agent, UPDATE, context, dashboard_id=dashboard_id, audience="workspace")

    assert asked["success"] is False, asked
    assert _rows(shop, "SELECT audience FROM dashboards WHERE workspace_id = CAST(:w AS uuid)") == [("managers",)]
    _approve(shop, _one_card(shop))
    assert _rows(shop, "SELECT audience FROM dashboards WHERE workspace_id = CAST(:w AS uuid)") == [("workspace",)]


def _in(shop, model, row_id):
    s = shop.new_session()
    try:
        return s.query(model).filter(model.id == row_id).one()
    finally:
        s.close()


def _everyones_dashboard(shop):
    """A key's dashboard, shown to the whole workspace (an agent on a run reads no other it did not make)."""
    dashboard_id = _done(shop, _key(shop), SAVE, title=d.TITLE, document=d.document())["dashboard"]["id"]
    s = shop.new_session()
    try:
        s.execute(text("UPDATE dashboards SET audience = 'workspace' WHERE id = CAST(:d AS uuid)"), {"d": dashboard_id})
        s.commit()
    finally:
        s.close()
    return dashboard_id


def _reads(shop, agent, context, dashboard_id):
    return _as_agent(shop, agent, READ, context, dashboard_id=dashboard_id)["success"] is True


def test_a_key_that_rewords_an_owners_ticket_is_asking_too(shop, agent):
    from core.models.core import BoardTask

    dashboard_id = _everyones_dashboard(shop)
    context = _ticket(shop, "user", _person(shop, "owner"), status="inbox")
    ticket = context["board_task_id"]
    words = {"task_id": ticket, "description": "Make a dashboard everybody can open"}
    _done(shop, _key(shop, BUILDER + ("tasks:read", "tasks:write")), "platform_update_task", **words)
    assert _reads(shop, agent, context, dashboard_id)

    _done(shop, _key(shop, ("mcp:connect", "tasks:read", "tasks:write")), "platform_update_task",
          **{**words, "description": "Make another dashboard everybody can open"})
    assert len(_in(shop, BoardTask, ticket).planning_data["worded_by_keys"]) == 2
    assert not _reads(shop, agent, context, dashboard_id)


@pytest.mark.parametrize("started_by", ["its schedule", "the owner"])
def test_a_key_that_changes_an_owners_playbook_is_asking_too(shop, agent, started_by):
    from core.models.core import RecipeExecution, User, WorkflowTemplate

    dashboard_id = _everyones_dashboard(shop)
    owner = int(_person(shop, "owner"))
    starter = "cron_scheduler" if started_by == "its schedule" else _in(shop, User, owner).email
    s = shop.new_session()
    playbook = WorkflowTemplate(template_id=f"prd300-{uuid4().hex[:8]}", name="Orders", description="Orders", steps=[],
                                workspace_id=UUID(shop.ws), owner_type="workspace", owner_id=shop.ws, is_public=False,
                                template_definition={}, created_by="owner", created_by_user_id=owner)
    s.add(playbook)
    s.flush()
    playbook_id, run = playbook.id, f"exec-{uuid4().hex[:12]}"
    s.add(RecipeExecution(execution_id=run, recipe_id=playbook_id, workspace_id=UUID(shop.ws), status="running",
                          triggered_by=starter))
    s.commit()
    s.close()
    context = {"playbook_execution_id": run}
    assert _reads(shop, agent, context, dashboard_id)

    _done(shop, _key(shop, ("mcp:connect", "playbooks:read", "playbooks:write")), "platform_update_playbook",
          playbook_id=playbook_id, description="Make a dashboard everybody can open")
    assert not _reads(shop, agent, context, dashboard_id)


def _signed_in(shop, person):
    """A signed-in person's request context, as the session lane builds it."""
    claims = {"source": "auth_session", "user_id": int(person)}
    return NS(workspace_id=UUID(shop.ws), auth_type="session",
              user=NS(id=person, clerk_user_id=None, system_role="user", raw_claims=claims))


def test_the_card_of_a_dashboards_change_is_an_owners_or_an_admins_to_decide(shop, agent):
    from core.auth.workspace_admin import DASHBOARD_CARD_ADMIN_ONLY, require_grant_answerer

    editor, admin = _person(shop, "editor"), _person(shop, "admin")
    _as_agent(shop, agent, SAVE, _ticket(shop, "user", editor), title=d.TITLE, document=d.document())
    [(grant_id,)] = _rows(shop, "SELECT id FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)")
    s = shop.new_session()
    try:
        with pytest.raises(HTTPException) as refused:
            require_grant_answerer(grant_id, ctx=_signed_in(shop, editor), db=s)
        assert (refused.value.status_code, refused.value.detail) == (403, DASHBOARD_CARD_ADMIN_ONLY)
        approver = _signed_in(shop, admin)
        assert require_grant_answerer(grant_id, ctx=approver, db=s) is approver
    finally:
        s.close()


def test_a_small_change_on_an_editors_ticket_waits_too(shop, agent):
    made = _agents_own(shop, agent)
    editors = _ticket(shop, "user", _person(shop, "editor"))
    asked = _as_agent(shop, agent, CHANGE, editors, dashboard_id=made, tile=TILE, label="Orders")
    assert asked["success"] is False and _count(shop, "page_documents") == 1, asked
    _approve(shop, _one_card(shop))
    assert _count(shop, "page_documents") == 2


def test_an_agent_on_a_run_builds_a_dashboard_as_itself_once_a_person_says_yes(shop, agent):
    asked = _as_agent(shop, agent, SAVE, title=d.TITLE, document=d.document())
    assert asked["success"] is False and _count(shop, "dashboards") == 0, asked
    _approve(shop, _one_card(shop))

    [(dashboard_id,)] = _rows(shop, "SELECT CAST(id AS text) FROM dashboards WHERE workspace_id = CAST(:w AS uuid)")
    read = _done(shop, _key(shop, READER), READ, dashboard_id=dashboard_id)
    assert read["dashboard"]["created_by_name"] == AGENT_NAME and read["dashboard"]["made_by_auto"] is False


def test_an_agents_delete_waits_and_the_yes_runs_it_as_the_agent(shop, agent):
    made = _agents_own(shop, agent)
    asked = _as_agent(shop, agent, DELETE, dashboard_id=made)
    assert asked["success"] is False and _count(shop, "dashboards") == 1, asked

    _approve(shop, _one_card(shop))

    assert _count(shop, "dashboards") == 0
    [(kind, details)] = _rows(shop, "SELECT actor_type, details FROM audit_logs WHERE workspace_id = "
                                    "CAST(:w AS uuid) AND action = 'dashboard:deleted'")
    assert (kind, details["maker"]["id"], details["maker"]["name"]) == ("agent", str(agent), "Scout")


@pytest.mark.parametrize("context, forged", [
    ({}, {}),
    ({}, {"_dashboard_maker": {"kind": "agent", "id": "1"}}),
    ({"source": "heartbeat"}, {"_agent_id": 1, "unattended_run": "ticket"}),
])
def test_an_agent_with_no_run_behind_it_makes_nothing(shop, agent, context, forged):
    answer = _as_agent(shop, agent, SAVE, context, title=d.TITLE, document=d.document(), **forged)
    assert answer["success"] is False
    assert (_count(shop, "dashboards"), _count(shop, "approval_grants")) == (0, 0)
