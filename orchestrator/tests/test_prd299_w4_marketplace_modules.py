"""PRD-299 wave 4 (part marketplace-b): a server key reads the Modules screen's rows.

Through POST /api/v1/mcp with real keys, the real handlers and the real database (a module package stored for the
test and removed after it), and the handlers called directly for every other turn:

- modules:read: platform_list_modules gives every module the install knows with its state in the key's workspace,
  and the most modules one agent may work with; platform_get_module gives one module's row by its id. A key's row
  is the one the Modules screen builds for a caller with no role who does not manage the workspace: not visible, no
  module key and no newer defaults; and besides no contact, and an open install request as ``{"open": true}``,
  its ticket's number only for a key that also holds tasks:read;
- a module the install does not know answers in the route's own sentence; a text that is no module id is refused
  in its own sentence, before anything is read;
- off a key's turn the row is built for the role of the person the call is made for (``_driving_user_id``), never
  as a manager: the contact and the install request's ticket are given, the module key and newer defaults are not;
- a key without the scope is refused each action.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text

from config import config
from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.module_key_view import NOT_A_MODULE_ID, OPEN_REQUEST, UNKNOWN_MODULE
from services.module_host import entitlement
from services.module_host.agent_modules import max_modules_per_agent
from services.module_host.entitlement import ProviderRegistry
from services.module_host.packages import Actor, PackageRequest, add_package
from services.ticket_numbers import format_number
from tests import helpers_prd288_w1_modules as h
from tests.helpers_prd299 import call_tool, make_workspace, mint_server_key, route_client, tool_json, tool_text
from tests.helpers_prd299_w3_catalogue import sweep

MODULES = ("mcp:connect", "modules:read")
WITH_TASKS = MODULES + ("tasks:read",)
OTHER = ("mcp:connect", "marketplace:read")
LIST, GET = "platform_list_modules", "platform_get_module"
TABLES = ("tool_execution_logs", "workspace_modules", "audit_logs", "board_tasks", "workspace_members",
          "sdk_api_keys")
CONTACT = "modules-desk@example.invalid"
TICKET_SEQ = 3


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _store_package(new_session, ws):
    raw = h.manifest(h.module_id())
    s = new_session()
    try:
        add_package(s, PackageRequest(module_id=raw["module"]["id"], manifest=raw,
                                      files=h.files_of(raw, h.ALL_TEXTS)), Actor(workspace_id=UUID(ws), user_id=None))
    finally:
        s.close()
    return raw["module"]["id"]


def _seed(new_session, ws, mid):
    """The module switched on in ``ws`` with an open install request, and a viewer of ``ws``."""
    tag = uuid.uuid4().hex[:12]
    s = new_session()
    ticket = s.execute(text(
        "INSERT INTO board_tasks (workspace_id, title, status, priority, workspace_seq) VALUES (CAST(:w AS uuid), "
        "'Add the module', 'inbox', 'medium', :seq) RETURNING id"), {"w": ws, "seq": TICKET_SEQ}).scalar()
    s.execute(text(
        "INSERT INTO workspace_modules (workspace_id, module_id, is_on, switched_on_at, install_request_task_id) "
        "VALUES (CAST(:w AS uuid), :m, true, now(), :t)"), {"w": ws, "m": mid, "t": ticket})
    viewer = s.execute(text(
        "INSERT INTO users (username, email, name, is_active, clerk_user_id) VALUES (:u, :e, 'Vic Viewer', true, :c) "
        "RETURNING id"), {"u": f"prd299m-{tag}", "e": f"prd299m-{tag}@example.invalid", "c": f"user_prd299m_{tag}"}
    ).scalar()
    s.execute(text("INSERT INTO workspace_members (workspace_id, user_id, role, joined_at, is_active) VALUES "
                   "(CAST(:w AS uuid), :u, 'viewer', now(), true)"), {"w": ws, "u": viewer})
    s.commit()
    s.close()
    return ticket, viewer


@pytest.fixture
def host(new_session, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "AUTOMATOS_VERSION", "dev")
    monkeypatch.setattr(config, "MODULES_CONTACT", CONTACT)
    monkeypatch.setattr(entitlement, "REGISTRY", ProviderRegistry())
    ws = make_workspace(new_session, "prd299-modules")
    mid = _store_package(new_session, ws)
    ticket, viewer = _seed(new_session, ws, mid)
    yield NS(ws=ws, mid=mid, ticket=ticket, viewer=viewer, new_session=new_session, client=route_client(monkeypatch))
    sweep(new_session, (ws,), TABLES, (
        ("DELETE FROM module_packages WHERE module_id = :m", {"m": mid}),
        ("DELETE FROM users WHERE id = :u", {"u": viewer}),
    ))


def _row(answer, mid):
    return next(row for row in answer["modules"] if row["id"] == mid)


def _direct(host, handler, params):
    s = host.new_session()
    try:
        return asyncio.run(handler(s, UUID(host.ws), params))
    finally:
        s.close()


# ── what a key reads ─────────────────────────────────────────────────────────


def test_a_key_lists_the_modules_with_their_states_as_a_caller_with_no_role(host):
    key = mint_server_key(host.new_session, host.ws, MODULES)["key"]
    reply = call_tool(host.client, key, LIST, {})
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    assert answer["agent_max_modules"] == max_modules_per_agent()
    row = _row(answer, host.mid)
    assert (row["state"], row["on"]["value"], row["present"]["value"], row["allowed"]["value"]) == ("on", True,
                                                                                                    True, True)
    assert (row["visible"], row["key"], row["newer_defaults"], row["contact"]) == (False, None, [], None)
    assert row["install_request"] == OPEN_REQUEST
    assert row["permissions"] == [f"{host.mid}:read", f"{host.mid}:manage"] and row["href"]
    assert CONTACT not in tool_text(reply)


def test_a_key_that_also_reads_tasks_reads_the_install_requests_ticket_by_its_number(host):
    key = mint_server_key(host.new_session, host.ws, WITH_TASKS)["key"]
    reply = call_tool(host.client, key, "run_action", {"action": GET, "params": {"module_id": host.mid}})
    assert reply["isError"] is False, tool_text(reply)
    row = tool_json(reply)["module"]
    assert row["id"] == host.mid and row["install_request"] == {"number": format_number(TICKET_SEQ)}
    assert row["contact"] is None and row["key"] is None


def test_a_module_the_install_does_not_know_and_a_text_that_is_no_module_id_are_refused(host):
    from api.modules import UNKNOWN_MODULE as ROUTES_SENTENCE

    key = mint_server_key(host.new_session, host.ws, MODULES)["key"]
    unknown = h.module_id()
    reply = call_tool(host.client, key, "run_action", {"action": GET, "params": {"module_id": unknown}})
    assert (reply["isError"], tool_text(reply)) == (True, UNKNOWN_MODULE) and UNKNOWN_MODULE == ROUTES_SENTENCE
    for said in ("not a module", "a" * 201, 7):
        reply = call_tool(host.client, key, "run_action", {"action": GET, "params": {"module_id": said}})
        assert (reply["isError"], tool_text(reply)) == (True, NOT_A_MODULE_ID.format(said=said)), said


# ── every other turn ─────────────────────────────────────────────────────────


def test_off_a_keys_turn_the_row_is_built_for_the_person_the_call_is_made_for_never_as_a_manager(host):
    from modules.tools.discovery.handlers_module_reads import get_module_row, list_module_rows

    made_for = _direct(host, get_module_row, {"module_id": host.mid, "_driving_user_id": host.viewer})["module"]
    assert (made_for["visible"], made_for["key"], made_for["newer_defaults"]) == (True, None, [])
    assert made_for["contact"] == CONTACT
    assert made_for["install_request"] == {"task_id": host.ticket, "number": format_number(TICKET_SEQ)}
    for_nobody = _row(_direct(host, list_module_rows, {}), host.mid)
    assert (for_nobody["visible"], for_nobody["key"], for_nobody["contact"]) == (False, None, CONTACT)


# ── scopes ───────────────────────────────────────────────────────────────────


def test_a_key_without_the_scope_is_refused_each_action(host):
    other = mint_server_key(host.new_session, host.ws, OTHER)["key"]
    for action, params in ((LIST, {}), (GET, {"module_id": host.mid})):
        reply = call_tool(host.client, other, "run_action", {"action": action, "params": params})
        assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), action
