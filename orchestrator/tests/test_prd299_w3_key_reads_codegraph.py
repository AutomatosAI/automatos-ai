"""PRD-299 US-301 (the code graph): a server key holding codegraph:read reads its workspace's indexed code over MCP.

A code project is the workspace's own: no team limits it and no person keeps it, and every read resolves the
project by its name in the caller's workspace (modules/codegraph/codegraph_service.py) before it reads a symbol or a
relationship of it. Through POST /api/v1/mcp, with two workspaces that each indexed a project named "shop":

- platform_codegraph_list_projects lists the key's own workspace's projects, each without the address its code was
  fetched from (modules/tools/discovery/codegraph_key_view.py); a turn that is not a server key's reads the address
  as before;
- platform_codegraph_get_symbol and platform_codegraph_search (by name: ``mode: fuzzy``) find the key's own
  workspace's symbols, with their code, and never the other workspace's;
- platform_codegraph_call_graph, platform_codegraph_dependencies and platform_codegraph_architecture walk only the
  key's own project;
- a project only the other workspace indexed is not found by any of them, and a search by meaning names it as not
  found before the embedding model is asked anything;
- a key without codegraph:read is listed none of these and is refused each.

The code graph's service is built as tests/helpers_check_in_seeds.py builds it (handlers_codegraph._service, without
its parser and embedding set-up), with the embedding model stood in for, so no call leaves the test. The projects,
symbols and relationships are real rows (scripts/init_test_db.py builds their tables without the vector column, so a
search by meaning over a project the key does own is not run here).
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from tests.helpers_prd299 import (
    call_tool,
    drop_workspace,
    list_tools,
    make_workspace,
    mint_server_key,
    route_client,
    tool_json,
    tool_text,
)

CODEGRAPH = ("mcp:connect", "codegraph:read")
DOCUMENTS_ONLY = ("mcp:connect", "documents:read")
TABLES = ("tool_execution_logs", "codegraph_query_logs", "codegraph_relationships", "codegraph_symbols",
          "codegraph_files", "codegraph_projects", "sdk_api_keys")
LISTING = "platform_codegraph_list_projects"
SOURCE_ADDRESS = "source_url"
SOURCE_HOST = "github.com"
OFFERED_HERE = ("platform_codegraph_architecture", "platform_codegraph_call_graph", "platform_codegraph_dependencies",
                "platform_codegraph_get_symbol", LISTING, "platform_codegraph_search")
CHECKOUT_CODE = "def checkout(cart):\n    return charge(cart.total)"
CHARGE_CODE = "def charge(amount):\n    return gateway.capture(amount)"
THEIR_CODE = "def checkout(basket):\n    return refund(basket)"
THEIRS = ("elsewhere/", "refund", THEIR_CODE, "post_entry")
OURS = (("checkout", "shop/cart.py", 10, CHECKOUT_CODE), ("charge", "shop/pay.py", 4, CHARGE_CODE))
THEIR_SHOP = (("checkout", "elsewhere/cart.py", 12, THEIR_CODE), ("refund", "elsewhere/pay.py", 3, "def refund(b): ..."))
THEIR_LEDGER = (("post_entry", "elsewhere/ledger.py", 1, "def post_entry(row): ..."),)
ONLY_THEIRS = "ledger"
NOT_FOUND = f"Project '{ONLY_THEIRS}' not found"
ARGUMENTS = {"platform_codegraph_architecture": {"project": "shop"},
             "platform_codegraph_call_graph": {"project": "shop", "symbol": "checkout"},
             "platform_codegraph_dependencies": {"project": "shop", "symbol": "charge"},
             "platform_codegraph_get_symbol": {"project": "shop", "symbol": "checkout", "limit": 5},
             "platform_codegraph_search": {"project": "shop", "query": "charge", "mode": "fuzzy", "limit": 5}}


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _symbol(s, ws, project, symbol):
    name, path, line, code = symbol
    return s.execute(text(
        "INSERT INTO codegraph_symbols (project_id, symbol_type, name, qualified_name, file_path, line_number, "
        "signature, docstring, code_snippet, workspace_id) VALUES (:p, 'function', :name, :qualified, :path, :line, "
        ":signature, :doc, :code, CAST(:w AS uuid)) RETURNING id"),
        {"p": project, "name": name, "qualified": f"{path}::{name}", "path": path, "line": line,
         "signature": code.splitlines()[0], "doc": f"{name} in {path}", "code": code, "w": ws}).scalar()


def _project(new_session, ws, name, symbols):
    """A project ``name`` in ``ws`` with ``symbols``, its first symbol calling its second (if any)."""
    s = new_session()
    try:
        project = s.execute(text(
            "INSERT INTO codegraph_projects (name, source_type, source_url, branch, status, workspace_id, "
            "last_indexed) VALUES (:n, 'github', :url, 'main', 'active', CAST(:w AS uuid), NOW()) RETURNING id"),
            {"n": name, "url": f"https://{SOURCE_HOST}/acme/{name}", "w": ws}).scalar()
        ids = [_symbol(s, ws, project, symbol) for symbol in symbols]
        if len(ids) > 1:
            s.execute(text("INSERT INTO codegraph_relationships (project_id, from_symbol_id, to_symbol_id, "
                           "relationship_type, workspace_id) VALUES (:p, :a, :b, 'calls', CAST(:w AS uuid))"),
                      {"p": project, "a": ids[0], "b": ids[1], "w": ws})
        s.commit()
    finally:
        s.close()


def _stand_in_for_the_service(monkeypatch, embedded):
    """handlers_codegraph builds its service here: the real class, with the embedding model stood in for."""
    from modules.codegraph.codegraph_service import CodeGraphService
    from modules.tools.discovery import handlers_codegraph

    async def generate_embedding(query):
        embedded.append(query)
        return [0.1, 0.2, 0.3]

    def service(db):
        built = CodeGraphService.__new__(CodeGraphService)
        built.db = db
        built.embedding_manager = NS(generate_embedding=generate_embedding)
        built._vector_store = None
        return built

    monkeypatch.setattr(handlers_codegraph, "_service", service)


@pytest.fixture
def code(new_session, monkeypatch):
    ws, other = make_workspace(new_session, "prd299-codegraph"), make_workspace(new_session, "prd299-codegraph-other")
    _project(new_session, ws, "shop", OURS)
    _project(new_session, other, "shop", THEIR_SHOP)
    _project(new_session, other, ONLY_THEIRS, THEIR_LEDGER)
    embedded = []
    _stand_in_for_the_service(monkeypatch, embedded)
    key = mint_server_key(new_session, ws, CODEGRAPH)
    yield NS(ws=ws, key=key["key"], embedded=embedded, client=route_client(monkeypatch))
    drop_workspace(new_session, ws, TABLES)
    drop_workspace(new_session, other, TABLES)


def _call(code, name, arguments=None, key=None):
    reply = call_tool(code.client, key or code.key, name, arguments)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _run(code, name, params=None):
    return _call(code, "run_action", {"action": name, "params": params or {}})


def _reads_nothing_of_theirs(answer):
    for theirs in THEIRS:
        assert theirs not in str(answer), theirs


def test_a_key_lists_its_own_projects_without_the_address_their_code_came_from(new_session, code):
    from modules.tools.discovery import handlers_codegraph

    for listed in (_call(code, LISTING), _run(code, LISTING)):
        assert listed["project_count"] == 1 and SOURCE_HOST not in str(listed)
        (row,) = listed["projects"]
        assert SOURCE_ADDRESS not in row
        assert (row["name"], row["source_type"], row["branch"], row["status"]) == ("shop", "github", "main", "active")
        _reads_nothing_of_theirs(listed)
    s = new_session()
    try:
        owners = asyncio.run(handlers_codegraph.codegraph_list_projects(s, uuid.UUID(code.ws), {}))
    finally:
        s.close()
    assert [row[SOURCE_ADDRESS] for row in owners["projects"]] == [f"https://{SOURCE_HOST}/acme/shop"]


def test_a_key_finds_its_own_workspaces_symbols_with_their_code(code):
    found = _call(code, "platform_codegraph_get_symbol", ARGUMENTS["platform_codegraph_get_symbol"])
    assert [(row["qualified_name"], row["code_snippet"]) for row in found["results"]] == [
        ("shop/cart.py::checkout", CHECKOUT_CODE)]
    assert found["project"] == "shop" and found["index_status"] == "active"
    searched = _run(code, "platform_codegraph_search", ARGUMENTS["platform_codegraph_search"])
    assert searched["mode"] == "fuzzy" and [row["name"] for row in searched["results"]] == ["charge"]
    theirs = _run(code, "platform_codegraph_search", {"project": "shop", "query": "refund", "mode": "fuzzy", "limit": 5})
    assert theirs["count"] == 0 and theirs["results"] == [] and "elsewhere/" not in str(theirs)
    for answer in (found, searched):
        _reads_nothing_of_theirs(answer)


def test_a_keys_call_graph_dependencies_and_architecture_walk_its_own_project(code):
    calls = _call(code, "platform_codegraph_call_graph", {"project": "shop", "symbol": "checkout", "depth": 2})
    assert sorted(node["name"] for node in calls["nodes"]) == ["charge", "checkout"]
    assert [(edge["to"], edge["type"]) for edge in calls["edges"]] == [("shop/pay.py::charge", "calls")]
    used_by = _run(code, "platform_codegraph_dependencies",
                   {"project": "shop", "symbol": "charge", "direction": "dependents"})
    assert [(row["name"], row["file"]) for row in used_by["dependents"]] == [("checkout", "shop/cart.py")]
    overview = _run(code, "platform_codegraph_architecture", {"project": "shop"})
    assert (overview["project_name"], overview["total_symbols"]) == ("shop", 2)
    assert sorted(overview["files"]) == ["shop/cart.py", "shop/pay.py"]
    assert overview["relationship_type_counts"] == {"calls": 1}
    for answer in (calls, used_by, overview):
        _reads_nothing_of_theirs(answer)


def test_a_project_only_another_workspace_indexed_is_not_found(code):
    for name, arguments in ARGUMENTS.items():
        reply = call_tool(code.client, code.key, name, {**arguments, "project": ONLY_THEIRS})
        assert (reply["isError"], tool_text(reply)) == (True, NOT_FOUND), name
    by_meaning = call_tool(code.client, code.key, "platform_codegraph_search",
                           {"project": ONLY_THEIRS, "query": "post an entry", "mode": "semantic"})
    assert (by_meaning["isError"], tool_text(by_meaning)) == (True, NOT_FOUND)
    assert code.embedded == []


def test_a_key_is_listed_the_code_reads_and_a_key_without_codegraph_read_none(new_session, code):
    listed = {tool["name"] for tool in list_tools(code.client, code.key, list_all=True)}
    assert set(OFFERED_HERE) <= listed
    documents = mint_server_key(new_session, code.ws, DOCUMENTS_ONLY)["key"]
    assert {tool["name"] for tool in list_tools(code.client, documents, list_all=True)}.isdisjoint(OFFERED_HERE)
    for name in OFFERED_HERE:
        arguments = ARGUMENTS.get(name, {})  # the listing takes none
        by_name = call_tool(code.client, documents, name, arguments)
        assert (by_name["isError"], tool_text(by_name)) == (True, SERVER_KEY_REFUSAL), name
        via_run = call_tool(code.client, documents, "run_action", {"action": name, "params": arguments})
        assert (via_run["isError"], tool_text(via_run)) == (True, SERVER_KEY_REFUSAL), name
