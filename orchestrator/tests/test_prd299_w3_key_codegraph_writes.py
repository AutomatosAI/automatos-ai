"""PRD-299 Wave 3 (the code graph): a server key holding codegraph:write asks to index a repository, index a
project again, or index it on every push, over MCP. Each waits for a person on every call.

Through POST /api/v1/mcp with real keys and two workspaces, the code graph's service built as
tests/test_prd299_w3_key_reads_codegraph.py builds it, with its index run (the clone, the parse and the embedding
calls: ``CodeGraphService.index_github_project``) and the install's git connection (``_github_token``) stood in
and recorded:

- each call the key's rule passes waits for a person: one approval row naming the key, a card naming the
  repository or the project, and nothing else (no project row made or changed, the index run and the git
  connection never reached);
- a call the rule refuses is answered with its sentence and nobody is asked: an address off the code graph's
  allowlist or not https, a project name the workspace already has, another workspace's project (answered as one
  that does not exist), a project being indexed, ``enabled`` given as text;
- granted, the push switch runs once as the key's and changes only the key's workspace's project;
- the granted index and reindex, entered on the key's turn, meet the rule again, never give back a stored
  address, and a run that does not succeed reads one fixed sentence;
- a key without the scope is refused each, and off a key's turn the handlers run as before.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery import codegraph_key_writes as rules
from tests.helpers_prd299 import drop_workspace, make_workspace, mint_server_key, route_client
from tests.helpers_prd299_w3_outside import (
    grant,
    grant_it,
    grants,
    on_a_keys_turn,
    quiet,
    refused,
    run,
    scalar,
    waits,
)

WRITE = ("mcp:connect", "codegraph:write")
READ_ONLY = ("mcp:connect", "codegraph:read")
INDEX, REINDEX, AUTO = rules.INDEX, rules.REINDEX, rules.AUTO_REINDEX
TABLES = ("approval_grants", "tool_execution_logs", "codegraph_projects", "sdk_api_keys")
OUR_ADDRESS = "https://github.com/acme/shop"
THEIR_ADDRESS = "https://github.com/elsewhere/ledger"
NEW_ADDRESS = "https://github.com/acme/storefront"
PROJECTS = "SELECT count(*) FROM codegraph_projects WHERE workspace_id = CAST(:w AS uuid)"
AUTO_OF = "SELECT auto_reindex FROM codegraph_projects WHERE name = :n AND workspace_id = CAST(:w AS uuid)"


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _project(new_session, ws, name, address, status="active"):
    s = new_session()
    try:
        s.execute(text("INSERT INTO codegraph_projects (name, source_type, source_url, branch, status, workspace_id, "
                       "last_indexed) VALUES (:n, 'github', :url, 'main', :status, CAST(:w AS uuid), NOW())"),
                  {"n": name, "url": address, "status": status, "w": ws})
        s.commit()
    finally:
        s.close()


def _stand_in_for_the_index_run(monkeypatch, outcome=None):
    """The code graph's service with its index run stood in, and the install's git connection; both recorded."""
    from modules.codegraph.codegraph_service import CodeGraphService
    from modules.tools.discovery import handlers_codegraph

    seen = NS(indexed=[], tokens=[])

    async def index_github_project(self, **kwargs):
        seen.indexed.append(kwargs)
        if isinstance(outcome, Exception):
            raise outcome
        return {"project_id": 1, "project_name": kwargs["project_name"], "total_files": 3, "total_symbols": 9,
                "duration_seconds": 0.1, "status": "success", "source_url": kwargs["github_url"]}

    async def github_token():
        seen.tokens.append(True)
        return None

    def service(db):
        built = CodeGraphService.__new__(CodeGraphService)
        built.db = db
        return built

    monkeypatch.setattr(CodeGraphService, "index_github_project", index_github_project)
    monkeypatch.setattr(handlers_codegraph, "_service", service)
    monkeypatch.setattr(handlers_codegraph, "_github_token", github_token)
    return seen


@pytest.fixture
def repo(new_session, monkeypatch):
    quiet(monkeypatch)
    seen = _stand_in_for_the_index_run(monkeypatch)
    ws, other = make_workspace(new_session, "prd299-codegraph-w"), make_workspace(new_session, "prd299-codegraph-o")
    _project(new_session, ws, "shop", OUR_ADDRESS)
    _project(new_session, ws, "busy", OUR_ADDRESS + "-busy", status="indexing")
    _project(new_session, other, "ledger", THEIR_ADDRESS)
    _project(new_session, other, "shop", THEIR_ADDRESS + "-shop")
    key = mint_server_key(new_session, ws, WRITE)
    yield NS(ws=ws, other=other, key=key["key"], key_id=key["id"], seen=seen, client=route_client(monkeypatch),
             new_session=new_session)
    for workspace in (ws, other):
        drop_workspace(new_session, workspace, TABLES)


def _nothing_ran(repo, projects=2):
    assert repo.seen.indexed == [] and repo.seen.tokens == []
    assert scalar(repo.new_session, PROJECTS, w=repo.ws) == projects
    assert scalar(repo.new_session, AUTO_OF, n="shop", w=repo.ws) is False


@pytest.mark.parametrize("action, params, named", [
    (INDEX, {"project": "shop-web", "github_url": NEW_ADDRESS}, f"'{NEW_ADDRESS}' (repository"),
    (REINDEX, {"project": "shop"}, "'shop' (code project, to be indexed again"),
    (AUTO, {"project": "shop", "enabled": True}, "'shop' (code project, to be indexed again on every push"),
])
def test_each_call_waits_for_a_person_with_one_approval_and_nothing_else(repo, action, params, named):
    approval_id = waits(run(repo.client, repo.key, action, params), action)
    assert grants(repo.new_session, repo.ws) == 1
    card = grant(repo.new_session, approval_id)
    assert card.details["asked_by"]["key"] == f"sdk:{repo.key_id}" and named in card.reason
    assert OUR_ADDRESS not in card.reason  # a card never names a project's stored address
    _nothing_ran(repo)


@pytest.mark.parametrize("action, params, says", [
    (INDEX, {"project": "x", "github_url": "https://gitlab.evil.test/acme/x"},
     rules.ADDRESS_REFUSED.format(reason="Domain not in allowlist: gitlab.evil.test")),
    (INDEX, {"project": "x", "github_url": "http://github.com/acme/x"},
     rules.ADDRESS_REFUSED.format(reason="Only HTTPS URLs are allowed (got: http)")),
    (INDEX, {"project": "x", "github_url": "https://github.com/acme/x", "branch": "--upload-pack=x"},
     rules.BRANCH_REFUSED.format(reason="Branch name must not start with a dash")),
    (INDEX, {"project": "shop", "github_url": NEW_ADDRESS}, rules.PROJECT_EXISTS.format(project="shop")),
    (REINDEX, {"project": "ledger"}, rules.NOT_FOUND.format(project="ledger")),
    (REINDEX, {"project": "busy"}, rules.BEING_INDEXED.format(project="busy")),
    (AUTO, {"project": "ledger", "enabled": True}, rules.NOT_FOUND.format(project="ledger")),
    (AUTO, {"project": "shop", "enabled": "yes"}, rules.ENABLED_REQUIRED),
])
def test_a_call_the_keys_rule_refuses_is_answered_and_nobody_is_asked(repo, action, params, says):
    assert refused(run(repo.client, repo.key, action, params)) == says
    assert grants(repo.new_session, repo.ws) == 0
    _nothing_ran(repo)
    assert scalar(repo.new_session, PROJECTS, w=repo.other) == 2


def test_an_index_call_with_no_address_is_refused_by_the_executor_and_by_the_rule(repo):
    """The executor refuses a call that leaves out a required parameter before the key's rule is reached,
    naming what is missing; the rule itself refuses the same call in its own sentence. Nobody is asked."""
    said = refused(run(repo.client, repo.key, INDEX, {"project": "x"}))
    assert "github_url" in said and "Missing required params" in said
    assert grants(repo.new_session, repo.ws) == 0
    _nothing_ran(repo)
    assert asyncio.run(rules.key_rule(None, repo.ws, INDEX, {"project": "x"})) == {
        "success": False, "error": rules.INDEX_NEEDS}


def test_granted_the_push_switch_runs_once_as_the_key_in_its_own_workspace(repo):
    approval_id = waits(run(repo.client, repo.key, AUTO, {"project": "shop", "enabled": True}), AUTO)
    grant_it(repo.new_session, repo.ws, approval_id)
    assert scalar(repo.new_session, AUTO_OF, n="shop", w=repo.ws) is True
    assert scalar(repo.new_session, AUTO_OF, n="shop", w=repo.other) is False
    # the approval keeps a summary of the run (whether it ran, and ids), never the handler's whole answer
    result = grant(repo.new_session, approval_id).details["executed_result"]
    assert result["success"] is True and "source_url" not in result


def _on_the_keys_turn(repo, handler, params):
    s = repo.new_session()
    try:
        with on_a_keys_turn(WRITE, key=f"sdk:{repo.key_id}"):
            return asyncio.run(handler(s, uuid.UUID(repo.ws), params))
    finally:
        s.close()


def test_the_granted_index_and_reindex_never_give_back_a_stored_address(repo):
    from modules.tools.discovery import handlers_codegraph as handlers

    indexed = _on_the_keys_turn(repo, handlers.codegraph_index, {"project": "shop-web", "github_url": NEW_ADDRESS})
    again = _on_the_keys_turn(repo, handlers.codegraph_reindex, {"project": "shop"})
    assert indexed["success"] is True and again["success"] is True
    assert "source_url" not in indexed and "source_url" not in again and OUR_ADDRESS not in str(again)
    assert [(call["project_name"], call["github_url"]) for call in repo.seen.indexed] == [
        ("shop-web", NEW_ADDRESS), ("shop", OUR_ADDRESS)]  # a reindex reads the key's own workspace's row


def test_the_granted_reindex_meets_the_rule_again(repo):
    from modules.tools.discovery import handlers_codegraph as handlers

    s = repo.new_session()
    s.execute(text("UPDATE codegraph_projects SET status = 'indexing' WHERE name = 'shop' "
                   "AND workspace_id = CAST(:w AS uuid)"), {"w": repo.ws})
    s.commit()
    s.close()
    answer = _on_the_keys_turn(repo, handlers.codegraph_reindex, {"project": "shop"})
    assert answer == {"success": False, "error": rules.BEING_INDEXED.format(project="shop")}
    assert repo.seen.indexed == []


def test_a_granted_run_that_does_not_succeed_reads_one_fixed_sentence(repo, monkeypatch):
    from modules.tools.discovery import handlers_codegraph as handlers

    seen = _stand_in_for_the_index_run(monkeypatch, ValueError(
        f"Failed to clone repository {OUR_ADDRESS}: fatal: could not read Username for 'https://github.com'"))
    answer = _on_the_keys_turn(repo, handlers.codegraph_reindex, {"project": "shop"})
    assert answer == {"success": False, "error": rules.RUN_FAILED[REINDEX]}
    assert len(seen.indexed) == 1


def test_a_key_without_codegraph_write_is_refused_each(repo):
    reader = mint_server_key(repo.new_session, repo.ws, READ_ONLY)["key"]
    for action, params in ((INDEX, {"project": "x", "github_url": NEW_ADDRESS}), (REINDEX, {"project": "shop"}),
                           (AUTO, {"project": "shop", "enabled": True})):
        assert refused(run(repo.client, reader, action, params)) == SERVER_KEY_REFUSAL, action
    assert grants(repo.new_session, repo.ws) == 0
    _nothing_ran(repo)


def test_off_a_keys_turn_the_handlers_run_as_before(repo):
    from modules.tools.discovery import handlers_codegraph as handlers

    s = repo.new_session()
    try:
        indexed = asyncio.run(handlers.codegraph_index(
            s, uuid.UUID(repo.ws), {"project": "shop", "github_url": NEW_ADDRESS}))
    finally:
        s.close()
    assert indexed["success"] is True and indexed["source_url"] == NEW_ADDRESS
    assert repo.seen.indexed[0]["project_name"] == "shop" and repo.seen.tokens == [True]
