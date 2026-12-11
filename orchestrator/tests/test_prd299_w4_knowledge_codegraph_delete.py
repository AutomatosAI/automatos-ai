"""PRD-299 Wave 4 (the code graph): a server key holding codegraph:write asks a person to delete an indexed code
project, over MCP (``platform_codegraph_delete_project``, the action for DELETE /api/code-graph/projects/{id}).

Through POST /api/v1/mcp with real keys and two workspaces, the code graph's service built as
tests/test_prd299_w3_key_codegraph_writes.py builds it (no embedding manager):

- the call waits for a person: one approval row naming the key, a card naming the project by its name and saying it
  is deleted with everything indexed from it, never its stored address, and nothing deleted;
- a call the key's rule refuses is answered with its sentence and nobody is asked: another workspace's project
  (answered as one that does not exist), a project being indexed, a project sent as null;
- granted, the delete runs once, in the key's own workspace only, and the approval keeps a summary of the run;
- a granted run that does not succeed reads one fixed sentence;
- a key without codegraph:write is refused; off a key's turn the handler deletes and answers as the service does,
  and a card never asks about a project the workspace does not have.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery import codegraph_delete_key_writes as rules
from modules.tools.discovery import codegraph_key_writes as index_rules
from tests.helpers_prd299 import drop_workspace, make_workspace, mint_server_key, route_client
from tests.helpers_prd299_w3_outside import grant, grant_it, grants, on_a_keys_turn, quiet, refused, run, scalar, waits

WRITE = ("mcp:connect", "codegraph:write")
READ_ONLY = ("mcp:connect", "codegraph:read")
DELETE = rules.DELETE
TABLES = ("approval_grants", "tool_execution_logs", "codegraph_projects", "sdk_api_keys")
OUR_ADDRESS = "https://github.com/acme/shop"
THEIR_ADDRESS = "https://github.com/elsewhere/ledger"
NAMED = "SELECT count(*) FROM codegraph_projects WHERE name = :n AND workspace_id = CAST(:w AS uuid)"
PROJECTS = "SELECT count(*) FROM codegraph_projects WHERE workspace_id = CAST(:w AS uuid)"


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
                       "total_files, total_symbols, last_indexed) VALUES (:n, 'github', :url, 'main', :status, "
                       "CAST(:w AS uuid), 3, 9, NOW())"),
                  {"n": name, "url": address, "status": status, "w": ws})
        s.commit()
    finally:
        s.close()


def _service_without_embeddings(monkeypatch):
    """handlers_codegraph._service built with the session alone (no embedding manager), as wave 3's tests build it."""
    from modules.codegraph.codegraph_service import CodeGraphService
    from modules.tools.discovery import handlers_codegraph

    def service(db):
        built = CodeGraphService.__new__(CodeGraphService)
        built.db = db
        return built

    monkeypatch.setattr(handlers_codegraph, "_service", service)


@pytest.fixture
def repo(new_session, monkeypatch):
    quiet(monkeypatch)
    _service_without_embeddings(monkeypatch)
    ws, other = make_workspace(new_session, "prd299-w4-cg-delete"), make_workspace(new_session, "prd299-w4-cg-other")
    _project(new_session, ws, "shop", OUR_ADDRESS)
    _project(new_session, ws, "busy", OUR_ADDRESS + "-busy", status="indexing")
    _project(new_session, other, "ledger", THEIR_ADDRESS)
    _project(new_session, other, "shop", THEIR_ADDRESS + "-shop")
    key = mint_server_key(new_session, ws, WRITE)
    yield NS(ws=ws, other=other, key=key["key"], key_id=key["id"], client=route_client(monkeypatch),
             new_session=new_session)
    for workspace in (ws, other):
        drop_workspace(new_session, workspace, TABLES)


def _nothing_deleted(repo):
    assert scalar(repo.new_session, PROJECTS, w=repo.ws) == 2
    assert scalar(repo.new_session, PROJECTS, w=repo.other) == 2


def test_a_keys_delete_waits_for_a_person_with_one_approval_and_nothing_deleted(repo):
    approval_id = waits(run(repo.client, repo.key, DELETE, {"project": "shop"}), DELETE)
    assert grants(repo.new_session, repo.ws) == 1
    card = grant(repo.new_session, approval_id)
    assert card.details["asked_by"]["key"] == f"sdk:{repo.key_id}"
    assert f"'shop' ({rules.DELETE_CALLED})" in card.reason
    assert OUR_ADDRESS not in card.reason
    _nothing_deleted(repo)


@pytest.mark.parametrize("params, says", [
    ({"project": "ledger"}, index_rules.NOT_FOUND.format(project="ledger")),
    ({"project": "busy"}, index_rules.BEING_INDEXED.format(project="busy")),
    ({"project": None}, index_rules.PROJECT_REQUIRED),
])
def test_a_call_the_keys_rule_refuses_is_answered_and_nobody_is_asked(repo, params, says):
    assert refused(run(repo.client, repo.key, DELETE, params)) == says
    assert grants(repo.new_session, repo.ws) == 0
    _nothing_deleted(repo)


def test_the_rule_refuses_a_name_longer_than_a_project_name_may_be(repo):
    long_name = "x" * (index_rules.PROJECT_NAME_MAX + 1)
    s = repo.new_session()
    try:
        said = asyncio.run(rules.key_rule(s, repo.ws, DELETE, {"project": long_name}))
    finally:
        s.close()
    assert said == {"success": False, "error": index_rules.NAME_TOO_LONG}


def test_granted_the_delete_runs_once_in_the_keys_own_workspace(repo):
    approval_id = waits(run(repo.client, repo.key, DELETE, {"project": "shop"}), DELETE)
    grant_it(repo.new_session, repo.ws, approval_id)
    assert scalar(repo.new_session, NAMED, n="shop", w=repo.ws) == 0
    assert scalar(repo.new_session, NAMED, n="busy", w=repo.ws) == 1
    assert scalar(repo.new_session, NAMED, n="shop", w=repo.other) == 1  # the other workspace's 'shop' stays
    result = grant(repo.new_session, approval_id).details["executed_result"]
    assert result["success"] is True


def _on_the_keys_turn(repo, params):
    from modules.tools.discovery.handlers_codegraph_delete import codegraph_delete_project

    s = repo.new_session()
    try:
        with on_a_keys_turn(WRITE, key=f"sdk:{repo.key_id}"):
            return asyncio.run(codegraph_delete_project(s, uuid.UUID(repo.ws), params))
    finally:
        s.close()


def test_a_granted_run_meets_the_rule_again_and_a_failure_reads_one_fixed_sentence(repo, monkeypatch):
    from modules.codegraph.codegraph_service import CodeGraphService

    assert _on_the_keys_turn(repo, {"project": "busy"}) == {
        "success": False, "error": index_rules.BEING_INDEXED.format(project="busy")}

    def fails(self, project_id, workspace_id=None):
        raise RuntimeError(f"could not reach {OUR_ADDRESS}")

    monkeypatch.setattr(CodeGraphService, "delete_project", fails)
    assert _on_the_keys_turn(repo, {"project": "shop"}) == {"success": False, "error": rules.RUN_FAILED}
    _nothing_deleted(repo)


def test_on_a_keys_turn_the_answer_names_what_was_removed(repo):
    answer = _on_the_keys_turn(repo, {"project": "shop"})
    assert answer["success"] is True and answer["project_name"] == "shop"
    assert (answer["files_removed"], answer["symbols_removed"]) == (3, 9)
    assert OUR_ADDRESS not in str(answer)


def _twin(new_session, ws, status, days_ago):
    """A second project named 'twin' in ``ws``, indexed ``days_ago`` days ago."""
    s = new_session()
    try:
        s.execute(text("INSERT INTO codegraph_projects (name, source_type, source_url, branch, status, workspace_id, "
                       "total_files, total_symbols, last_indexed) VALUES ('twin', 'github', :url, 'main', :status, "
                       "CAST(:w AS uuid), 1, 1, NOW() - make_interval(days => :days))"),
                  {"url": f"{OUR_ADDRESS}-{status}", "status": status, "w": ws, "days": days_ago})
        s.commit()
    finally:
        s.close()


TWIN_STATUS = ("SELECT status FROM codegraph_projects WHERE name = 'twin' AND workspace_id = CAST(:w AS uuid) "
               "ORDER BY status")


def test_of_two_projects_of_one_name_the_rule_checks_the_one_the_delete_would_remove(repo):
    _twin(repo.new_session, repo.ws, "active", days_ago=3)
    _twin(repo.new_session, repo.ws, "indexing", days_ago=0)
    assert _on_the_keys_turn(repo, {"project": "twin"}) == {
        "success": False, "error": index_rules.BEING_INDEXED.format(project="twin")}
    assert scalar(repo.new_session, NAMED, n="twin", w=repo.ws) == 2


def test_of_two_projects_of_one_name_the_delete_removes_the_one_the_rule_checked(repo):
    _twin(repo.new_session, repo.ws, "indexing", days_ago=3)
    _twin(repo.new_session, repo.ws, "active", days_ago=0)
    answer = _on_the_keys_turn(repo, {"project": "twin"})
    assert answer["success"] is True and answer["project_name"] == "twin"
    assert scalar(repo.new_session, TWIN_STATUS, w=repo.ws) == "indexing"
    assert scalar(repo.new_session, NAMED, n="twin", w=repo.ws) == 1


def test_a_key_without_codegraph_write_is_refused(repo):
    reader = mint_server_key(repo.new_session, repo.ws, READ_ONLY)["key"]
    assert refused(run(repo.client, reader, DELETE, {"project": "shop"})) == SERVER_KEY_REFUSAL
    assert grants(repo.new_session, repo.ws) == 0
    _nothing_deleted(repo)


def test_off_a_keys_turn_the_handler_deletes_and_answers_as_the_service_does(repo):
    from modules.tools.discovery.handlers_codegraph_delete import NOT_FOUND, codegraph_delete_project

    s = repo.new_session()
    try:
        gone = asyncio.run(codegraph_delete_project(s, uuid.UUID(repo.ws), {"project": "shop"}))
        theirs = asyncio.run(codegraph_delete_project(s, uuid.UUID(repo.ws), {"project": "ledger"}))
    finally:
        s.close()
    assert gone == {"success": True, "message": "Project deleted successfully", "project_name": "shop",
                    "files_removed": 3, "symbols_removed": 9}
    assert theirs == {"success": False, "error": NOT_FOUND.format(project="ledger")}
    assert scalar(repo.new_session, NAMED, n="ledger", w=repo.other) == 1


def test_a_card_on_any_turn_names_the_project_and_never_asks_about_one_that_is_not_there(repo):
    from modules.tools.execution.subject_targets import named_subject, resolve_targets

    s = repo.new_session()
    try:
        found, missing = resolve_targets(s, uuid.UUID(repo.ws), {"project": "shop"}, DELETE)
        none, gone = resolve_targets(s, uuid.UUID(repo.ws), {"project": "ledger"}, DELETE)
    finally:
        s.close()
    assert missing == [] and named_subject(found) == f" on 'shop' ({rules.DELETE_CALLED})"
    assert none == [] and [target.why for target in gone] == [index_rules.NOT_FOUND.format(project="ledger")]
