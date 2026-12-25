# ruff: noqa: F811 - the fixtures imported below are used by name
"""What a code project is indexed from: the address, branch and exclude patterns stored with it.

- They change only when a run that read others has succeeded. A run that fails leaves them, so that Re-index
  and pushes go on as before. A new project has the ones it was added with from the start.
- An agent that names no branch reads the stored one, or ``main`` for a new project.
- A push follows the branch that was indexed last.
- A run with other settings waits for a write of the map, and the event loop goes on.
- A run that began with the old ones stores no map once another run has stored new ones.
- A change of them asked for on the page is in the audit log as that person's, although it is stored after the
  request has ended.

Real Postgres; the clone and the embeddings are stood in. No network.
"""
from __future__ import annotations

import asyncio
import threading
import uuid
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import text

import api.codegraph as codegraph_api
from core.monitoring.request_context import RequestContextMiddleware
from core.workspaces.audit_actor import ACTOR_PERSON, hold_principal
from modules.codegraph import map_store
from modules.codegraph.codegraph_service import CodeGraphService
from modules.tools.discovery import handlers_codegraph
from tests.helpers_prd313 import BROWSER, as_person, committed_world
from tests.test_code_map_token_and_reindex import (  # noqa: F401 - fixtures used by name
    APP, DOORS, NEW_MAP, NEW_VECTOR, OLD_MAP, REPO, _background_done, _map, _project, _push, _reindex, embedding_column,
    engine, repository, spaces,
)

OTHER_SETTINGS = {"github_url": "https://github.com/acme/other", "branch": "dev", "exclude_patterns": ["docs"]}


def _settings(new_session, pid):
    """What the project is stored as indexed from: its address, branch and exclude patterns."""
    s = new_session()
    row = s.execute(text("SELECT source_url, branch, exclude_patterns FROM codegraph_projects WHERE id = :p"),
                    {"p": pid}).one()
    s.close()
    return row.source_url, row.branch, list(row.exclude_patterns or [])


async def _asked_on_the_page(new_session, ws, **asked):
    await codegraph_api.index_github_repository(
        request=codegraph_api.IndexGitHubRequest(project_name="shop", **asked),
        ctx=NS(workspace_id=uuid.UUID(ws), user=None), service=CodeGraphService(new_session()))
    await _background_done()


async def _asked_of_an_agent(new_session, ws, **asked):
    await handlers_codegraph.codegraph_index(new_session(), uuid.UUID(ws), {"project": "shop", **asked})


@pytest.mark.parametrize("ask", [_asked_on_the_page, _asked_of_an_agent])
def test_a_run_that_fails_leaves_what_the_project_is_indexed_from(new_session, spaces, repository, monkeypatch, ask):
    monkeypatch.setattr(codegraph_api, "require_github_signature", lambda *_a: None)
    repository(APP, None)
    pid = _project(new_session, spaces.other)
    asyncio.run(ask(new_session, spaces.other, **OTHER_SETTINGS))
    assert _map(new_session, pid) == OLD_MAP
    assert _settings(new_session, pid) == (REPO, "main", [])
    assert "shop" in asyncio.run(_push("main"))


@pytest.mark.parametrize("ask", [_asked_on_the_page, _asked_of_an_agent])
def test_a_run_that_succeeds_stores_what_it_was_indexed_from(new_session, spaces, repository, embedding_column, ask):
    repository(APP, NEW_VECTOR)
    pid = _project(new_session, spaces.other)
    asyncio.run(ask(new_session, spaces.other, **OTHER_SETTINGS))
    assert _map(new_session, pid) == NEW_MAP
    assert _settings(new_session, pid) == tuple(OTHER_SETTINGS.values())


@pytest.fixture
def branches_read(repository, monkeypatch):
    """The branch of each clone, in order. The runs fail after it: the embedding provider is down."""
    repository(APP, None)
    clone, read = CodeGraphService._clone_github_repo, []

    async def noted(self, github_url, branch, auth_token):
        read.append(branch)
        return await clone(self, github_url, branch, auth_token)

    monkeypatch.setattr(CodeGraphService, "_clone_github_repo", noted)
    return read


def test_an_agent_that_names_no_branch_reads_the_stored_one(new_session, spaces, branches_read):
    pid = _project(new_session, spaces.other)
    s = new_session()
    s.execute(text("UPDATE codegraph_projects SET branch = 'develop' WHERE id = :p"), {"p": pid})
    s.commit()
    s.close()
    asyncio.run(_asked_of_an_agent(new_session, spaces.other, github_url=REPO))
    assert branches_read == ["develop"] and _settings(new_session, pid) == (REPO, "develop", [])


@pytest.mark.parametrize("named, branch", [({}, "main"), ({"branch": "dev"}, "dev")])
def test_a_new_project_whose_first_run_fails_can_be_indexed_again(new_session, spaces, branches_read, named, branch):
    asyncio.run(_asked_of_an_agent(new_session, spaces.other, github_url=REPO, **named))
    s = new_session()
    pid = s.execute(text("SELECT id FROM codegraph_projects WHERE workspace_id = CAST(:w AS uuid)"),
                    {"w": spaces.other}).scalar()
    s.close()
    assert _settings(new_session, pid) == (REPO, branch, [])
    asyncio.run(_reindex(new_session, spaces.other, pid))
    assert branches_read == [branch, branch]


def test_a_push_follows_the_branch_an_agent_indexed_last(
        new_session, spaces, repository, embedding_column, monkeypatch):
    monkeypatch.setattr(codegraph_api, "require_github_signature", lambda *_a: None)
    repository(APP, NEW_VECTOR)
    _project(new_session, spaces.other)
    asyncio.run(handlers_codegraph.codegraph_index(
        new_session(), uuid.UUID(spaces.other), {"project": "shop", "github_url": REPO, "branch": "dev"}))
    assert "shop" not in asyncio.run(_push("main"))
    assert "shop" in asyncio.run(_push("dev"))


def test_an_index_with_other_settings_waits_for_a_write_and_the_event_loop_goes_on(
        new_session, spaces, repository, embedding_column):
    repository(APP, NEW_VECTOR)
    pid = _project(new_session, spaces.other)
    writing, go_on = threading.Event(), threading.Event()

    def another_runs_write():  # its lock, and the one its new rows keep on the project's row
        s = new_session()
        s.execute(text("SELECT pg_advisory_xact_lock(:n, :p)"), {"n": map_store.WRITE_LOCK_NAMESPACE, "p": pid})
        s.execute(text("SELECT id FROM codegraph_projects WHERE id = :p FOR KEY SHARE"), {"p": pid})
        writing.set()
        told_to_go_on = go_on.wait(20)
        s.commit()
        return told_to_go_on

    async def index_meanwhile():
        write = asyncio.create_task(asyncio.to_thread(another_runs_write))
        assert await asyncio.to_thread(writing.wait, 20)
        call = asyncio.create_task(handlers_codegraph.codegraph_index(
            new_session(), uuid.UUID(spaces.other),
            {"project": "shop", "github_url": REPO, "exclude_patterns": ["docs"]}))
        await asyncio.sleep(0.5)
        waited = not call.done()
        go_on.set()
        assert await write, "the event loop stood still while the other run wrote"
        await call
        return waited

    assert asyncio.run(index_meanwhile())
    assert _settings(new_session, pid) == (REPO, "main", ["docs"])


@pytest.mark.parametrize("door", ["re-index", "agent re-index", "push webhook"])
def test_a_run_of_the_old_branch_does_not_write_over_the_map_of_the_new_one(
        new_session, spaces, repository, embedding_column, monkeypatch, door):
    monkeypatch.setattr(codegraph_api, "require_github_signature", lambda *_a: None)
    repository(APP, NEW_VECTOR)
    clone = CodeGraphService._clone_github_repo

    async def new_settings_meanwhile(self, github_url, branch, auth_token):
        folder = await clone(self, github_url, branch, auth_token)
        if branch == "main":  # while this run reads the old branch, one with other settings starts and ends
            Path(folder, "only_on_main.py").write_text("def only_on_main():\n    return 1\n")
            await _asked_of_an_agent(new_session, spaces.other, **OTHER_SETTINGS)
        return folder

    monkeypatch.setattr(CodeGraphService, "_clone_github_repo", new_settings_meanwhile)
    pid = _project(new_session, spaces.other)
    asyncio.run(DOORS[door](new_session, spaces.other, pid))
    assert _settings(new_session, pid) == tuple(OTHER_SETTINGS.values())
    assert _map(new_session, pid) == NEW_MAP


@pytest.fixture
def owner(new_session):
    """A person and the workspace that is theirs."""
    with committed_world() as world:
        yield world
        s = new_session.sweep()
        s.execute(text("DELETE FROM codegraph_projects WHERE workspace_id = CAST(:w AS uuid)"), {"w": world.workspace})
        s.commit()
        s.close()


def test_new_settings_asked_for_on_the_page_are_recorded_as_that_persons_change(
        new_session, spaces, owner, repository, embedding_column):
    repository(APP, NEW_VECTOR)
    pid = _project(new_session, owner.workspace)

    async def route(_scope, _receive, _send):
        ctx = as_person(owner)
        hold_principal(ctx)
        await codegraph_api.index_github_repository(
            request=codegraph_api.IndexGitHubRequest(project_name="shop", **OTHER_SETTINGS),
            ctx=ctx, service=CodeGraphService(new_session()))

    async def asked_in_a_request():
        scope = {"type": "http", "method": "POST", "path": "/api/code-graph/index/github", "query_string": b"",
                 "headers": [(b"user-agent", BROWSER.encode())], "client": ("203.0.113.9", 4000)}
        await RequestContextMiddleware(route)(scope, None, None)
        assert owner.rows("code_project:updated") == []  # the request has ended, and the run has yet to begin
        await _background_done()

    asyncio.run(asked_in_a_request())
    assert _settings(new_session, pid) == tuple(OTHER_SETTINGS.values())
    [row] = owner.rows("code_project:updated")
    assert (row.actor_type, row.user_id, row.user_agent) == (ACTOR_PERSON, owner.person, BROWSER)
    assert row.details["after"] == {"branch": "dev"}
