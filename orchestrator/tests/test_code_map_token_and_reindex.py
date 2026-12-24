"""Which GitHub token reads a repository for a workspace, and a re-index that fails keeps the old map.

- The workspace's own GitHub App reads its repositories, on the App's own host only. The install's token
  (``GITHUB``) is for the install's own workspace only (``install_credentials.install_workspace_id``):
  through the first index, Re-index, the agent's tools, the push webhook and a playbook step's git setup.
- A re-index writes its map in one transaction, after the clone, the parse and the embeddings: whatever
  fails, the old map stays.
- That transaction is the write's own: a run cancelled meanwhile leaves the whole old map or the whole
  new one. Writes of one project take turns, and hold up nothing else that updates its row.
- A run of the changed files keeps the links that unchanged files have into them, and leaves out what the
  project was added without. A push re-indexes the projects of its own branch, the last one indexed. An index
  with other settings waits for a write of the map, and the event loop goes on.
- An embedding model with another vector size: every project can be indexed again, and until then it
  keeps its symbols and says that it needs it.
- The git bridge reads the workspace's GitHub App as the real lookup returns it.

Real Postgres; the clone, the embeddings and GitHub are stood in. No network.
"""
from __future__ import annotations

import asyncio
import json
import threading
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS

import httpx
import pytest
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from sqlalchemy import text

import api.codegraph as codegraph_api
from config import config
from core.credentials.drivers import github_app
from core.credentials.encryption import get_encryption_service, reset_encryption_service
from core.models.credentials import Credential, CredentialType
from modules.codegraph import map_store
from modules.codegraph.codegraph_service import CodeGraphService
from modules.codegraph.github_auth import resolve_github_token
from modules.tools.discovery import handlers_codegraph
from services.git_proxy import workspace_git_bridge
from tests import helpers_playbook_run as playbook
from tests.helpers_prd299 import drop_workspace, make_workspace

INSTALL_TOKEN = "install-token"
APP_TOKEN = "app-token"
REPO = "https://github.com/acme/shop"
TABLES = ("codegraph_projects", "sandbox_git_grants", "credentials")
OLD_VECTOR, NEW_VECTOR = [0.1, 0.2, 0.3], [0.4, 0.5, 0.6]


@pytest.fixture(scope="module")
def engine():
    from core.database.database import engine as real

    try:
        with real.connect() as conn:
            if conn.execute(text("SELECT to_regclass('codegraph_projects')")).scalar() is None:
                pytest.skip("the test database has no code graph tables")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"no database: {type(exc).__name__}")
    return real


@pytest.fixture
def spaces(new_session, monkeypatch):
    """The install's own workspace and another one, on an install with a GitHub token of its own."""
    own, other = make_workspace(new_session, "code-map-own"), make_workspace(new_session, "code-map-other")
    monkeypatch.setattr(type(config), "PLATFORM_KEY_WORKSPACE_ID", own)
    monkeypatch.setattr(type(config), "GITHUB_PAT", INSTALL_TOKEN)
    monkeypatch.setattr(type(config), "GITHUB_APP_ID", "")
    monkeypatch.setattr(type(config), "CREDENTIAL_ENCRYPTION_KEY", Fernet.generate_key().decode())
    reset_encryption_service()
    github_app.clear_token_cache()
    yield NS(own=own, other=other)
    for workspace in (own, other):
        drop_workspace(new_session, workspace, TABLES)
    reset_encryption_service()
    github_app.clear_token_cache()


def _project(new_session, ws, name="shop"):
    """An indexed project: two files, a symbol in each, one link. Its id."""
    s = new_session()
    pid = s.execute(text(
        "INSERT INTO codegraph_projects (name, source_type, source_url, branch, status, workspace_id, auto_reindex, "
        "total_symbols) VALUES (:n, 'github', :u, 'main', 'active', CAST(:w AS uuid), true, 2) RETURNING id"),
        {"n": name, "u": REPO, "w": ws}).scalar()
    ids = []
    for path in ("app.py", "old.py"):
        s.execute(text("INSERT INTO codegraph_files (project_id, file_path, file_hash, workspace_id) "
                       "VALUES (:p, :f, 'old-hash', CAST(:w AS uuid))"), {"p": pid, "f": path, "w": ws})
        ids.append(s.execute(text(
            "INSERT INTO codegraph_symbols (project_id, symbol_type, name, qualified_name, file_path, workspace_id) "
            "VALUES (:p, 'function', :n, :q, :f, CAST(:w AS uuid)) RETURNING id"),
            {"p": pid, "n": f"old_{path[:3]}", "q": f"{path}::old", "f": path, "w": ws}).scalar())
    s.execute(text("INSERT INTO codegraph_relationships (project_id, from_symbol_id, to_symbol_id, "
                   "relationship_type, workspace_id) VALUES (:p, :a, :b, 'calls', CAST(:w AS uuid))"),
              {"p": pid, "a": ids[0], "b": ids[1], "w": ws})
    s.commit()
    s.close()
    return pid


def _map(new_session, pid):
    """The stored map: its status, files, symbol names and number of links."""
    s = new_session()
    one = {"p": pid}
    stored = NS(
        status=s.execute(text("SELECT status FROM codegraph_projects WHERE id = :p"), one).scalar(),
        files=set(s.execute(text("SELECT file_path FROM codegraph_files WHERE project_id = :p"), one).scalars()),
        symbols=sorted(s.execute(text("SELECT name FROM codegraph_symbols WHERE project_id = :p"), one).scalars()),
        links=s.execute(text("SELECT COUNT(*) FROM codegraph_relationships WHERE project_id = :p"), one).scalar(),
    )
    s.close()  # an open transaction here would hold up a later resize of the embedding column
    return stored


async def _background_done():
    await asyncio.gather(*getattr(codegraph_api.router, "_background_tasks", set()))


async def _reindex(new_session, ws, pid):
    ctx = NS(workspace_id=uuid.UUID(ws), user=None)
    answer = await codegraph_api.reindex_project(project_id=pid, ctx=ctx, service=CodeGraphService(new_session()))
    await _background_done()
    return answer


# ---------------------------------------------------------------------------
# The token
# ---------------------------------------------------------------------------


async def _by_first_index(new_session, ws, _pid):
    await codegraph_api.index_github_repository(
        request=codegraph_api.IndexGitHubRequest(project_name="shop", github_url=REPO),
        ctx=NS(workspace_id=uuid.UUID(ws), user=None), service=CodeGraphService(new_session()))
    await _background_done()


async def _by_agent_index(new_session, ws, _pid):
    await handlers_codegraph.codegraph_index(new_session(), uuid.UUID(ws), {"project": "shop", "github_url": REPO})


async def _by_agent_reindex(new_session, ws, _pid):
    await handlers_codegraph.codegraph_reindex(new_session(), uuid.UUID(ws), {"project": "shop"})


async def _push(branch):
    """A push to ``branch`` of the repository; the projects it re-indexes."""
    push = json.dumps({"ref": f"refs/heads/{branch}", "repository": {"clone_url": REPO + ".git"}}).encode()

    async def body():
        return push

    answer = await codegraph_api.github_push_webhook(NS(body=body), x_hub_signature_256="", x_github_event="push")
    await _background_done()
    return answer["reindexed"]


async def _by_push_webhook(_new_session, _ws, _pid):
    assert "shop" in await _push("main")


DOORS = {"first index": _by_first_index, "re-index": _reindex, "agent index": _by_agent_index,
         "agent re-index": _by_agent_reindex, "push webhook": _by_push_webhook}


@pytest.mark.parametrize("door", DOORS)
@pytest.mark.parametrize("whose, token", [("other", None), ("own", INSTALL_TOKEN)])
def test_the_installs_token_reads_only_for_the_installs_own_workspace(
        new_session, spaces, monkeypatch, door, whose, token):
    used = []

    async def clone(self, github_url, branch, auth_token):
        used.append(auth_token)
        raise ValueError("no clone in this test")

    monkeypatch.setattr(CodeGraphService, "_clone_github_repo", clone)
    monkeypatch.setattr(codegraph_api, "require_github_signature", lambda *_a: None)
    ws = getattr(spaces, whose)
    asyncio.run(DOORS[door](new_session, ws, _project(new_session, ws)))
    assert used == [token]


def test_the_installs_token_goes_to_no_other_host_and_to_nobody_without_an_install_workspace(spaces, monkeypatch):
    for address in ("https://gitlab.com/acme/shop", "https://gitlab.com/github.com/shop"):
        assert asyncio.run(resolve_github_token(spaces.own, address)) is None
    monkeypatch.setattr("core.llm.install_credentials.install_workspace_id", lambda: None)
    assert asyncio.run(resolve_github_token(spaces.own, REPO)) is None


def test_a_token_is_sent_to_github_only(monkeypatch):
    cloned = []
    monkeypatch.setattr("git.Repo.clone_from", lambda url, *_a, **_k: cloned.append(url))
    service = CodeGraphService.__new__(CodeGraphService)
    for address in (REPO, "https://gitlab.com/github.com/shop"):
        asyncio.run(service._clone_github_repo(address, "main", "typed-token"))
    assert "typed-token@github.com/" in cloned[0] and "typed-token" not in cloned[1]


@pytest.fixture
def github_answers(monkeypatch):
    """GitHub mints ``APP_TOKEN``; ``.status`` changes its answer. The repositories asked for are kept."""
    seen = NS(status=201, asked=[])

    async def send(method, url, headers, body, transport):
        seen.asked.append(body["repositories"])
        ends = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
        return httpx.Response(seen.status, json={"token": APP_TOKEN, "expires_at": ends, "permissions": body["permissions"]})

    monkeypatch.setattr(github_app, "_send_github_request", send)
    return seen


@pytest.fixture(scope="module")
def pem():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048).private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()).decode()


def _github_app(new_session, ws, pem, **fields):
    """A stored ``github_app`` credential of the workspace; its id."""
    s = new_session()
    kind = s.query(CredentialType).filter(CredentialType.name == "github_app").first()
    if kind is None:
        kind = CredentialType(name="github_app", display_name="GitHub App", schema_definition=[])
        s.add(kind)
        s.flush()
    values = {"app_id": "101", "installation_id": "999", "private_key_pem": pem, **fields}
    row = Credential(name="our-app", workspace_id=uuid.UUID(ws), credential_type_id=kind.id, is_active=True,
                     encrypted_data=get_encryption_service().encrypt_dict(values))
    s.add(row)
    s.commit()
    return row.id


def test_a_workspaces_own_github_app_comes_first(new_session, spaces, github_answers, pem):
    for ws in (spaces.other, spaces.own):
        _github_app(new_session, ws, pem)
        assert asyncio.run(resolve_github_token(ws, REPO)) == APP_TOKEN
        assert asyncio.run(resolve_github_token(ws, "https://gitlab.com/acme/shop")) is None
    assert github_answers.asked == [["shop"], ["shop"]]  # only the one repository, and never GitLab's


def test_an_app_that_cannot_read_the_repository_gives_no_other_workspaces_token(
        new_session, spaces, github_answers, pem):
    github_answers.status = 422  # the App is not installed on this repository
    for ws, token in ((spaces.other, None), (spaces.own, INSTALL_TOKEN)):
        _github_app(new_session, ws, pem)
        assert asyncio.run(resolve_github_token(ws, REPO)) == token


# ---------------------------------------------------------------------------
# The playbook step
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("install_is_this_workspace", [True, False])
def test_a_playbook_step_gets_the_installs_token_only_in_the_installs_workspace(monkeypatch, install_is_this_workspace):
    ran = []

    async def exec_command(self, command, **_kwargs):
        ran.append(command)
        return {"exit_code": 0, "stdout": ""}

    monkeypatch.setattr("core.workspace_client.WorkspaceClient.exec_command", exec_command)
    monkeypatch.setattr(type(config), "GITHUB_PAT", INSTALL_TOKEN)
    monkeypatch.setattr(type(config), "PLATFORM_KEY_WORKSPACE_ID",
                        str(playbook.WS if install_is_this_workspace else uuid.uuid4()))
    monkeypatch.setattr(type(config), "GITHUB_REPO_NAME", "shop")  # the install's own repository
    command = "cd repos/shop && git pull"
    steps = [{**playbook.MONDAY_DISPATCH[0], "pre_exec": command}]
    playbook.run_playbook(monkeypatch, outcomes=[playbook.done("Pulled.")], step_seconds=1, exec_config={}, steps=steps)
    assert ran[-1] == command
    if install_is_this_workspace:
        assert INSTALL_TOKEN in ran[0] and ran[0].startswith("cd repos/shop && git remote set-url")
        assert ran[1].startswith("cd repos/shop && git checkout -f main")
    else:
        assert ran == [command]


# ---------------------------------------------------------------------------
# The git bridge
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("api_base_url, address", [
    ("https://api.github.com", "https://github.com/acme/shop.git"),
    ("https://ghes.example.com/api/v3", "https://ghes.example.com/acme/shop.git"),
])
def test_a_clone_goes_through_the_proxy_with_the_workspaces_stored_app(new_session, spaces, pem, api_base_url, address):
    app = _github_app(new_session, spaces.other, pem, api_base_url=api_base_url)
    s = new_session()

    def clone(url):
        return workspace_git_bridge.maybe_rewrite_workspace_git_clone(
            s, workspace_id=uuid.UUID(spaces.other), task_id="88", args=url, proxy_base_url="https://git-proxy:8443")

    rewritten, grant = clone(address)
    assert f"/api/git-proxy/{grant.grant_id}/acme/shop.git" in rewritten
    stored = s.execute(text("SELECT credential_id FROM sandbox_git_grants WHERE id = CAST(:g AS uuid)"),
                       {"g": str(grant.grant_id)}).scalar()
    assert stored == app
    assert clone("https://gitlab.com/acme/shop.git") == ("https://gitlab.com/acme/shop.git", None)


def test_an_app_whose_address_is_not_valid_leaves_clones_without_the_proxy(new_session, spaces, pem):
    _github_app(new_session, spaces.other, pem, api_base_url="http://ghes.example.com/api/v3")
    for address in ("https://gitlab.com/acme/shop.git", "https://github.com/acme/shop.git"):
        assert workspace_git_bridge.maybe_rewrite_workspace_git_clone(
            new_session(), workspace_id=uuid.UUID(spaces.other), task_id="88", args=address,
            proxy_base_url="https://git-proxy:8443") == (address, None)


# ---------------------------------------------------------------------------
# The map
# ---------------------------------------------------------------------------

OLD_MAP = NS(status="failed", files={"app.py", "old.py"}, symbols=["old_app", "old_old"], links=1)


class _Embedder:
    """Answers one vector for each text, or fails."""

    def __init__(self, vector):
        self.vector = vector

    def get_provider_info(self):
        return {"provider": "stood in"}

    def get_dimension(self):
        return len(self.vector or OLD_VECTOR)

    async def generate_embeddings_batch(self, texts, max_concurrent=5):
        if self.vector is None:
            raise ValueError("the embedding provider is down")
        return [self.vector for _ in texts]


@pytest.fixture
def repository(monkeypatch, tmp_path):
    """What the clone holds: ``app.py``, changed since the last index. ``old.py`` is gone."""
    def clone_holds(files, vector):
        async def clone(self, github_url, branch, auth_token):
            folder = tmp_path / uuid.uuid4().hex
            folder.mkdir()
            for name, code in files.items():
                (folder / name).parent.mkdir(exist_ok=True)
                (folder / name).write_text(code)
            return str(folder)

        monkeypatch.setattr(CodeGraphService, "_clone_github_repo", clone)
        monkeypatch.setattr(CodeGraphService, "_wanted_embedding_dimension", lambda self: len(vector or OLD_VECTOR))
        monkeypatch.setattr("core.llm.create_embedding_manager", lambda: _Embedder(vector), raising=False)

    return clone_holds


APP = {"app.py": "def new_app():\n    return helper()\n\n\ndef helper():\n    return 1\n"}


def test_a_re_index_whose_clone_fails_keeps_the_old_map(new_session, spaces, monkeypatch):
    async def clone(self, github_url, branch, auth_token):
        raise ValueError("GitHub refused")

    monkeypatch.setattr(CodeGraphService, "_clone_github_repo", clone)
    pid = _project(new_session, spaces.other)
    assert asyncio.run(_reindex(new_session, spaces.other, pid))["status"] == "indexing"
    assert _map(new_session, pid) == OLD_MAP


# The provider is down; or the database takes the clone's first rows and then refuses a vector.
@pytest.mark.parametrize("vector", [None, [float("nan")] * 3])
@pytest.mark.parametrize("door", ["re-index", "agent re-index"])
def test_a_re_index_that_fails_after_the_clone_keeps_the_old_map(new_session, spaces, repository, door, vector):
    repository(APP, vector)
    pid = _project(new_session, spaces.other)
    asyncio.run(DOORS[door](new_session, spaces.other, pid))
    assert _map(new_session, pid) == OLD_MAP


def test_a_re_index_that_reads_no_file_keeps_the_old_map(new_session, spaces, repository, monkeypatch):
    def unreadable(self, file_path, repo_root):
        return None

    repository(APP, NEW_VECTOR)
    monkeypatch.setattr(CodeGraphService, "_parse_file", unreadable)
    pid = _project(new_session, spaces.other)
    asyncio.run(_reindex(new_session, spaces.other, pid))
    assert _map(new_session, pid) == OLD_MAP


@pytest.fixture
def embedding_column(engine, new_session):
    """The symbols' embedding column, as an install's database has it."""
    with engine.begin() as conn:
        if conn.execute(text("SELECT to_regtype('vector')")).scalar() is None:
            pytest.skip("needs pgvector")
        there = conn.execute(text("SELECT 1 FROM information_schema.columns WHERE table_name = 'codegraph_symbols' "
                                  "AND column_name = 'embedding'")).scalar()
        if not there:
            conn.execute(text("ALTER TABLE codegraph_symbols ADD COLUMN embedding vector(3)"))
    yield
    if not there:
        s = new_session.sweep()  # no session of the test may hold the table
        s.execute(text("ALTER TABLE codegraph_symbols DROP COLUMN embedding"))
        s.commit()


def _project_with_vectors(new_session, ws):
    """An indexed project whose symbols have the old model's vectors."""
    pid = _project(new_session, ws)
    s = new_session()
    s.execute(text("UPDATE codegraph_symbols SET embedding = CAST(:v AS vector) WHERE project_id = :p"),
              {"v": str(OLD_VECTOR), "p": pid})
    s.commit()
    s.close()
    return pid


def _without_vector(new_session, pid):
    s = new_session()
    count = s.execute(text("SELECT COUNT(*) FROM codegraph_symbols WHERE project_id = :p AND embedding IS NULL"),
                      {"p": pid}).scalar()
    s.close()
    return count


@pytest.mark.parametrize("vector", [NEW_VECTOR, [*NEW_VECTOR, 0.7]])  # the same size, or a new model's
def test_a_re_index_that_succeeds_replaces_the_whole_map(new_session, spaces, repository, embedding_column, vector):
    repository(APP, vector)
    pid = _project_with_vectors(new_session, spaces.other)
    asyncio.run(_reindex(new_session, spaces.other, pid))
    now = _map(new_session, pid)
    assert (now.status, now.files, now.symbols) == ("active", {"app.py"}, ["helper", "new_app"])
    assert now.links >= 1
    s = new_session()
    stored = s.execute(text("SELECT embedding::text FROM codegraph_symbols WHERE project_id = :p"), {"p": pid}).scalar()
    assert json.loads(stored) == pytest.approx(vector)


def test_an_incremental_index_writes_only_what_changed(new_session, spaces, repository, embedding_column):
    pid = _project(new_session, spaces.other)
    repository(APP, NEW_VECTOR)
    asyncio.run(DOORS["agent re-index"](new_session, spaces.other, pid))
    first = _map(new_session, pid)
    assert (first.status, first.files, first.symbols) == ("active", {"app.py"}, ["helper", "new_app"])

    repository({**APP, "more.py": "def more():\n    return 2\n"}, NEW_VECTOR)
    asyncio.run(DOORS["agent re-index"](new_session, spaces.other, pid))
    second = _map(new_session, pid)
    assert (second.files, second.symbols) == ({"app.py", "more.py"}, ["helper", "more", "new_app"])


NEW_MAP = NS(status="active", files={"app.py"}, symbols=["helper", "new_app"], links=1)


@pytest.mark.parametrize("door", ["re-index", "agent re-index"])
def test_a_new_vector_size_lets_every_project_be_indexed_again(
        new_session, spaces, repository, embedding_column, door):
    ours, theirs = (_project_with_vectors(new_session, ws) for ws in (spaces.own, spaces.other))
    repository(APP, [*NEW_VECTOR, 0.7])

    asyncio.run(DOORS[door](new_session, spaces.own, ours))
    assert _map(new_session, ours) == NEW_MAP
    # The other project's map stays, without its vectors, and says that it needs another run.
    assert _map(new_session, theirs) == NS(**{**vars(OLD_MAP), "status": "pending"})
    assert _without_vector(new_session, theirs) == 2

    asyncio.run(DOORS[door](new_session, spaces.other, theirs))
    for pid in (ours, theirs):
        assert _map(new_session, pid) == NEW_MAP and _without_vector(new_session, pid) == 0


def test_a_run_that_changed_nothing_does_not_hide_that_another_run_cleared_its_vectors(
        new_session, spaces, repository, embedding_column):
    ours, theirs = (_project_with_vectors(new_session, ws) for ws in (spaces.own, spaces.other))
    s = new_session()
    s.execute(text("UPDATE codegraph_projects SET status = 'indexing' WHERE id = :p"), {"p": theirs})  # under way
    s.commit()
    s.close()
    repository(APP, [*NEW_VECTOR, 0.7])
    asyncio.run(_reindex(new_session, spaces.own, ours))

    map_store.write_map(map_store.MapChange(
        project_id=theirs, files=[], symbols=[], vectors=[], vector_size=len(OLD_VECTOR), relationships=[],
        gone_paths=[], total_files=1, started_at=0.0, replace_all=False))
    assert _map(new_session, theirs).status == "pending" and _without_vector(new_session, theirs) == 2


def test_after_a_new_vector_size_an_agents_re_index_reads_the_unchanged_files_too(
        new_session, spaces, repository, embedding_column):
    ours, theirs = (_project(new_session, ws) for ws in (spaces.own, spaces.other))
    repository(APP, NEW_VECTOR)
    asyncio.run(DOORS["agent re-index"](new_session, spaces.own, ours))
    asyncio.run(DOORS["agent re-index"](new_session, spaces.other, theirs))
    repository(APP, [*NEW_VECTOR, 0.7])  # the same files, another model
    for ws, pid in ((spaces.own, ours), (spaces.other, theirs)):
        asyncio.run(DOORS["agent re-index"](new_session, ws, pid))
    s = new_session()
    sizes = s.execute(text("SELECT vector_dims(embedding) FROM codegraph_symbols WHERE project_id = ANY(:p)"),
                      {"p": [ours, theirs]}).scalars().all()
    s.close()
    assert sizes == [4] * 4 and _map(new_session, ours) == _map(new_session, theirs) == NEW_MAP


def test_a_new_vector_size_that_fails_later_clears_no_vector(
        new_session, spaces, repository, embedding_column):
    ours, theirs = (_project_with_vectors(new_session, ws) for ws in (spaces.own, spaces.other))
    repository(APP, [*NEW_VECTOR, float("nan")])
    asyncio.run(_reindex(new_session, spaces.own, ours))
    assert _map(new_session, ours) == OLD_MAP and _map(new_session, theirs).status == "active"
    assert _without_vector(new_session, ours) == _without_vector(new_session, theirs) == 0


def test_a_first_index_adds_the_column_a_new_database_does_not_have(new_session, spaces, repository, embedding_column):
    s = new_session()
    s.execute(text("ALTER TABLE codegraph_symbols DROP COLUMN embedding"))
    s.commit()
    s.close()
    repository(APP, NEW_VECTOR)
    pid = _project(new_session, spaces.other)
    asyncio.run(_reindex(new_session, spaces.other, pid))
    assert _map(new_session, pid) == NEW_MAP and _without_vector(new_session, pid) == 0


@pytest.mark.parametrize("write_fails", [False, True])
def test_a_run_cancelled_during_the_write_leaves_one_whole_map(
        new_session, spaces, repository, embedding_column, monkeypatch, write_fails):
    writing, go_on = threading.Event(), threading.Event()
    store_symbols = map_store._store_symbols

    def held(db, change):
        writing.set()
        assert go_on.wait(20)
        store_symbols(db, change)
        if write_fails:
            raise ValueError("the write failed")

    monkeypatch.setattr(map_store, "_store_symbols", held)
    repository(APP, NEW_VECTOR)
    pid = _project_with_vectors(new_session, spaces.other)

    async def agent_call():  # as execute_tool runs a tool: its session closes whatever happens
        s = new_session()
        try:
            await handlers_codegraph.codegraph_reindex(s, uuid.UUID(spaces.other), {"project": "shop"})
        finally:
            s.close()

    async def cancelled_while_it_writes():
        call = asyncio.create_task(agent_call())
        try:
            assert await asyncio.to_thread(writing.wait, 20)
            call.cancel()
            with pytest.raises(asyncio.CancelledError):
                await call
        finally:
            go_on.set()

    asyncio.run(cancelled_while_it_writes())  # returns when the write's thread has ended
    assert _map(new_session, pid) == (OLD_MAP if write_fails else NEW_MAP)


def test_two_runs_on_one_project_take_turns_and_hold_up_no_update_of_its_row(
        new_session, spaces, repository, embedding_column, monkeypatch):
    entered, go_on = [], threading.Event()
    store_symbols = map_store._store_symbols

    def held(db, change):
        entered.append(change)
        assert go_on.wait(20)
        store_symbols(db, change)

    monkeypatch.setattr(map_store, "_store_symbols", held)
    repository(APP, NEW_VECTOR)
    pid = _project_with_vectors(new_session, spaces.other)

    def waiting_for_the_lock():
        s = new_session()
        count = s.execute(text("SELECT COUNT(*) FROM pg_locks WHERE locktype = 'advisory' AND NOT granted "
                               "AND classid = :n AND objid = :p AND database = "
                               "(SELECT oid FROM pg_database WHERE datname = current_database())"),
                          {"n": map_store.WRITE_LOCK_NAMESPACE, "p": pid}).scalar()
        s.close()
        return count

    async def two_runs():
        runs = [asyncio.create_task(DOORS["agent re-index"](new_session, spaces.other, pid)) for _ in range(2)]
        try:
            for _ in range(200):
                if waiting_for_the_lock():
                    break
                await asyncio.sleep(0.05)
            assert waiting_for_the_lock() == 1 and len(entered) == 1
            s = new_session()
            s.execute(text("SET LOCAL lock_timeout = '2s'"))
            s.execute(text("UPDATE codegraph_projects SET status = 'indexing' WHERE id = :p"), {"p": pid})
            s.commit()
        finally:
            go_on.set()
        await asyncio.gather(*runs)

    asyncio.run(two_runs())
    assert len(entered) == 2
    assert _map(new_session, pid) == NEW_MAP


@pytest.mark.parametrize("indexed_before", [False, True])
def test_links_the_database_refuses(new_session, spaces, repository, embedding_column, monkeypatch, indexed_before):
    """A first index keeps its symbols without them; a re-index fails, and the old map keeps its own."""
    link = map_store._link
    monkeypatch.setattr(map_store, "_link", lambda *a: {**link(*a), "relationship_type": None})
    repository(APP, NEW_VECTOR)
    if indexed_before:
        pid = _project_with_vectors(new_session, spaces.other)
        asyncio.run(_reindex(new_session, spaces.other, pid))
        assert _map(new_session, pid) == OLD_MAP
        return
    asyncio.run(DOORS["first index"](new_session, spaces.other, None))
    s = new_session()
    pid = s.execute(text("SELECT id FROM codegraph_projects WHERE workspace_id = CAST(:w AS uuid)"),
                    {"w": spaces.other}).scalar()
    s.close()
    assert _map(new_session, pid) == NS(**{**vars(NEW_MAP), "links": 0})


# ---------------------------------------------------------------------------
# A run of the changed files
# ---------------------------------------------------------------------------


def _links(new_session, pid):
    """The stored links: which symbol, what kind, and which symbol it leads to (None: outside the map)."""
    s = new_session()
    found = s.execute(text(
        "SELECT source.name, r.relationship_type, target.name FROM codegraph_relationships r "
        "JOIN codegraph_symbols source ON source.id = r.from_symbol_id "
        "LEFT JOIN codegraph_symbols target ON target.id = r.to_symbol_id WHERE r.project_id = :p"), {"p": pid}).all()
    s.close()
    return [tuple(row) for row in found]


def test_an_unchanged_file_keeps_its_links_into_a_file_that_changes(new_session, spaces, repository, embedding_column):
    pid = _project(new_session, spaces.other)
    caller = {"a.py": "def caller():\n    return helper()\n"}  # never changes

    def links_after(files):
        repository({**caller, **files}, NEW_VECTOR)
        asyncio.run(DOORS["agent re-index"](new_session, spaces.other, pid))
        return _links(new_session, pid)

    called, outside = [("caller", "calls", "helper")], [("caller", "external_reference", None)]
    assert links_after({"b.py": "def helper():\n    return 1\n"}) == called
    assert links_after({"b.py": "def helper():\n    return 2\n"}) == called
    assert links_after({"b.py": "def renamed():\n    return 2\n"}) == outside
    assert links_after({"c.py": "def helper():\n    return 3\n"}) == called  # back, in another file
    assert links_after({}) == outside


def test_a_call_on_another_object_never_becomes_a_link_to_the_projects_own_method(
        new_session, spaces, repository, embedding_column):
    pid = _project(new_session, spaces.other)
    caller = {"a.py": "def run(rows, cache):\n    rows.get()\n    cache.load()\n"}  # never changes
    for answer in (1, 2):
        repository({**caller, "b.py": "class Cache:\n    def get(self):\n        return self.load()\n\n"
                                      f"    def load(self):\n        return {answer}\n"}, NEW_VECTOR)
        asyncio.run(DOORS["agent re-index"](new_session, spaces.other, pid))
        assert set(_links(new_session, pid)) == {
            ("run", "external_reference", None), ("run", "calls", "load"), ("get", "calls", "load")}


def test_a_push_follows_the_branch_an_agent_indexed_last(new_session, spaces, repository, monkeypatch):
    monkeypatch.setattr(codegraph_api, "require_github_signature", lambda *_a: None)
    repository(APP, None)
    _project(new_session, spaces.other)
    asyncio.run(handlers_codegraph.codegraph_index(
        new_session(), uuid.UUID(spaces.other), {"project": "shop", "github_url": REPO, "branch": "dev"}))
    assert "shop" not in asyncio.run(_push("main"))
    assert "shop" in asyncio.run(_push("dev"))


def test_an_index_with_other_settings_waits_for_a_write_and_the_event_loop_goes_on(
        new_session, spaces, repository, monkeypatch):
    monkeypatch.setattr("modules.codegraph.codegraph_service.WRITE_POLL_SECONDS", 0.05)
    repository(APP, None)
    pid = _project(new_session, spaces.other)
    writing, go_on = threading.Event(), threading.Event()

    def another_runs_write():  # its lock, and the one its new rows keep on the project's row
        s = new_session()
        assert map_store.hold_off_writes(s, pid)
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
    s = new_session()
    stored = s.execute(text("SELECT exclude_patterns FROM codegraph_projects WHERE id = :p"), {"p": pid}).scalar()
    s.close()
    assert stored == ["docs"]


def test_a_push_to_another_branch_re_indexes_nothing(new_session, spaces, repository, monkeypatch):
    monkeypatch.setattr(codegraph_api, "require_github_signature", lambda *_a: None)
    repository(APP, None)
    _project(new_session, spaces.other)
    assert "shop" not in asyncio.run(_push("feature/new-page"))
    assert "shop" in asyncio.run(_push("main"))


WITH_DOCS = {**APP, "docs/conf.py": "def configure():\n    return 1\n"}


async def _added_on_the_page(new_session, ws):
    await codegraph_api.index_github_repository(
        request=codegraph_api.IndexGitHubRequest(project_name="shop", github_url=REPO, exclude_patterns=["docs"]),
        ctx=NS(workspace_id=uuid.UUID(ws), user=None), service=CodeGraphService(new_session()))
    await _background_done()


async def _added_by_an_agent(new_session, ws):
    answer = await handlers_codegraph.codegraph_index(
        new_session(), uuid.UUID(ws), {"project": "shop", "github_url": REPO, "exclude_patterns": ["docs"]})
    assert answer["success"] is True, answer


@pytest.mark.parametrize("add", [_added_on_the_page, _added_by_an_agent])
def test_every_later_run_leaves_out_what_the_project_was_added_without(
        new_session, spaces, repository, embedding_column, monkeypatch, add):
    monkeypatch.setattr(codegraph_api, "require_github_signature", lambda *_a: None)
    repository(WITH_DOCS, NEW_VECTOR)
    asyncio.run(add(new_session, spaces.other))
    s = new_session()
    pid = s.execute(text("UPDATE codegraph_projects SET auto_reindex = true WHERE workspace_id = CAST(:w AS uuid) "
                         "RETURNING id"), {"w": spaces.other}).scalar()
    s.commit()
    s.close()
    assert _map(new_session, pid) == NEW_MAP
    for door in ("re-index", "agent re-index", "push webhook"):
        asyncio.run(DOORS[door](new_session, spaces.other, pid))
        assert _map(new_session, pid) == NEW_MAP, door


def test_an_agents_search_finds_the_map_a_failed_run_kept(new_session, spaces):
    from modules.agents.services.agent_platform_tools import AgentPlatformTools

    pid = _project(new_session, spaces.other)
    s = new_session()
    s.execute(text("UPDATE codegraph_projects SET status = 'failed', last_indexed = NOW() WHERE id = :p"), {"p": pid})
    s.commit()
    asked = []

    async def search_symbols(**kwargs):
        asked.append(kwargs["project_name"])
        return {"results": [], "count": 0}

    tools = AgentPlatformTools.__new__(AgentPlatformTools)
    tools.logger = codegraph_api.logger
    tools.db = NS(query=lambda _model: NS(filter=lambda *_a: NS(first=lambda: NS(workspace_id=spaces.other))),
                  execute=s.execute)
    tools.code_graph = NS(search_symbols=search_symbols)
    asyncio.run(tools.execute_tool("search_codebase", {"query": "old"}, agent_id=1))
    assert asked == ["shop"]
