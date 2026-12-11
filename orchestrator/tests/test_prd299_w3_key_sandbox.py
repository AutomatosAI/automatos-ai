"""PRD-299 wave 3: what a server key does with the workspace's coding sandboxes.

All six sandbox actions are offered (coding_sandbox:read opens sandbox_list and sandbox_read_artifacts;
coding_sandbox:write opens sandbox_create, sandbox_exec, sandbox_sync_repo, which clones and issues a git
grant, and sandbox_destroy), and every call of a key's waits for a person before it runs, the reads included
(section 5.5). Through POST /api/v1/mcp with real keys, and the approval route's own function for the
person's yes:

- each call waits on a named approval of the key's own, and the sandbox manager is never reached;
- a key without the scope is refused and nothing is asked;
- a call the key's rule refuses (``sandbox_key_rules``) is answered with the rule's sentence and makes no
  approval: malformed parameters, a session of another workspace, an agent or another key (each as not
  found), a git connection of another workspace, a session that cannot do what is asked, a sync's ref that is
  not a plain git ref; a create naming no ticket of the workspace is never asked about either (the platform
  gate's own check);
- the card names what will run, every value the key sent quoted; a card that cannot be written refuses the
  call and asks nobody; a key's 21st pending ask is refused;
- granted, the call runs once, as the key, with the approved parameters (a create records the key on its
  session; a sync's git grant row is written and kept); a granted list reads only the sessions the key
  started; the same call again waits again;
- an agent's turn clears the sandbox lane's own gates as before; an agent's sync, now a write, runs on a
  person's yes where the policy plane asks for one, as a create or an exec does; an agent ends only its own
  session.

Stood in for: the sandbox driver (CI has none, the seam tests/test_prd296_w2_sandbox_protocol.py uses), the
approval notice's dispatch, the memory of a click, the audit row of a decision and the tool log's writer.
"""
from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from typing import Any, Dict, List
from unittest.mock import AsyncMock
from uuid import UUID

import pytest
from sqlalchemy import text

from config import config
from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.execution import sandbox_key_rules as rules
from modules.tools.execution.key_asks import MAX_PENDING_ASKS_PER_KEY, OVER_THE_CAP
from modules.tools.sandbox_tools import SANDBOXES_OFF
from services.mcp_server.approvals import WAITING
from services.sandbox.manager import SandboxManager
from services.sandbox.protocol import ExecResult, RepoSyncResult, SandboxHandle
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_json, \
    tool_text
from tests.helpers_prd299_w2_playbooks import no_redis

EVERY = ("mcp:connect", "coding_sandbox:read", "coding_sandbox:write")
CREATE, LIST, SYNC = "sandbox_create", "sandbox_list", "sandbox_sync_repo"
EXEC, READ, DESTROY = "sandbox_exec", "sandbox_read_artifacts", "sandbox_destroy"
ACTIONS = (CREATE, LIST, SYNC, EXEC, READ, DESTROY)
IMAGE, REPO, PREFIX, TICKET = "automatos-demo:1", "acme/demo", "automatos/task-7-", 7
PROXY = "https://git-proxy.internal:8443"
TABLES = ("sandbox_git_grants", "sandbox_sessions", "approval_grants", "tool_execution_logs", "board_tasks",
          "credentials", "sdk_api_keys")
GRANTS = "SELECT count(*) FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)"
SESSIONS = "SELECT count(*) FROM sandbox_sessions WHERE workspace_id = CAST(:w AS uuid)"
CONSUMED = "system:consumed"


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


class _Driver:
    """The sandbox driver, stood in for: what each call reached it with."""

    driver_name = "docker_local"

    def __init__(self) -> None:
        self.created: List[Any] = []
        self.synced: List[Dict[str, Any]] = []
        self.ran: List[Dict[str, Any]] = []
        self.read: List[List[str]] = []
        self.destroyed: List[str] = []

    async def create_session(self, spec):
        self.created.append(spec)
        return SandboxHandle(session_id=spec.session_id, driver=self.driver_name,
                             external_ref=f"fake-{spec.session_id[:8]}", source_ip="10.88.0.42")

    async def sync_repo(self, handle, grant, *, base_ref="main", branch_name=None, depth=1):
        self.synced.append({"session_id": handle.session_id, "grant_id": grant.grant_id, "branch": branch_name})
        return RepoSyncResult(repo=grant.repo, branch=branch_name or "x", base_ref=base_ref, head_sha="a" * 40)

    async def exec(self, handle, argv, *, cwd=None, timeout_s=120):
        self.ran.append({"argv": list(argv), "cwd": cwd, "timeout_s": timeout_s})
        return ExecResult(exit_code=0, stdout="12 passed\n", stderr="", duration_ms=17)

    async def copy_files(self, handle, files):
        return None

    async def read_artifacts(self, handle, paths):
        self.read.append(list(paths))
        return {p: b"PASS: 12 tests" for p in paths}

    async def destroy_session(self, handle):
        self.destroyed.append(handle.session_id)


class _Manager(SandboxManager):
    """The real manager on the stand-in driver, keeping each call the lane made of it."""

    def __init__(self, driver: _Driver) -> None:
        super().__init__(driver=driver)
        self.calls: List[Any] = []

    async def create_session(self, db, **kw):
        self.calls.append((CREATE, kw))
        return await super().create_session(db, **kw)

    def list_sessions(self, db, **kw):
        self.calls.append((LIST, kw))
        return super().list_sessions(db, **kw)

    async def sync_repo(self, db, **kw):
        self.calls.append((SYNC, kw))
        return await super().sync_repo(db, **kw)

    async def exec(self, db, **kw):
        self.calls.append((EXEC, kw))
        return await super().exec(db, **kw)

    async def read_artifacts(self, db, **kw):
        self.calls.append((READ, kw))
        return await super().read_artifacts(db, **kw)

    async def destroy_session(self, db, **kw):
        self.calls.append((DESTROY, kw))
        return await super().destroy_session(db, **kw)


def _run_sql(new_session, sql, **params):
    s = new_session()
    try:
        value = s.execute(text(sql), params).scalar()
        s.commit()
        return value
    finally:
        s.close()


def _credential(new_session, ws, type_name):
    from core.models.credentials import Credential, CredentialType

    s = new_session()
    try:
        kind = s.query(CredentialType).filter(CredentialType.name == type_name).first()
        if kind is None:
            kind = CredentialType(name=type_name, display_name="Git", schema_definition={})
            s.add(kind)
            s.flush()
        row = Credential(name="git", workspace_id=UUID(ws), credential_type_id=kind.id, encrypted_data="sealed")
        s.add(row)
        s.commit()
        return row.id
    finally:
        s.close()


def _session(new_session, ws, *, user_id, agent_id=0, status="active", repo=REPO, credential_id=None):
    from core.models.sandbox_sessions import SandboxSession

    s = new_session()
    try:
        row = SandboxSession(id=uuid.uuid4(), workspace_id=UUID(ws), task_id=str(TICKET), agent_id=agent_id,
                             user_id=user_id, driver="docker_local", external_ref="fake-1", status=status,
                             credential_id=credential_id, allow_write=True, repo=repo, branch_prefix=PREFIX,
                             image_ref=IMAGE, egress_mode="proxy_only", source_ip="10.88.0.42",
                             expires_at=datetime.now(timezone.utc) + timedelta(hours=1))
        s.add(row)
        s.commit()
        return str(row.id)
    finally:
        s.close()


def _drop(new_session, workspaces, type_name):
    for ws in workspaces:
        _run_sql(new_session, "DELETE FROM credential_audit_logs WHERE credential_id IN "
                              "(SELECT id FROM credentials WHERE workspace_id = CAST(:w AS uuid))", w=ws)
        drop_workspace(new_session, ws, TABLES)
    _run_sql(new_session, "DELETE FROM credential_types WHERE name = :n", n=type_name)


@pytest.fixture
def lab(new_session, monkeypatch):
    import api.approval_grants as ag
    from modules.tools import sandbox_tools

    for name, value in (("AUTH_EDITION", "local"), ("SANDBOX_ALLOWED_IMAGES", ""), ("GIT_PROXY_BASE_URL", PROXY)):
        monkeypatch.setattr(config, name, value)
    notices = []
    monkeypatch.setattr("modules.tools.execution.tool_grants._notify_approval_pending",
                        lambda grant, ws: notices.append(grant.reason))
    no_redis(monkeypatch)
    monkeypatch.setattr("services.click_memory.remember_the_click", AsyncMock(return_value=None))
    monkeypatch.setattr(ag, "_audit", lambda *a, **k: None)
    monkeypatch.setattr("modules.tools.execution.telemetry.fire_telemetry", lambda **kw: None)
    monkeypatch.setattr("core.observability.tracer.fire_tool_trace", lambda **kw: None)
    driver = _Driver()
    manager = _Manager(driver)
    monkeypatch.setattr(sandbox_tools, "SandboxManager", lambda: manager)
    ws, other = make_workspace(new_session, "prd299-key-sandbox"), make_workspace(new_session, "prd299-other")
    type_name = f"prd299-git-{uuid.uuid4().hex[:8]}"
    minted = mint_server_key(new_session, ws, EVERY)
    key = NS(token=minted["key"], principal=f"sdk:{minted['id']}")
    _run_sql(new_session, "INSERT INTO board_tasks (workspace_id, title, status, priority, workspace_seq, "
                          "created_by_type, created_by_id) VALUES (CAST(:w AS uuid), 'Fix the login', 'done', "
                          "'high', :seq, 'api_key', 'sdk:test') RETURNING id", w=ws, seq=TICKET)
    credential = _credential(new_session, ws, type_name)
    sid = _session(new_session, ws, user_id=key.principal, credential_id=credential)
    yield NS(ws=ws, other=other, key=key, sid=sid, credential=credential, driver=driver, manager=manager,
             notices=notices, client=route_client(monkeypatch), new_session=new_session, type_name=type_name)
    _drop(new_session, (ws, other), type_name)


def _params(lab, action):
    return {
        CREATE: {"task_id": str(TICKET), "image_ref": IMAGE, "repo": REPO, "credential_id": lab.credential,
                 "allow_write": False, "ttl_seconds": 600},
        LIST: {},
        SYNC: {"session_id": lab.sid},
        EXEC: {"session_id": lab.sid, "argv": ["pytest", "-q", "tests/test login.py"]},
        READ: {"session_id": lab.sid, "paths": ["reports/out.txt", "coverage.xml"]},
        DESTROY: {"session_id": lab.sid},
    }[action]


def _call(lab, action, params, token=None):
    return call_tool(lab.client, token or lab.key.token, "run_action", {"action": action, "params": params})


def _count(lab, sql):
    return _run_sql(lab.new_session, sql, w=lab.ws)


def _waits(lab, action, params=None):
    reply = _call(lab, action, _params(lab, action) if params is None else params)
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    assert (answer["waiting_on_a_person"], answer["status"], answer["action"], answer["message"]) == (
        True, "pending", action, WAITING)
    return answer["approval_id"]


def _refused(lab, action, params, token=None):
    reply = _call(lab, action, params, token)
    assert reply["isError"] is True, tool_text(reply)
    assert _count(lab, GRANTS) == 0
    return tool_text(reply)


def _grant(lab, grant_id):
    from core.models.approval_grants import ApprovalGrant

    s = lab.new_session()
    try:
        return s.get(ApprovalGrant, grant_id)
    finally:
        s.close()


def _grant_it(lab, grant_id):
    import api.approval_grants as ag

    ctx = NS(workspace_id=UUID(lab.ws), user=NS(id=7, clerk_user_id=None, email="owner@lab.test"))
    s = lab.new_session()
    try:
        return asyncio.run(ag.grant_approval(grant_id, ctx=ctx, db=s))
    finally:
        s.close()


def _reached(lab):
    driver = lab.driver
    return lab.manager.calls + driver.created + driver.synced + driver.ran + driver.read + driver.destroyed


# ── the ask ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("action", ACTIONS)
def test_every_sandbox_call_of_a_key_waits_for_a_person_and_reaches_no_sandbox(lab, action):
    approval_id = _waits(lab, action)
    grant = _grant(lab, approval_id)
    assert (grant.status, grant.tool_name, grant.subject_type) == ("pending", action, "tool_call")
    assert grant.details["asked_by"]["key"] == lab.key.principal and grant.details["lane"] == "api_key"
    assert grant.reason.startswith("A server key, 'acme backend', asked for this.")
    assert _reached(lab) == [] and _count(lab, GRANTS) == 1 and _count(lab, SESSIONS) == 1
    assert _waits(lab, action) == approval_id  # asking again while it waits is the same approval


@pytest.mark.parametrize("action", ACTIONS)
def test_a_key_without_the_scope_is_refused_and_nothing_is_asked(lab, action):
    reader = mint_server_key(lab.new_session, lab.ws, ("mcp:connect", "tasks:read"))
    assert _refused(lab, action, _params(lab, action), reader["key"]) == SERVER_KEY_REFUSAL
    assert _reached(lab) == []


@pytest.mark.parametrize("action", (CREATE, SYNC, EXEC, DESTROY))
def test_the_read_scope_alone_does_not_open_a_write(lab, action):
    reader = mint_server_key(lab.new_session, lab.ws, ("mcp:connect", "coding_sandbox:read"))
    assert _refused(lab, action, _params(lab, action), reader["key"]) == SERVER_KEY_REFUSAL


def test_the_card_names_what_will_run_with_every_value_the_key_sent_quoted(lab):
    created = _grant(lab, _waits(lab, CREATE)).reason
    for said in (f"repository '{REPO}'", f"branch prefix '{PREFIX}'", "a git connection that can only read is bound",
                 "time limit 600 seconds", f"image '{IMAGE}'", "ticket '7'", "egress 'proxy_only'"):
        assert said in created, said
    ran = _grant(lab, _waits(lab, EXEC, {**_params(lab, EXEC), "cwd": "app"})).reason
    assert f"sandbox session '{lab.sid}': the command pytest -q 'tests/test login.py', in 'app'" in ran
    read = _grant(lab, _waits(lab, READ)).reason
    assert f"from sandbox session '{lab.sid}': 'reports/out.txt', 'coverage.xml'" in read
    synced = _grant(lab, _waits(lab, SYNC, {**_params(lab, SYNC), "base_ref": "release/1.2",
                                            "branch_name": f"{PREFIX}fix"})).reason
    assert f"sandbox session '{lab.sid}': clone its repository from 'release/1.2' onto '{PREFIX}fix'" in synced
    assert f"of sandbox session '{lab.sid}'" in _grant(lab, _waits(lab, DESTROY)).reason
    listed = _grant(lab, _waits(lab, LIST, {"task_id": "7", "include_inactive": True})).reason
    assert "of the sandbox sessions this key started (every one) for task '7'" in listed


def test_a_card_that_cannot_be_written_refuses_the_call_and_asks_nobody(lab, monkeypatch):
    from modules.tools.execution.sandbox_key_gate import CARD_UNWRITTEN

    def unreadable(_ttl):
        raise ValueError("SANDBOX_MAX_TTL_SECONDS is not a number")

    monkeypatch.setattr("services.sandbox.manager.effective_ttl_seconds", unreadable)
    assert _refused(lab, CREATE, _params(lab, CREATE)) == CARD_UNWRITTEN
    assert _reached(lab) == [] and _count(lab, SESSIONS) == 1


def test_a_create_that_can_push_says_so_on_its_card(lab):
    params = {**_params(lab, CREATE), "allow_write": True}
    reason = _grant(lab, _waits(lab, CREATE, params)).reason
    assert "a git connection that can push to those branches is bound" in reason


# ── what the key's rule refuses before anyone is asked ─────────────────────

def _malformed(lab):
    return [
        (CREATE, {"task_id": "7"}, rules.NEEDS.format(action=CREATE, param="image_ref")),
        (CREATE, {**_params(lab, CREATE), "task_id": "../7"}, "task_id of sandbox_create must be"),
        (CREATE, {**_params(lab, CREATE), "egress_mode": "open"}, "egress_mode of sandbox_create must be"),
        (CREATE, {**_params(lab, CREATE), "allow_write": "yes"}, "allow_write of sandbox_create must be"),
        (EXEC, {"session_id": lab.sid, "argv": "rm -rf /"}, "argv of sandbox_exec must be"),
        (EXEC, {"session_id": lab.sid, "argv": ["echo", "x" * rules.MAX_COMMAND_CHARS]},
         "argv of sandbox_exec must be"),
        (EXEC, {"session_id": lab.sid, "argv": ["ls"], "cwd": "../etc"}, "cwd of sandbox_exec must be"),
        (EXEC, {"session_id": "not-a-session", "argv": ["ls"]}, "session_id of sandbox_exec must be"),
        (READ, {"session_id": lab.sid, "paths": ["/etc/passwd"]}, "paths of sandbox_read_artifacts must be"),
        (READ, {"session_id": lab.sid, "paths": [f"f{n}" for n in range(rules.MAX_PATHS + 1)]},
         "paths of sandbox_read_artifacts must be"),
        (SYNC, {}, rules.NEEDS.format(action=SYNC, param="session_id")),
        (SYNC, {"session_id": lab.sid, "base_ref": "--upload-pack=touch x"}, "base_ref of sandbox_sync_repo must be"),
        (SYNC, {"session_id": lab.sid, "base_ref": "main\nx"}, "base_ref of sandbox_sync_repo must be"),
        (SYNC, {"session_id": lab.sid, "base_ref": "main..HEAD"}, "base_ref of sandbox_sync_repo must be"),
        (SYNC, {"session_id": lab.sid, "base_ref": "ma in"}, "base_ref of sandbox_sync_repo must be"),
        (SYNC, {"session_id": lab.sid, "branch_name": f"{PREFIX}a;b"}, "branch_name of sandbox_sync_repo must be"),
        (SYNC, {"session_id": lab.sid, "branch_name": f"{PREFIX}\x1b[0m"}, "branch_name of sandbox_sync_repo must be"),
        (LIST, {"limit": 0}, "limit of sandbox_list must be"),
    ]


def test_malformed_calls_are_refused_by_the_rule_and_make_no_approval(lab):
    for action, params, said in _malformed(lab):
        assert _refused(lab, action, params).startswith(said), (action, params)
    assert _reached(lab) == []


def test_a_session_that_is_not_the_keys_answers_as_not_found(lab):
    ns = lab.new_session
    theirs = (_session(ns, lab.other, user_id=lab.key.principal),  # the same key's principal, another workspace
              _session(ns, lab.ws, user_id=f"sdk:{uuid.uuid4()}"),  # another key's
              _session(ns, lab.ws, user_id=None, agent_id=5),  # an agent's
              str(uuid.uuid4()))  # none
    for sid in theirs:
        for action in (SYNC, EXEC, READ, DESTROY):
            params = {**_params(lab, action), "session_id": sid}
            assert _refused(lab, action, params) == rules.NO_SESSION, (action, sid)
    assert _reached(lab) == []
    assert _run_sql(ns, "SELECT count(*) FROM sandbox_sessions WHERE status = 'active' "
                        "AND workspace_id IN (CAST(:w AS uuid), CAST(:o AS uuid))", w=lab.ws, o=lab.other) == 4


def test_a_session_that_cannot_do_what_is_asked_is_refused(lab):
    gone = _session(lab.new_session, lab.ws, user_id=lab.key.principal, status="destroyed")
    bare = _session(lab.new_session, lab.ws, user_id=lab.key.principal, repo=None)
    assert _refused(lab, DESTROY, {"session_id": gone}) == rules.NOT_ACTIVE
    assert _refused(lab, EXEC, {"session_id": gone, "argv": ["ls"]}) == rules.NOT_ACTIVE
    assert _refused(lab, SYNC, {"session_id": bare}) == rules.NO_REPOSITORY
    assert _refused(lab, SYNC, {"session_id": lab.sid, "branch_name": "main"}) == \
        rules.OFF_ITS_BRANCHES.format(prefix=PREFIX)


def test_a_create_naming_another_workspaces_git_connection_or_no_ticket_is_never_asked_about(lab):
    theirs = _credential(lab.new_session, lab.other, lab.type_name)
    assert _refused(lab, CREATE, {**_params(lab, CREATE), "credential_id": theirs}) == rules.NO_CREDENTIAL
    no_ticket = _refused(lab, CREATE, {**_params(lab, CREATE), "task_id": "ISSUE-42"})
    assert "nothing was asked" in no_ticket
    assert _reached(lab) == [] and _count(lab, SESSIONS) == 1


def test_an_edition_without_sandboxes_refuses_before_anything_is_asked(lab, monkeypatch):
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.execution.unified_executor import UnifiedToolExecutor

    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    s = lab.new_session()
    try:
        with turn_surface(SERVER_KEY, EVERY, key=lab.key.principal):
            reply = asyncio.run(UnifiedToolExecutor(s).execute_tool(
                "platform_execute", {"action": LIST, "params": {}}, agent_id=0, workspace_id=UUID(lab.ws)))
            said = asyncio.run(rules.key_rule(s, lab.ws, LIST, {}))
    finally:
        s.rollback()
        s.close()
    assert reply["error"] == SANDBOXES_OFF and said == {"success": False, "error": SANDBOXES_OFF}
    assert _count(lab, GRANTS) == 0 and _reached(lab) == []


def test_a_keys_sandbox_asks_are_capped(lab):
    from core.models.approval_grants import ApprovalGrant

    s = lab.new_session()
    later = datetime.now(timezone.utc) + timedelta(hours=1)
    s.add_all([ApprovalGrant(workspace_id=UUID(lab.ws), subject_type="tool_call", subject_id=f"{EXEC}:seed{n}",
                             tool_name=EXEC, status="pending", expires_at=later,
                             details={"asked_by": {"kind": "api_key", "key": lab.key.principal}})
               for n in range(MAX_PENDING_ASKS_PER_KEY)])
    s.commit()
    s.close()
    reply = _call(lab, EXEC, _params(lab, EXEC))
    assert (reply["isError"], tool_text(reply)) == (True, OVER_THE_CAP)
    assert _count(lab, GRANTS) == MAX_PENDING_ASKS_PER_KEY and _reached(lab) == []


# ── the yes ─────────────────────────────────────────────────────────────────

def _expected(lab, action):
    return {
        CREATE: {"task_id": "7", "image_ref": IMAGE, "repo": REPO, "credential_id": lab.credential,
                 "allow_write": False, "ttl_seconds": 600, "agent_id": 0, "user_id": lab.key.principal},
        LIST: {"task_id": None, "include_inactive": False, "limit": 25, "user_id": lab.key.principal},
        SYNC: {"session_id": lab.sid, "base_ref": "main", "branch_name": None, "agent_id": 0},
        EXEC: {"session_id": lab.sid, "argv": ["pytest", "-q", "tests/test login.py"], "agent_id": 0},
        READ: {"session_id": lab.sid, "paths": ["reports/out.txt", "coverage.xml"], "agent_id": 0},
        DESTROY: {"session_id": lab.sid},
    }[action]


@pytest.mark.parametrize("action", ACTIONS)
def test_granted_the_call_runs_once_with_the_approved_parameters(lab, action):
    approval_id = _waits(lab, action)
    _grant_it(lab, approval_id)
    [(reached, kw)] = lab.manager.calls
    want = _expected(lab, action)
    assert reached == action and {k: kw.get(k) for k in want} == want
    grant = _grant(lab, approval_id)
    assert (grant.status, grant.revoked_by) == ("revoked", CONSUMED)  # one yes, one run
    assert grant.details["executed_result"]["success"] is True, grant.details["executed_result"]


@pytest.mark.parametrize("action", (CREATE, LIST, SYNC, EXEC, READ))
def test_the_same_call_again_waits_again(lab, action):
    first = _waits(lab, action)
    _grant_it(lab, first)
    again = _waits(lab, action)
    assert again != first and _count(lab, GRANTS) == 2 and len(lab.manager.calls) == 1


def test_a_destroyed_session_is_not_asked_about_again(lab):
    _grant_it(lab, _waits(lab, DESTROY))
    assert lab.driver.destroyed == [lab.sid]
    assert _refused_after(lab, DESTROY, _params(lab, DESTROY)) == rules.NOT_ACTIVE


def _refused_after(lab, action, params):
    reply = _call(lab, action, params)
    assert reply["isError"] is True, tool_text(reply)
    return tool_text(reply)


def test_a_granted_create_records_the_key_on_its_session_and_binds_its_git_grant(lab):
    _grant_it(lab, _waits(lab, CREATE))
    s = lab.new_session()
    try:
        row = s.execute(text("SELECT user_id, agent_id, task_id, repo, allow_write, git_grant_id, status "
                             "FROM sandbox_sessions WHERE workspace_id = CAST(:w AS uuid) AND id != CAST(:s AS uuid)"),
                        {"w": lab.ws, "s": lab.sid}).one()
        grant = s.execute(text("SELECT allow_write, repo FROM sandbox_git_grants WHERE id = CAST(:g AS uuid)"),
                          {"g": row.git_grant_id}).one()
    finally:
        s.close()
    assert (row.user_id, row.agent_id, row.task_id, row.repo, row.status) == (lab.key.principal, 0, "7", REPO, "active")
    assert (row.allow_write, grant.allow_write, grant.repo) == (False, False, REPO)


def test_a_granted_sync_writes_its_git_grant_and_keeps_it(lab):
    """sandbox_sync_repo is a write (it clones and issues a git grant): its granted run writes the git grant on
    the approval route's session, and it is kept."""
    _grant_it(lab, _waits(lab, SYNC))
    [synced] = lab.driver.synced
    stored = _run_sql(lab.new_session, "SELECT count(*) FROM sandbox_git_grants WHERE workspace_id = CAST(:w AS uuid) "
                                       "AND session_id = :s AND id = CAST(:g AS uuid)",
                      w=lab.ws, s=lab.sid, g=synced["grant_id"])
    assert stored == 1
    assert _run_sql(lab.new_session, "SELECT git_grant_id FROM sandbox_sessions WHERE id = CAST(:s AS uuid)",
                    s=lab.sid) == synced["grant_id"]


def test_a_granted_list_reads_only_the_sessions_the_key_started(lab):
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.sandbox_tools import _op_list

    agents = _session(lab.new_session, lab.ws, user_id=None, agent_id=5)
    another_keys = _session(lab.new_session, lab.ws, user_id=f"sdk:{uuid.uuid4()}")
    s = lab.new_session()
    try:
        with turn_surface(SERVER_KEY, EVERY, key=lab.key.principal):
            listed = _op_list(lab.manager, s, {"include_inactive": True}, workspace_id=UUID(lab.ws))
        everyone = _op_list(lab.manager, s, {}, workspace_id=UUID(lab.ws))  # off a key's turn, as before
    finally:
        s.close()
    assert [row["session_id"] for row in listed["data"]["sessions"]] == [lab.sid]
    assert all("user_id" not in row for row in listed["data"]["sessions"])
    assert {row["session_id"] for row in everyone["data"]["sessions"]} == {lab.sid, agents, another_keys}


# ── every other turn ────────────────────────────────────────────────────────

def test_an_agents_sandbox_call_clears_the_lanes_own_gates_as_before(lab, monkeypatch):
    from modules.tools.execution import sandbox_key_gate
    from modules.tools.sandbox_tools import _run_gated_sandbox_tool

    monkeypatch.setattr(config, "POLICY_PLANE_MODE", "on")
    monkeypatch.setattr(sandbox_key_gate, "cleared_for_the_key", AsyncMock(side_effect=AssertionError("key gate")))
    s = lab.new_session()
    executor = NS(db=s, _widget_gate=lambda *_a, **_kw: None, _policy_gate_check=lambda *_a, **_kw: None)
    call = {"parameters": {"task_id": "WAR-101", "image_ref": IMAGE}, "workspace_id": UUID(lab.ws), "agent_id": 7,
            "caller_context": {"actor_type": "agent", "driving_user_id": 42}}
    try:
        created = asyncio.run(_run_gated_sandbox_tool(executor, CREATE, call, manager=lab.manager))
        listed = asyncio.run(_run_gated_sandbox_tool(executor, LIST, {**call, "parameters": {}}, manager=lab.manager))
        row = s.execute(text("SELECT user_id, agent_id FROM sandbox_sessions WHERE id = CAST(:i AS uuid)"),
                        {"i": created["data"]["session_id"]}).one()
    finally:
        s.close()
    assert created["success"] is True and listed["success"] is True and listed["data"]["count"] == 2
    assert (row.user_id, row.agent_id) == ("42", 7)  # recorded for the person driving the agent, as before
    assert _count(lab, GRANTS) == 0


def _agents_executor(s):
    """An agent's executor whose policy plane asks a person about every call but the approved one."""
    def policy(_name, _params, **kw):
        if (kw.get("caller_context") or {}).get("actor_type") == "user_direct":
            return None
        return {"success": False, "requires_approval": True, "error": "A person must approve this first."}

    return NS(db=s, _widget_gate=lambda *_a, **_kw: None, _policy_gate_check=policy)


def test_an_agents_sync_runs_on_a_persons_yes_where_the_policy_plane_asks(lab):
    """sandbox_sync_repo is a write: where the policy plane sends it to a person (a strict posture), the
    person's yes opens the agent's next call, as it does a create's or an exec's."""
    from modules.tools.sandbox_tools import _run_gated_sandbox_tool

    sid = _session(lab.new_session, lab.ws, user_id="42", agent_id=7, credential_id=lab.credential)
    call = {"parameters": {"session_id": sid}, "workspace_id": UUID(lab.ws), "agent_id": 7,
            "caller_context": {"actor_type": "agent", "driving_user_id": 42}}
    s = lab.new_session()
    try:
        asked = asyncio.run(_run_gated_sandbox_tool(_agents_executor(s), SYNC, call, manager=lab.manager))
        s.execute(text("UPDATE approval_grants SET status = 'granted', granted_at = now(), granted_by = 'user:42' "
                       "WHERE workspace_id = CAST(:w AS uuid) AND tool_name = :t"), {"w": lab.ws, "t": SYNC})
        s.commit()
        synced = asyncio.run(_run_gated_sandbox_tool(_agents_executor(s), SYNC, call, manager=lab.manager))
    finally:
        s.close()
    assert asked["success"] is False and _count(lab, GRANTS) == 1
    assert synced["success"] is True, synced
    assert [row["session_id"] for row in lab.driver.synced] == [sid]


def _destroy_as_agent(lab, sid, agent_id):
    from modules.tools.sandbox_tools import _run_gated_sandbox_tool

    s = lab.new_session()
    executor = NS(db=s, _widget_gate=lambda *_a, **_kw: None, _policy_gate_check=lambda *_a, **_kw: None)
    call = {"parameters": {"session_id": sid}, "workspace_id": UUID(lab.ws), "agent_id": agent_id,
            "caller_context": {"actor_type": "agent"}}
    try:
        return asyncio.run(_run_gated_sandbox_tool(executor, DESTROY, call, manager=lab.manager))
    finally:
        s.close()


def test_an_agent_ends_only_its_own_sandbox_session(lab):
    theirs = _session(lab.new_session, lab.ws, user_id=None, agent_id=5)
    refused = _destroy_as_agent(lab, theirs, 7)
    assert (refused["success"], refused["error"]) == (False, "Sandbox session belongs to another agent.")
    assert lab.driver.destroyed == []
    assert _run_sql(lab.new_session, "SELECT status FROM sandbox_sessions WHERE id = CAST(:s AS uuid)",
                    s=theirs) == "active"
    ended = _destroy_as_agent(lab, theirs, 5)
    assert ended["success"] is True and lab.driver.destroyed == [theirs]
