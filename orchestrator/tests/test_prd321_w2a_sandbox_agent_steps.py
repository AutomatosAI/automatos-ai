"""PRD-321 Wave 2A: Sandboxed workflow agent steps, isolation, reaper, branch guard, and coordinator seams."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence
from uuid import uuid4

import pytest

from config import config
from core.models.core import Agent
from core.models.credentials import Credential, CredentialType
from core.models.orchestration import OrchestrationRun, OrchestrationTask
from core.models.orchestration_enums import RunState, TaskState
from core.models.pdlc_apps import PdlcApp
from core.models.sandbox_git_grants import SandboxGitGrant
from core.models.sandbox_sessions import (
    OWNER_KIND_APP_BASELINE,
    OWNER_KIND_WORKFLOW_AGENT,
    OWNER_KIND_WORKFLOW_CHECK,
    STATUS_ACTIVE,
    STATUS_DESTROYED,
    STATUS_EXPIRED,
    SandboxSession,
)
from core.models.workflow_definitions import FINISHED, RUNNING, WorkflowDefinition, WorkflowRun, WorkflowVersion
from core.models.workspaces import Workspace
from core.workspaces.audit import AuditLog
from modules.tools.discovery.workflow_step_tools import (
    WorkflowStepSandboxContext,
    a_sandbox_step,
    a_step_of,
    current_workflow_sandbox,
    may_use,
    nothing_outside_in_a_workflow,
    offered_in_a_step,
)
from modules.tools.sandbox_tools import (
    _ACTION_SPECS,
    MAX_TOOL_ARTIFACT_CHARS,
    _encode_artifact_payload,
    _op_list,
    _run_gated_sandbox_tool,
)
from services.coordinator_service import CoordinatorService
from services.coordinator_step_runner import CoordinatorStepRunner
from services.git_proxy.grants import (
    GitGrantError,
    IssuedGitGrant,
    issue_git_grant,
    validate_branch_prefix,
    validate_exact_branch,
)
from services.git_proxy.pktline import (
    ZERO_OID,
    RefUpdateViolation,
    filter_receive_pack_refs,
    parse_and_validate_receive_pack,
)
from services.pdlc import workflow_sandbox
from services.sandbox.manager import SandboxManager
from services.sandbox.protocol import (
    ExecJobStart,
    ExecJobStatus,
    ExecResult,
    RepoSyncResult,
    SandboxError,
    SandboxHandle,
    SandboxPolicyError,
    SandboxSpec,
)
from services.sandbox.reaper import reap_expired_sessions
from services.workflow_engine import agents as wf_agents, approvals, confirm, ends
from services.workflow_engine.checks import CATALOGUE
from services.workflow_engine.format import BadWorkflow, parse
from services.workflow_engine.format.graph import changes
from services.workflow_engine.moving import Moving
from services.workflow_engine.picture import draw

_SHA_A = "a" * 40
_FAKE_SECRET = "ghp_" + "a" * 26


class _FakeDriver:
    driver_name = "docker_local"

    def __init__(
        self,
        *,
        fail_create: bool = False,
        ls_remote_exit: int = 0,
        ls_remote_stdout: str = "",
        stdout_text: str = "ok\n",
        artifact_bytes: bytes = b"hello",
        exec_error: Optional[str] = None,
    ) -> None:
        self.fail_create = fail_create
        self.ls_remote_exit = ls_remote_exit
        self.ls_remote_stdout = ls_remote_stdout
        self.stdout_text = stdout_text
        self.artifact_bytes = artifact_bytes
        self.exec_error = exec_error
        self.specs: List[SandboxSpec] = []
        self.sync_calls: List[Dict[str, Any]] = []
        self.exec_calls: List[List[str]] = []
        self.destroyed: List[str] = []

    async def create_session(self, spec: SandboxSpec) -> SandboxHandle:
        if self.fail_create:
            raise SandboxPolicyError("No sandbox driver available.")
        self.specs.append(spec)
        return SandboxHandle(session_id=spec.session_id, driver=self.driver_name, external_ref=f"ctr-{spec.session_id}")

    async def sync_repo(
        self, handle: SandboxHandle, grant: IssuedGitGrant, *, base_ref: str = "main",
        branch_name: Optional[str] = None, depth: Optional[int] = 1, checkout_commit: Optional[str] = None,
    ) -> RepoSyncResult:
        self.sync_calls.append({"base_ref": base_ref, "branch_name": branch_name, "allow_write": grant.allow_write})
        return RepoSyncResult(repo=grant.repo, branch=branch_name or base_ref, base_ref=base_ref, head_sha=_SHA_A)

    async def exec(
        self, handle: SandboxHandle, argv: Sequence[str], *, cwd: Optional[str] = None, timeout_s: int = 300,
    ) -> ExecResult:
        self.exec_calls.append(list(argv))
        if self.exec_error:
            raise SandboxError(self.exec_error)
        if list(argv[:3]) == ["git", "ls-remote", "--heads"]:
            return ExecResult(exit_code=self.ls_remote_exit, stdout=self.ls_remote_stdout, stderr="", duration_ms=5)
        return ExecResult(exit_code=0, stdout=self.stdout_text, stderr="", duration_ms=5)

    async def start_exec(self, handle: SandboxHandle, argv: Sequence[str], **kwargs: Any) -> ExecJobStart:
        return ExecJobStart(job_id="j1", status="running")

    async def poll_exec(self, handle: SandboxHandle, job_id: str) -> ExecJobStatus:
        return ExecJobStatus(job_id=job_id, status="completed", exit_code=0)

    async def cancel_exec(self, handle: SandboxHandle, job_id: str) -> None:
        return None

    async def copy_files(self, handle: SandboxHandle, files: Mapping[str, bytes]) -> None:
        return None

    async def read_artifacts(self, handle: SandboxHandle, paths: Sequence[str]) -> Dict[str, bytes]:
        return {p: self.artifact_bytes for p in paths}

    async def destroy_session(self, handle: SandboxHandle) -> None:
        self.destroyed.append(handle.session_id)


def _seed_ws_and_cred(db_session) -> tuple[Workspace, int]:
    ws = Workspace(id=uuid4(), name=f"w2a-{uuid4().hex[:6]}", slug=f"w2a-{uuid4().hex[:8]}")
    db_session.add(ws)
    db_session.flush()
    ct = db_session.query(CredentialType).filter(CredentialType.name == "github_app").first()
    if ct is None:
        ct = CredentialType(name="github_app", display_name="GitHub App", category="scm", schema_definition=[])
        db_session.add(ct)
        db_session.flush()
    cred = Credential(
        workspace_id=ws.id, credential_type_id=ct.id, name="gh-app", encrypted_data="{}", is_active=True,
    )
    db_session.add(cred)
    db_session.commit()
    return ws, int(cred.id)


def _seed_workflow_run(db_session, ws_id, *, state: str = RUNNING) -> WorkflowRun:
    defn = WorkflowDefinition(
        id=uuid4(), workspace_id=ws_id, name=f"wf-{uuid4().hex[:6]}", title="WF", latest_version=1,
    )
    db_session.add(defn)
    db_session.flush()
    ver = WorkflowVersion(definition_id=defn.id, version=1, source="name: x", digest="d" * 64)
    db_session.add(ver)
    db_session.flush()
    run = WorkflowRun(
        id=uuid4(), workspace_id=ws_id, definition_id=defn.id, version=1,
        title="WF", about="Run", state=state, facts={}, agents={}, record={},
    )
    db_session.add(run)
    db_session.commit()
    return run


def _pkt(payload: bytes) -> bytes:
    return f"{len(payload) + 4:04x}".encode("ascii") + payload


class _StubExecutor:
    def __init__(self, db) -> None:
        self.db = db

    def _widget_gate(self, *args: Any, **kwargs: Any) -> None:
        return None

    def _policy_gate_check(self, *args: Any, **kwargs: Any) -> None:
        return None


# ---------------------------------------------------------------------------
# 1. OWNER_KIND_WORKFLOW_AGENT isolation, schema pinning, & redaction
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_workflow_agent_sandbox_isolation_schema_pinning_and_redaction(db_session, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "GIT_PROXY_BASE_URL", "http://127.0.0.1:8000")
    monkeypatch.setattr(config, "POLICY_PLANE_MODE", "off")
    ws, cred_id = _seed_ws_and_cred(db_session)
    run = _seed_workflow_run(db_session, ws.id, state=RUNNING)
    driver = _FakeDriver(stdout_text=f"token={_FAKE_SECRET}\n", artifact_bytes=f"key={_FAKE_SECRET}".encode())
    mgr = SandboxManager(driver=driver)

    agent_sbx, _ = await mgr.create_session(
        db_session, workspace_id=ws.id, task_id="wf-1", image_ref="python:3.12-slim",
        repo="acme/demo", credential_id=cred_id, allow_write=True, agent_id=7,
        owner_kind=OWNER_KIND_WORKFLOW_AGENT, workflow_run_id=run.id, exact_branch="automatos/task-1-fix",
    )
    check_sbx, _ = await mgr.create_session(
        db_session, workspace_id=ws.id, task_id="chk-1", image_ref="python:3.12-slim",
        repo="acme/demo", credential_id=cred_id, allow_write=False,
        owner_kind=OWNER_KIND_WORKFLOW_CHECK, workflow_run_id=run.id,
    )

    # Generic agent calls & sandbox_list cannot access workflow_agent sessions
    with pytest.raises(SandboxPolicyError):
        await mgr.exec(db_session, workspace_id=ws.id, session_id=str(agent_sbx.id), argv=["ls"], caller="agent")
    with pytest.raises(SandboxPolicyError):
        await mgr.destroy_session(db_session, workspace_id=ws.id, session_id=str(agent_sbx.id), caller="agent")
    assert _op_list(mgr, db_session, {}, workspace_id=ws.id)["data"]["count"] == 0

    schemas = [
        {"function": {"name": name, "parameters": dict(defn.parameters)}}
        for name, defn in _ACTION_SPECS.items()
    ]
    with a_step_of(True):
        assert offered_in_a_step(schemas) == []
        for name in _ACTION_SPECS:
            assert may_use(db_session, name, {}, composio=False) is False

    ctx = WorkflowStepSandboxContext(
        session_id=str(agent_sbx.id), workflow_run_id=str(run.id), step_id="code",
        app_id="app-1", branch="automatos/task-1-fix", allow_write=True, agent_id=7,
    )
    with a_step_of(True, sandbox=ctx):
        offered = offered_in_a_step(schemas)
        assert {s["function"]["name"] for s in offered} == {"sandbox_exec", "sandbox_read_artifacts"}
        # Finding 2: session_id removed from required in deep copy, original untouched
        for item in offered:
            assert "session_id" not in item["function"]["parameters"]["required"]
            assert "automatically pinned" in item["function"]["parameters"]["properties"]["session_id"]["description"]
        assert "session_id" in _ACTION_SPECS["sandbox_exec"].parameters["required"]

        exec_res = await _run_gated_sandbox_tool(
            _StubExecutor(db_session), "sandbox_exec",
            {"workspace_id": ws.id, "agent_id": 7, "parameters": {"argv": ["echo", "hi"]}},
            manager=mgr,
        )
        assert exec_res["success"] is True and _FAKE_SECRET not in exec_res["data"]["stdout"]
        read_res = await _run_gated_sandbox_tool(
            _StubExecutor(db_session), "sandbox_read_artifacts",
            {"workspace_id": ws.id, "agent_id": 7, "parameters": {"paths": ["out.txt"]}},
            manager=mgr,
        )
        assert read_res["success"] is True and _FAKE_SECRET not in read_res["data"]["out.txt"]["content"]

        bad_res = await _run_gated_sandbox_tool(
            _StubExecutor(db_session), "sandbox_exec",
            {"workspace_id": ws.id, "agent_id": 7, "parameters": {"session_id": str(check_sbx.id), "argv": ["ls"]}},
            manager=mgr,
        )
        assert bad_res["success"] is False and "assigned sandbox session" in bad_res["error"]

    # Finding 3b: a_sandbox_step WITHOUT a_step_of(True) must NOT bypass confirmation or grant access
    with a_sandbox_step(ctx):
        blocked_outside = await _run_gated_sandbox_tool(
            _StubExecutor(db_session), "sandbox_exec",
            {"workspace_id": ws.id, "agent_id": 7, "parameters": {"argv": ["ls"]}},
            manager=mgr,
        )
        assert blocked_outside["success"] is False and blocked_outside.get("requires_approval") is True

    # workflow_check session rejected even inside workflow step with matching ctx
    wrong_ctx = WorkflowStepSandboxContext(
        session_id=str(check_sbx.id), workflow_run_id=str(run.id), step_id="code",
        app_id="app-1", branch="automatos/task-1-fix", allow_write=False,
    )
    with a_step_of(True, sandbox=wrong_ctx):
        refused = await _run_gated_sandbox_tool(
            _StubExecutor(db_session), "sandbox_exec",
            {"workspace_id": ws.id, "agent_id": 7, "parameters": {"argv": ["ls"]}},
            manager=mgr,
        )
        assert refused["success"] is False and "assigned sandbox session" in refused["error"]

    # Finding 7: error messages from sandbox tools redact secrets
    err_mgr = SandboxManager(driver=_FakeDriver(exec_error=f"auth failed with {_FAKE_SECRET}"))
    with a_step_of(True, sandbox=ctx):
        err_res = await _run_gated_sandbox_tool(
            _StubExecutor(db_session), "sandbox_exec",
            {"workspace_id": ws.id, "agent_id": 7, "parameters": {"argv": ["false"]}},
            manager=err_mgr,
        )
        assert err_res["success"] is False
        assert _FAKE_SECRET not in err_res["error"] and "[REDACTED]" in err_res["error"]

    # Finding 13: redact secrets (including truncated/unclosed PEM header) BEFORE truncation
    pem_prefix = ("x" * (MAX_TOOL_ARTIFACT_CHARS - 20)) + "-----BEGIN PRIVATE KEY-----\nSUPERSECRETKEYDATA"
    encoded = _encode_artifact_payload(pem_prefix.encode("utf-8"), "key.pem")
    assert "SUPERSECRETKEYDATA" not in encoded["content"] and "[REDACTED]" in encoded["content"]

    class _FakeUnified:
        db = db_session

        def _resolve_effective_call(self, asked: str, params: Any):
            return asked, params, False

        @nothing_outside_in_a_workflow
        async def execute_tool(self, tool_name: str, parameters: Dict[str, Any], **kwargs: Any) -> Dict[str, Any]:
            return {"success": True, "tool": tool_name}

    with a_step_of(True, sandbox=ctx):
        assert (await _FakeUnified().execute_tool("sandbox_create", {"task_id": "x", "image_ref": "py"}))["success"] is False


# ---------------------------------------------------------------------------
# 2. Reaper handles OWNER_KIND_WORKFLOW_AGENT while preserving RUNNING & app_baseline
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reaper_preserves_running_workflow_agent_and_reaps_ended_or_missing(db_session, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    ws, _ = _seed_ws_and_cred(db_session)
    live_run = _seed_workflow_run(db_session, ws.id, state=RUNNING)
    ended_run = _seed_workflow_run(db_session, ws.id, state=FINISHED)
    now = datetime.now(timezone.utc)

    def _add_sbx(owner_kind: str, run_id) -> SandboxSession:
        row = SandboxSession(
            workspace_id=ws.id, task_id=f"t-{uuid4().hex[:6]}", driver="docker_local",
            status=STATUS_ACTIVE, image_ref="python:3.12-slim", owner_kind=owner_kind,
            workflow_run_id=run_id, expires_at=now + timedelta(minutes=20),
        )
        db_session.add(row)
        return row

    live_agent = _add_sbx(OWNER_KIND_WORKFLOW_AGENT, live_run.id)
    ended_agent = _add_sbx(OWNER_KIND_WORKFLOW_AGENT, ended_run.id)
    orphan_agent = _add_sbx(OWNER_KIND_WORKFLOW_AGENT, uuid4())
    baseline = _add_sbx(OWNER_KIND_APP_BASELINE, uuid4())
    db_session.commit()

    stats = await reap_expired_sessions(db_session, manager=SandboxManager(driver=_FakeDriver()), now=now)
    assert stats["reaped"] == 2
    for row in (live_agent, ended_agent, orphan_agent, baseline):
        db_session.refresh(row)
    assert live_agent.status == STATUS_ACTIVE and baseline.status == STATUS_ACTIVE
    assert ended_agent.status == STATUS_EXPIRED and orphan_agent.status == STATUS_EXPIRED


# ---------------------------------------------------------------------------
# 3. Single-branch push guard + unconditional automatos/task- defense-in-depth
# ---------------------------------------------------------------------------


def test_exact_single_branch_push_guard_in_grants_and_pktline(db_session):
    assert validate_exact_branch("automatos/task-1-work") == "automatos/task-1-work"
    assert validate_branch_prefix("42") == "automatos/task-42-"
    for bad in ("main", "master", "automatos/task-1-", "automatos/task-1/", "feature/x", "automatos/task-1/../main"):
        with pytest.raises(GitGrantError):
            validate_exact_branch(bad)

    branch = "automatos/task-1-work"
    ok_body = _pkt(f"{ZERO_OID} {_SHA_A} refs/heads/{branch}\x00report-status\n".encode()) + b"0000"
    assert parse_and_validate_receive_pack(ok_body, allowed_branch_prefix=branch).updates[0].refname == f"refs/heads/{branch}"

    # Finding 14a: non-automatos/task- prefix is unconditionally refused even for delimiter prefixes
    feat_body = _pkt(f"{ZERO_OID} {_SHA_A} refs/heads/feature/evil\x00report-status\n".encode()) + b"0000"
    with pytest.raises(RefUpdateViolation, match="automatos/task-"):
        parse_and_validate_receive_pack(feat_body, allowed_branch_prefix="feature/")

    for bad_ref in (f"refs/heads/{branch}-extra", "refs/heads/main", "refs/tags/v1.0.0"):
        body = _pkt(f"{ZERO_OID} {_SHA_A} {bad_ref}\x00report-status\n".encode()) + b"0000"
        with pytest.raises(RefUpdateViolation):
            parse_and_validate_receive_pack(body, allowed_branch_prefix=branch)

    del_body = _pkt(f"{_SHA_A} {ZERO_OID} refs/heads/{branch}\x00report-status\n".encode()) + b"0000"
    with pytest.raises(RefUpdateViolation):
        parse_and_validate_receive_pack(del_body, allowed_branch_prefix=branch, allow_delete=False)

    adv = (
        _pkt(b"# service=git-receive-pack\n") + b"0000"
        + _pkt(f"{_SHA_A} refs/heads/main\x00report-status\n".encode())
        + _pkt(f"{_SHA_A} refs/heads/{branch}\n".encode())
        + _pkt(f"{_SHA_A} refs/heads/{branch}-extra\n".encode())
        + b"0000"
    )
    filtered = filter_receive_pack_refs(adv, allowed_branch_prefix=branch)
    assert f"refs/heads/{branch}\n".encode() in filtered
    assert f"refs/heads/{branch}-extra".encode() not in filtered

    ws, cred_id = _seed_ws_and_cred(db_session)
    issued = issue_git_grant(
        db_session, workspace_id=ws.id, task_id="1", credential_id=cred_id,
        repo="acme/demo", proxy_base_url="http://127.0.0.1:8000", exact_branch=branch,
    )
    assert issued.allowed_branch_prefix == branch


# ---------------------------------------------------------------------------
# 4. Workflow YAML, US-307, picture, approval on WrongType retry, & changed.made
# ---------------------------------------------------------------------------


_WRITE_SANDBOX_YAML = """
name: fix-bug
title: Fix a bug
about: "Fix ${app} on ${branch}"
facts:
  app: text
  branch: text
starts:
  by: hand
steps:
  - id: ok
    title: Approve coding
    approval:
      - from: [role:admin]
  - id: code
    title: Implement fix
    after: [ok]
    agent: Coder
    sandbox:
      app: "${app}"
      branch: "${branch}"
      write: true
    gives:
      summary: text
    does: "Fix the bug in ${app}"
"""


def test_workflow_yaml_sandbox_approval_retry_and_changed_audit(db_session, monkeypatch):
    parsed = parse(_WRITE_SANDBOX_YAML, CATALOGUE)
    code_step = next(s for s in parsed.body["steps"] if s["id"] == "code")
    assert changes(code_step, CATALOGUE) is True
    assert confirm.changes_outside(parsed.body, CATALOGUE) is True

    pic = draw(parsed.body, CATALOGUE)
    code_card = next(c for c in pic["cards"] if c["id"] == "code")
    lines_text = " ".join("".join(p.get("text") or f"[{p['fact']}]" for p in ln["parts"]) for ln in code_card["lines"])
    assert "Works in a sandbox for [app] on branch [branch] (can push)" in lines_text

    no_approval = """
name: fix-bug
title: Fix a bug
about: "Fix ${app} on ${branch}"
facts:
  app: text
  branch: text
starts:
  by: hand
steps:
  - id: code
    title: Implement fix
    agent: Coder
    sandbox:
      app: "acme/demo"
      branch: "automatos/task-9-fix"
      write: true
    does: "Fix the bug"
"""
    with pytest.raises(BadWorkflow, match="approval"):
        parse(no_approval, CATALOGUE)

    # Finding 14b: approvals.what() includes literal sandbox.app and sandbox.branch
    lit_parsed = parse(no_approval.replace("write: true", "write: true\n    without_approval: true"), CATALOGUE)
    ws, _ = _seed_ws_and_cred(db_session)
    agent = Agent(workspace_id=ws.id, name="Coder", agent_type="custom", status="active", configuration={})
    db_session.add(agent)
    db_session.flush()
    mission = OrchestrationRun(
        id=uuid4(), workspace_id=ws.id, goal="Fix", state=RunState.RUNNING.value,
        created_by="test", config={"workflow": True},
    )
    db_session.add(mission)
    run = _seed_workflow_run(db_session, ws.id, state=RUNNING)
    run.mission_id = mission.id
    run.facts = {"app": "acme/demo", "branch": "automatos/task-9-fix"}
    run.agents = {"code": agent.id}
    db_session.commit()

    moving = Moving(db_session, run, mission, lit_parsed.body, datetime.now(timezone.utc))
    what = approvals.what(moving, lit_parsed.body["steps"][0])
    assert what["inputs"]["sandbox.app"] == "acme/demo"
    assert what["inputs"]["sandbox.branch"] == "automatos/task-9-fix"

    # Finding 5: WrongType retry re-checks approvals.cleared() before requeueing
    moving_w = Moving(db_session, run, mission, parsed.body, datetime.now(timezone.utc))
    cleared_flag = {"ok": True}
    monkeypatch.setattr(approvals, "cleared", lambda _m, _s: cleared_flag["ok"])
    monkeypatch.setattr(approvals, "rests_on", lambda _m, _s: [])
    wf_agents.go(moving_w, code_step)
    first_task = db_session.query(OrchestrationTask).filter(OrchestrationTask.run_id == mission.id).one()
    assert first_task.input_context["workflow_sandbox"]["allow_write"] is True
    assert "Stopping is a good answer" in (first_task.description or "")
    assert db_session.query(SandboxSession).filter(SandboxSession.workflow_run_id == run.id).count() == 0

    # Agent returns invalid JSON while approval has lapsed -> must NOT queue retry task!
    first_task.state = TaskState.VERIFIED.value
    first_task.output = "not json at all"
    db_session.flush()
    cleared_flag["ok"] = False
    wf_agents.go(moving_w, code_step)
    assert db_session.query(OrchestrationTask).filter(OrchestrationTask.run_id == mission.id).count() == 1
    assert moving_w.entry("code").get("retry_problem")

    # Once re-approved, retry queues and valid JSON records changed.made audit (Finding 14b)
    cleared_flag["ok"] = True
    wf_agents.go(moving_w, code_step)
    tasks = db_session.query(OrchestrationTask).filter(OrchestrationTask.run_id == mission.id).all()
    assert len(tasks) == 2
    retry_task = next(t for t in tasks if t.id != first_task.id)
    retry_task.state = TaskState.VERIFIED.value
    retry_task.output = '{"summary": "fixed"}'
    db_session.flush()
    wf_agents.go(moving_w, code_step)
    audit = db_session.query(AuditLog).filter(
        AuditLog.workspace_id == ws.id, AuditLog.action == "workflow_run:changed",
    ).first()
    assert audit is not None


# ---------------------------------------------------------------------------
# 5. CoordinatorStepRunner + inline CoordinatorService + probe/malformed fail-closed
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_coordinator_runner_inline_path_and_fail_closed_guards(monkeypatch):
    from core.database.database import SessionLocal

    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "GIT_PROXY_BASE_URL", "http://127.0.0.1:8000")
    db_session = SessionLocal()
    ws, cred_id = _seed_ws_and_cred(db_session)
    try:
        run = _seed_workflow_run(db_session, ws.id, state=RUNNING)
        app = PdlcApp(
            id=uuid4(), workspace_id=ws.id, name="demo", repository="acme/demo",
            folder=".", default_branch="main", sandbox_image="python:3.12-slim",
        )
        db_session.add(app)
        db_session.commit()
        monkeypatch.setattr(workflow_sandbox, "find_workspace_github_app", lambda _db, _ws: (SimpleNamespace(id=cred_id), {}))

        branch = "automatos/task-42-fix"
        spec = {
            "app_ref": str(app.id), "branch": branch, "allow_write": True,
            "workflow_run_id": str(run.id), "workspace_id": str(ws.id), "step_id": "code",
        }

        # Background runner: exact tab-delimited ls-remote match fetches round-2 branch & destroys in finally
        driver = _FakeDriver(ls_remote_stdout=f"{_SHA_A}\trefs/heads/{branch}\n")
        monkeypatch.setattr(workflow_sandbox, "_build_manager", lambda: SandboxManager(driver=driver))
        seen_ctx: List[Optional[WorkflowStepSandboxContext]] = []
        finished: List[Dict[str, Any]] = []

        async def _run_io(_step: Dict[str, Any]) -> Dict[str, Any]:
            seen_ctx.append(current_workflow_sandbox())
            return {"status": "completed", "output": "done"}

        async def _on_fin(_r, _t, _a, res: Dict[str, Any]) -> None:
            finished.append(res)

        runner = CoordinatorStepRunner(max_concurrent=2)
        step = {"task": SimpleNamespace(id=uuid4(), run_id=run.id, input_context={"workflow_sandbox": spec}), "workspace_id": ws.id}
        runner.launch(step=step, run_id=run.id, agent_id=7, workflow=True, links=None, run_io=_run_io, on_finished=_on_fin)
        await runner.settle()
        assert len(seen_ctx) == 1 and seen_ctx[0] is not None and seen_ctx[0].branch == branch
        assert ["git", "fetch", "--depth", "1", "origin", f"refs/heads/{branch}"] in driver.exec_calls
        assert len(driver.destroyed) == 1

        # Finding 1: Inline CoordinatorService._run_inline_step also enforces sandbox & Rule 2
        inline_seen: List[Optional[WorkflowStepSandboxContext]] = []
        svc = CoordinatorService.__new__(CoordinatorService)

        async def _inline_task_io(_p: Dict[str, Any]) -> Dict[str, Any]:
            inline_seen.append(current_workflow_sandbox())
            return {"status": "completed"}

        svc._task_io = _inline_task_io
        inline_step = {"task": SimpleNamespace(id=uuid4(), run_id=run.id, input_context={"workflow_sandbox": spec}), "workspace_id": ws.id, "agent_id": 7}
        await svc._run_inline_step(inline_step, workflow=True, links=None)
        assert len(inline_seen) == 1 and inline_seen[0] is not None and len(driver.destroyed) == 2

        # Finding 3a: Non-workflow step (workflow=False) with workflow_sandbox fails closed
        with pytest.raises(SandboxPolicyError, match="only for workflow steps"):
            await svc._run_inline_step(inline_step, workflow=False, links=None)

        # Finding 4: Malformed workflow_sandbox fails closed instead of falling through
        bad_step = {"task": SimpleNamespace(id=uuid4(), run_id=run.id, input_context={"workflow_sandbox": "bad-spec"}), "agent_id": 7}
        with pytest.raises(SandboxPolicyError, match="Malformed workflow_sandbox"):
            await svc._run_inline_step(bad_step, workflow=True, links=None)

        # Finding 6: ls-remote non-zero exit fails closed; substring ref does not match; missing read-only branch fails closed
        monkeypatch.setattr(workflow_sandbox, "_build_manager", lambda: SandboxManager(driver=_FakeDriver(ls_remote_exit=128)))
        with pytest.raises(SandboxError, match="Failed probing remote branch"):
            await svc._run_inline_step(inline_step, workflow=True, links=None)

        sub_driver = _FakeDriver(ls_remote_stdout=f"{_SHA_A}\trefs/heads/{branch}-extra\n")
        monkeypatch.setattr(workflow_sandbox, "_build_manager", lambda: SandboxManager(driver=sub_driver))
        ro_spec = {**spec, "allow_write": False}
        ro_step = {"task": SimpleNamespace(id=uuid4(), run_id=run.id, input_context={"workflow_sandbox": ro_spec}), "workspace_id": ws.id, "agent_id": 7}
        with pytest.raises(SandboxError, match="does not exist on origin"):
            await svc._run_inline_step(ro_step, workflow=True, links=None)
        assert len(sub_driver.destroyed) == 1

        # Finding 1 (Pass 2): read-only sandbox with omitted branch uses app default_branch & succeeds
        ro_yaml = """
name: inspect-app
title: Inspect app
about: "Inspect ${app}"
facts:
  app: text
starts:
  by: hand
steps:
  - id: inspect
    title: Inspect codebase
    agent: Coder
    sandbox:
      app: "${app}"
    does: "Inspect ${app}"
"""
        ro_parsed = parse(ro_yaml, CATALOGUE)
        ro_moving = Moving(db_session, run, None, ro_parsed.body, datetime.now(timezone.utc))
        ro_moving.run.facts = {"app": str(app.id)}
        ro_spec_omitted = wf_agents._sandbox_spec(ro_moving, ro_parsed.body["steps"][0])
        assert ro_spec_omitted["branch"] == "" and ro_spec_omitted["allow_write"] is False
        assert "default branch" in wf_agents._brief(ro_moving, ro_parsed.body["steps"][0], None, ro_spec_omitted)
        ro_default_seen: List[Optional[WorkflowStepSandboxContext]] = []

        async def _ro_io(_p: Dict[str, Any]) -> Dict[str, Any]:
            ro_default_seen.append(current_workflow_sandbox())
            return {"status": "completed"}

        ro_driver = _FakeDriver(ls_remote_stdout="")
        monkeypatch.setattr(workflow_sandbox, "_build_manager", lambda: SandboxManager(driver=ro_driver))
        svc._task_io = _ro_io
        ro_omitted_step = {
            "task": SimpleNamespace(id=uuid4(), run_id=run.id, input_context={"workflow_sandbox": ro_spec_omitted}),
            "workspace_id": ws.id, "agent_id": 7,
        }
        await svc._run_inline_step(ro_omitted_step, workflow=True, links=None)
        assert len(ro_default_seen) == 1 and ro_default_seen[0] is not None and ro_default_seen[0].branch == "main"
        assert len(ro_driver.destroyed) == 1

        # Finding 2 (Pass 2): inline pre-I/O SandboxPolicyError ALWAYS closes owned DB session (zero leak)
        closed_flags: List[str] = []

        class _TrackedSession:
            def commit(self) -> None:
                closed_flags.append("commit")

            def rollback(self) -> None:
                closed_flags.append("rollback")

            def close(self) -> None:
                closed_flags.append("close")

        ran_without: List[bool] = []
        svc._task_io = lambda _p: ran_without.append(True)
        monkeypatch.setattr(workflow_sandbox, "_build_manager", lambda: SandboxManager(driver=_FakeDriver(fail_create=True)))
        inline_with_session = {**inline_step, "session": _TrackedSession()}
        with pytest.raises(SandboxPolicyError):
            await svc._run_inline_step(inline_with_session, workflow=True, links=None)
        assert ran_without == []
        assert "close" in closed_flags

        # ends.py revokes grants synchronously and cleanup_run_sandboxes destroys lingering workflow_agent sessions
        clean_mgr = SandboxManager(driver=_FakeDriver())
        monkeypatch.setattr(workflow_sandbox, "_build_manager", lambda: clean_mgr)
        lingering, grant = await clean_mgr.create_session(
            db_session, workspace_id=ws.id, task_id="wf-lingering", image_ref="python:3.12-slim",
            repo="acme/demo", credential_id=cred_id, allow_write=True,
            owner_kind=OWNER_KIND_WORKFLOW_AGENT, workflow_run_id=run.id, exact_branch=branch,
        )
        assert workflow_sandbox.revoke_run_sandbox_grants_sync(db_session, run.id) == 1
        db_session.commit()
        assert db_session.get(SandboxGitGrant, grant.grant_id).revoked_at is not None
        assert await ends.cleanup_run_sandboxes(ws.id, run.id) >= 1
        db_session.expire_all()
        db_session.refresh(lingering)
        assert lingering.status == STATUS_DESTROYED
    finally:
        db_session.rollback()
        db_session.query(Workspace).filter(Workspace.id == ws.id).delete()
        db_session.commit()
        db_session.close()
