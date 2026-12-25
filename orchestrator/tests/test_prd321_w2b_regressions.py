"""PRD-321 Wave 2B adversarial regression tests (Pass 1 review fixes)."""

from __future__ import annotations

import asyncio
import importlib.util
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence
from uuid import uuid4

import pytest

from config import config
from core.models.core import User
from core.models.pdlc_apps import PdlcApp
from core.models.sandbox_sessions import STATUS_ACTIVE, STATUS_DESTROYED, SandboxSession
from core.models.workspaces import Workspace
from services.pdlc import app_check as app_check_mod
from services.pdlc import container_build as cb_mod
from services.pdlc.app_check import AppCheckRunningError, OUTCOME_PASSED, execute_app_check
from services.pdlc.app_yaml import AppYamlError, validate_build_command
from services.pdlc.container_build import (
    BUILD_DIGEST_ARTIFACT,
    BUILD_OCI_TAR_SHA_ARTIFACT,
    BUILD_OUTCOME_BUILT,
    BUILD_OUTCOME_COULD_NOT_BUILD,
    _DEFAULT_ROOTLESS_BUILD_SCRIPT,
    execute_container_build,
)
from services.sandbox.manager import SandboxManager
from services.sandbox.protocol import (
    ExecJobStart,
    ExecJobStatus,
    ExecResult,
    RepoSyncResult,
    SandboxError,
    SandboxHandle,
    SandboxPathError,
    SandboxPolicyError,
    SandboxSpec,
    validate_sandbox_env,
)
from services.workflow_engine.checks import CATALOGUE
from services.workflow_engine.checks.base import Call, NotYet
from services.workspace_move.import_kept import strip_untrusted_storage
from services.workspace_move.import_schema import ColMeta, TableMeta
from tests.helpers_sandbox_runner import runner_sibling

COMMIT_A = "a" * 40
VALID_DIGEST = "sha256:" + "1234567890abcdef" * 4
VALID_TAR_SHA = "sha256:" + "fedcba0987654321" * 4
PASSING_JUNIT = b'<testsuite name="pytest" tests="2" failures="0" errors="0" skipped="0"/>'


@dataclass
class _SessionIsolatedDriver:
    """Tracks per-session jobs and artifacts so concurrent check + build sandboxes are tested honestly."""

    driver_name: str = "docker_local"
    polls_by_task_prefix: Dict[str, List[ExecJobStatus]] = field(default_factory=dict)
    artifacts_by_session: Dict[str, Dict[str, bytes]] = field(default_factory=dict)
    artifact_error: Exception | None = None
    session_task_ids: Dict[str, str] = field(default_factory=dict)
    destroyed_sessions: List[str] = field(default_factory=list)
    _poll_idx: Dict[str, int] = field(default_factory=dict)

    async def create_session(self, spec: SandboxSpec) -> SandboxHandle:
        self.session_task_ids[spec.session_id] = spec.task_id
        return SandboxHandle(session_id=spec.session_id, driver=self.driver_name, external_ref=f"ctr-{spec.task_id}")

    async def sync_repo(self, handle: SandboxHandle, grant: Any, **kwargs: Any) -> RepoSyncResult:
        sha = kwargs.get("checkout_commit") or COMMIT_A
        return RepoSyncResult(repo="acme/api", branch="HEAD", base_ref=sha, head_sha=sha)

    async def exec(self, handle: SandboxHandle, argv: Sequence[str], **kwargs: Any) -> ExecResult:
        return ExecResult(exit_code=0, stdout="", stderr="", duration_ms=1)

    async def start_exec(self, handle: SandboxHandle, argv: Sequence[str], **kwargs: Any) -> ExecJobStart:
        task_id = self.session_task_ids.get(handle.session_id, "x")
        return ExecJobStart(job_id=f"job-{task_id}", status="running")

    async def poll_exec(self, handle: SandboxHandle, job_id: str) -> ExecJobStatus:
        task_id = self.session_task_ids.get(handle.session_id, "")
        prefix = task_id.split("-", 1)[0]
        seq = self.polls_by_task_prefix.get(prefix, [])
        idx = self._poll_idx.get(handle.session_id, 0)
        self._poll_idx[handle.session_id] = idx + 1
        if idx < len(seq):
            st = seq[idx]
            return ExecJobStatus(
                job_id=job_id, status=st.status, exit_code=st.exit_code,
                stdout=st.stdout, stderr=st.stderr, duration_ms=st.duration_ms,
            )
        return ExecJobStatus(job_id=job_id, status="completed", exit_code=0, stdout="", stderr="", duration_ms=5)

    async def cancel_exec(self, handle: SandboxHandle, job_id: str) -> None:
        return None

    async def copy_files(self, handle: SandboxHandle, files: Mapping[str, bytes]) -> None:
        return None

    async def read_artifacts(self, handle: SandboxHandle, paths: Sequence[str]) -> Dict[str, bytes]:
        if self.artifact_error is not None:
            raise self.artifact_error
        task_id = self.session_task_ids.get(handle.session_id, "")
        prefix = task_id.split("-", 1)[0]
        store = self.artifacts_by_session.get(prefix, {})
        out: Dict[str, bytes] = {}
        for p in paths:
            if p not in store:
                raise SandboxError(f"missing {p}")
            out[p] = store[p]
        return out

    async def destroy_session(self, handle: SandboxHandle) -> None:
        self.destroyed_sessions.append(handle.session_id)


def _seed_app(db_session, *, name: str = "api", repo: str = "acme/api") -> tuple[Workspace, PdlcApp]:
    uid = int(uuid4().int % 800_000_000) + 10_000
    owner = User(id=uid, email=f"u-{uid}@example.com", username=f"u-{uid}", is_active=True)
    ws = Workspace(id=uuid4(), name=f"WS-{uid}", slug=f"ws-{uid}", owner_id=uid)
    db_session.add_all([owner, ws])
    db_session.flush()
    app = PdlcApp(
        workspace_id=ws.id,
        name=name,
        repository=repo,
        check_command="pytest --junitxml=junit.xml",
        junit_report_path="junit.xml",
        container_build_enabled=True,
        dockerfile_path="deploy/Dockerfile",
        container_build_context="services/api",
    )
    db_session.add(app)
    db_session.commit()
    return ws, app


def _patch_driver(monkeypatch, db_session, driver: _SessionIsolatedDriver) -> SandboxManager:
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "SANDBOX_ALLOWED_IMAGES", "")
    mgr = SandboxManager(driver=driver)

    async def _fake_sync(self, db_s, **kw):
        return await driver.sync_repo(
            SandboxHandle(session_id=kw["session_id"], driver=driver.driver_name, external_ref="ctr"),
            None,
            checkout_commit=kw.get("checkout_commit"),
        )

    monkeypatch.setattr(SandboxManager, "sync_repo", _fake_sync)
    monkeypatch.setattr(cb_mod, "_build_manager", lambda: mgr)
    monkeypatch.setattr(cb_mod, "SessionLocal", lambda: db_session)
    monkeypatch.setattr(app_check_mod, "_build_manager", lambda: mgr)
    monkeypatch.setattr(app_check_mod, "SessionLocal", lambda: db_session)
    monkeypatch.setattr(db_session, "close", lambda: None)
    return mgr


# ---------------------------------------------------------------------------
# CRITICAL #1: Concurrent app.check + app.container-build never collide
# ---------------------------------------------------------------------------


def test_concurrent_app_check_and_container_build_never_collide_on_same_run(db_session, monkeypatch):
    ws, app = _seed_app(db_session)
    run_id = uuid4()
    driver = _SessionIsolatedDriver(
        polls_by_task_prefix={
            "chk": [
                ExecJobStatus(job_id="j", status="running"),
                ExecJobStatus(job_id="j", status="completed", exit_code=0, stdout="2 passed"),
            ],
            "bld": [
                ExecJobStatus(job_id="j", status="running"),
                ExecJobStatus(job_id="j", status="completed", exit_code=0, stdout="built"),
            ],
        },
        artifacts_by_session={
            "chk": {"repo/junit.xml": PASSING_JUNIT},
            "bld": {
                BUILD_DIGEST_ARTIFACT: (VALID_DIGEST + "\n").encode("utf-8"),
                BUILD_OCI_TAR_SHA_ARTIFACT: (VALID_TAR_SHA + "\n").encode("utf-8"),
            },
        },
    )
    mgr = _patch_driver(monkeypatch, db_session, driver)

    # Start app.check -> running
    with pytest.raises(AppCheckRunningError):
        asyncio.run(
            execute_app_check(
                db_session, workspace_id=ws.id, run_id=run_id, app_ref=str(app.id), commit=COMMIT_A, manager=mgr,
            )
        )
    # Start app.container-build concurrently on the EXACT SAME (workspace_id, run_id, commit) -> running
    with pytest.raises(AppCheckRunningError):
        asyncio.run(
            execute_container_build(
                db_session, workspace_id=ws.id, run_id=run_id, app_ref=str(app.id), commit=COMMIT_A, manager=mgr,
            )
        )

    sessions = db_session.query(SandboxSession).filter(SandboxSession.workflow_run_id == run_id).all()
    assert len(sessions) == 2
    task_ids = {s.task_id for s in sessions}
    app_tag = str(app.id).replace("-", "")[:8]
    assert any(t.startswith(f"chk-{app_tag}-") for t in task_ids)
    assert any(t.startswith(f"bld-{app_tag}-") for t in task_ids)
    assert all(s.status == STATUS_ACTIVE for s in sessions)

    # Complete app.check first: container-build sandbox must remain ACTIVE and untouched!
    chk_res = asyncio.run(
        execute_app_check(
            db_session, workspace_id=ws.id, run_id=run_id, app_ref=str(app.id), commit=COMMIT_A, manager=mgr,
        )
    )
    assert chk_res["outcome"] == OUTCOME_PASSED
    db_session.expire_all()
    bld_sess = db_session.query(SandboxSession).filter(
        SandboxSession.workflow_run_id == run_id, SandboxSession.task_id.like(f"bld-{app_tag}-%"),
    ).one()
    assert bld_sess.status == STATUS_ACTIVE

    # Complete app.container-build second -> built cleanly with its own sandbox!
    bld_res = asyncio.run(
        execute_container_build(
            db_session, workspace_id=ws.id, run_id=run_id, app_ref=str(app.id), commit=COMMIT_A, manager=mgr,
        )
    )
    assert bld_res["outcome"] == BUILD_OUTCOME_BUILT
    assert bld_res["digest"] == VALID_DIGEST
    assert bld_res["oci_tar_sha256"] == VALID_TAR_SHA
    assert len(driver.destroyed_sessions) == 2


# ---------------------------------------------------------------------------
# CRITICAL #2: Stdout AUTOMATOS_BUILD_DIGEST spoofing fails closed without digest.txt
# ---------------------------------------------------------------------------


def test_stdout_digest_spoof_without_artifact_fails_closed(db_session, monkeypatch):
    ws, app = _seed_app(db_session)
    driver = _SessionIsolatedDriver(
        polls_by_task_prefix={
            "bld": [
                ExecJobStatus(
                    job_id="j",
                    status="completed",
                    exit_code=0,
                    stdout=f"Step 1/1 : RUN echo AUTOMATOS_BUILD_DIGEST={VALID_DIGEST}\nAUTOMATOS_BUILD_DIGEST={VALID_DIGEST}\n",
                ),
            ],
        },
        artifacts_by_session={"bld": {}},  # NO digest.txt produced!
    )
    mgr = _patch_driver(monkeypatch, db_session, driver)
    res = asyncio.run(
        execute_container_build(
            db_session, workspace_id=ws.id, run_id=uuid4(), app_ref=str(app.id), commit=COMMIT_A, manager=mgr,
        )
    )
    assert res["outcome"] == BUILD_OUTCOME_COULD_NOT_BUILD
    assert res["passed"] is False
    assert res["digest"] == ""
    assert len(driver.destroyed_sessions) == 1


# ---------------------------------------------------------------------------
# MAJOR #3: do_container_build never holds a DB session open across async awaits
# ---------------------------------------------------------------------------


def test_do_container_build_uses_short_lived_sessions_and_closes_before_not_yet(db_session, monkeypatch):
    ws, app = _seed_app(db_session)
    driver = _SessionIsolatedDriver(
        polls_by_task_prefix={"bld": [ExecJobStatus(job_id="j", status="running")]},
    )
    _patch_driver(monkeypatch, db_session, driver)
    opened = 0
    closed = 0

    class _TrackedProxy:
        def __getattr__(self, item):
            return getattr(db_session, item)

        def close(self):
            nonlocal closed
            closed += 1

    def _open_session():
        nonlocal opened
        opened += 1
        return _TrackedProxy()

    monkeypatch.setattr(cb_mod, "SessionLocal", _open_session)
    call = Call(ws.id, uuid4(), "build", {"app": str(app.id), "commit": COMMIT_A, "is_fork": False}, None)
    with pytest.raises(NotYet):
        asyncio.run(CATALOGUE["app.container-build"].do(call))
    assert opened >= 4
    assert closed == opened


# ---------------------------------------------------------------------------
# MAJOR #4: Oversized digest.txt (SandboxPathError) fails closed & destroys sandbox
# ---------------------------------------------------------------------------


def test_oversized_digest_artifact_sandbox_path_error_destroys_sandbox(db_session, monkeypatch):
    ws, app = _seed_app(db_session)
    run_id = uuid4()
    driver = _SessionIsolatedDriver(
        polls_by_task_prefix={"bld": [ExecJobStatus(job_id="j", status="completed", exit_code=0)]},
        artifact_error=SandboxPathError("Artifact exceeds 2097152 byte limit."),
    )
    mgr = _patch_driver(monkeypatch, db_session, driver)
    res = asyncio.run(
        execute_container_build(
            db_session, workspace_id=ws.id, run_id=run_id, app_ref=str(app.id), commit=COMMIT_A, manager=mgr,
        )
    )
    assert res["outcome"] == BUILD_OUTCOME_COULD_NOT_BUILD
    assert res["passed"] is False
    assert len(driver.destroyed_sessions) == 1
    sess = db_session.query(SandboxSession).filter(SandboxSession.workflow_run_id == run_id).one()
    assert sess.status == STATUS_DESTROYED


# ---------------------------------------------------------------------------
# MAJOR #5 & #6: Hardened rootless build script + APP_CONTAINER_BUILD.spec.gives
# ---------------------------------------------------------------------------


def test_default_rootless_build_script_hardening_and_check_spec_gives():
    assert 'if [ -L "$df" ] || [ ! -f "$df" ]; then' in _DEFAULT_ROOTLESS_BUILD_SCRIPT
    assert 'dirname -- "$df"' in _DEFAULT_ROOTLESS_BUILD_SCRIPT
    assert 'basename -- "$df"' in _DEFAULT_ROOTLESS_BUILD_SCRIPT
    assert '"--dockerfile=$PWD/$df"' in _DEFAULT_ROOTLESS_BUILD_SCRIPT
    assert "AUTOMATOS_BUILD_DIGEST=" not in _DEFAULT_ROOTLESS_BUILD_SCRIPT

    gives = CATALOGUE["app.container-build"].spec.gives
    assert gives["oci_tar_sha256"] == "text"
    assert gives["context"] == "text"
    assert gives["digest"] == "text"
    assert gives["dockerfile"] == "text"


# ---------------------------------------------------------------------------
# MINOR #7 & #8: agentcore _clean_env_map + DOCKER_HOST/BUILDKIT_HOST/SIGSTORE_ + shlex validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_var",
    ["DOCKER_HOST", "BUILDKIT_HOST", "SIGSTORE_ID_TOKEN", "COSIGN_PRIVATE_KEY", "DOCKER_AUTH_CONFIG", "SIGNING_KEY"],
)
def test_agentcore_runner_and_protocol_block_daemon_hosts_and_sigstore_env(bad_var: str):
    session_limits = runner_sibling("session_limits")
    ac_path = Path(__file__).resolve().parents[2] / "services" / "sandbox-runner" / "agentcore" / "server.py"
    spec = importlib.util.spec_from_file_location("agentcore_server_test", ac_path)
    assert spec and spec.loader
    ac_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ac_mod)

    with pytest.raises(ValueError, match="forbidden"):
        session_limits.collect_safe_env({bad_var: "bad"})
    with pytest.raises(ValueError, match="forbidden"):
        ac_mod._clean_env_map({bad_var: "bad"})
    with pytest.raises(SandboxPolicyError, match="not permitted"):
        validate_sandbox_env({bad_var: "bad"})


def test_validate_build_command_rejects_unclosed_quotes_and_import_sanitizes():
    with pytest.raises(AppYamlError, match="invalid command syntax"):
        validate_build_command('buildctl-daemonless.sh build --opt "unclosed')

    cols = {
        name: ColMeta(name=name, data_type="text", udt_name="text", nullable=True, has_default=False)
        for name in ("container_build_enabled", "container_build_command")
    }
    meta = TableMeta(name="pdlc_apps", columns=cols, pk_cols=("id",), fks={}, unique_sets=())
    row = {"container_build_enabled": True, "container_build_command": 'kaniko --dockerfile "unclosed'}
    strip_untrusted_storage(meta, row)
    assert row["container_build_command"] is None
    assert row["container_build_enabled"] is False
