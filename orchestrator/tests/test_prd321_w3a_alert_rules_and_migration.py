"""PRD-321 Wave 3A: Wave 3 migration, models, workspace move safety, app.yaml, API, alert rules check, and workflow DAG."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import stat
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from uuid import UUID, uuid4

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from api.pdlc_apps import ADMIN_ONLY_FIELDS, router as pdlc_apps_router
from config import config
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import SessionLocal, get_db
from core.models.core import BoardTask, Chat, User
from core.models.pdlc_apps import (
    PDLC_LEVEL_CHECKABLE,
    PDLC_LEVEL_CONNECTED,
    PDLC_LEVEL_TRACEABLE,
    PROVENANCE_MODE_GITHUB_ATTESTATIONS,
    PdlcApp,
)
from core.models.pdlc_approvals import APPROVAL_POLICY_FLEXIBLE
from core.models.pdlc_releases import (
    INCIDENT_LINK_KIND_AUTO,
    INCIDENT_LINK_KIND_MANUAL,
    RELEASE_STATUS_PENDING,
    PdlcIncidentLink,
    PdlcRelease,
)
from core.models.workflow_definitions import FINISHED
from core.models.workspaces import Workspace
from core.workspaces.audit import AuditLog
from core.workspaces.models import WorkspaceMember
from services.pdlc import alert_rules as alert_rules_mod
from services.pdlc.alert_rules import (
    _ALERT_RULES_SANDBOX_SCRIPT,
    ALERT_OUTCOME_COULD_NOT_CHECK,
    ALERT_OUTCOME_FAILED,
    ALERT_OUTCOME_PASSED,
    ALERT_OUTCOME_SKIPPED,
    JSON_RESULT_PREFIX,
    NO_PROMTOOL_FOR_TESTS_MSG,
    execute_alert_rules_check,
)
from services.pdlc.app_yaml import AppYamlError, parse_app_yaml
from services.pdlc.approvals import set_approval_policy
from services.pdlc.ticket_to_merge import TICKET_TO_MERGE_WORKFLOW_YAML
from services.sandbox.manager import SandboxManager
from services.sandbox.protocol import (
    ExecJobStart,
    ExecJobStatus,
    ExecResult,
    RepoSyncResult,
    SandboxHandle,
    SandboxSpec,
)
from services.workflow_engine import answers, calls, cards
from services.workflow_engine.checks import CATALOGUE
from services.workflow_engine.checks.base import Call, NotYet
from services.workflow_engine.format import parse as parse_workflow
from services.workflow_engine.format.spec import MAX_STEPS
from services.workspace_move.import_kept import strip_untrusted_storage
from services.workspace_move.import_schema import ColMeta, TableMeta
from services.workspace_move.table_map import rule_for
from tests.test_prd321_w2c_ticket_to_merge import (
    SHA_3,
    _client_for as _changes_client_for,
    _drive_workflow,
    _happy_path_stub,
    _patch_local_db,
    _seed_workspace as _seed_ticket_workspace,
)

COMMIT_SHA = "b" * 40
DIGEST = "sha256:" + ("c" * 64)

_CREATE_NOTIFICATIONS_SQL = """
CREATE TABLE IF NOT EXISTS notifications (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    user_id INTEGER REFERENCES users(id) ON DELETE CASCADE,
    event_type VARCHAR(50) NOT NULL,
    title VARCHAR(255) NOT NULL,
    message TEXT,
    link_type VARCHAR(30),
    link_id TEXT,
    agent_id INTEGER,
    agent_name VARCHAR(100),
    status VARCHAR(20) NOT NULL DEFAULT 'ok',
    read_at TIMESTAMPTZ,
    dismissed_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
)
"""


@pytest.fixture(scope="module", autouse=True)
def _ensure_notifications_table():
    with SessionLocal() as db:
        db.execute(text(_CREATE_NOTIFICATIONS_SQL))
        db.commit()


def _seed_ws_users(db_session):
    ws = Workspace(id=uuid4(), name="W3A WS", slug=f"w3a-{uuid4().hex[:8]}")
    db_session.add(ws)
    users: Dict[str, User] = {}
    for role in ("admin", "editor"):
        suf = uuid4().hex[:8]
        u = User(
            username=f"{role}_{suf}",
            clerk_user_id=f"clk_{role}_{suf}",
            email=f"{role}.{suf}@example.test",
            name=role.title(),
        )
        db_session.add(u)
        db_session.flush()
        db_session.add(WorkspaceMember(workspace_id=ws.id, user_id=u.id, role=role))
        users[role] = u
    db_session.commit()
    return ws, users


def _apps_client(db_session, ws: Workspace, user: User) -> TestClient:
    app = FastAPI()
    app.include_router(pdlc_apps_router)
    ctx = RequestContext(
        user=SimpleNamespace(id=user.id, clerk_user_id=user.clerk_user_id, email=user.email, system_role="user"),
        workspace_id=ws.id,
        auth_type="clerk",
    )
    app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    app.dependency_overrides[get_db] = lambda: db_session
    return TestClient(app)


# ---------------------------------------------------------------------------
# 1. Wave 3 migration, models, constraints, and workspace_move safety
# ---------------------------------------------------------------------------


def test_wave3_migration_models_constraints_and_partial_uniques(db_session):
    mig_path = (
        Path(__file__).resolve().parents[1]
        / "alembic"
        / "versions"
        / "prd321_w3_pdlc_release_and_after_20261226.py"
    )
    spec = importlib.util.spec_from_file_location("prd321_w3_mig", mig_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    assert mod.revision == "prd321_w3_pdlc_release_and_after_20261226"
    assert mod.down_revision == "prd321_w2_pdlc_ticket_to_merge_20261226"

    ws, users = _seed_ws_users(db_session)
    app = PdlcApp(workspace_id=ws.id, name="api", repository="acme/api")
    db_session.add(app)
    db_session.commit()
    db_session.refresh(app)
    assert app.provenance_mode == PROVENANCE_MODE_GITHUB_ATTESTATIONS
    assert app.release_paths == [] and app.service_labels == []

    # PdlcApp provenance_mode check constraint
    with pytest.raises(IntegrityError):
        with db_session.begin_nested():
            db_session.add(PdlcApp(workspace_id=ws.id, name="bad", repository="acme/bad", provenance_mode="invalid"))
            db_session.flush()

    # PdlcRelease row + status constraint
    rel = PdlcRelease(
        workspace_id=ws.id,
        app_id=app.id,
        commit_sha=COMMIT_SHA,
        image_digest=DIGEST,
        image_ref=f"ghcr.io/acme/api@{DIGEST}",
        provenance_verified=True,
        provenance_summary={"issuer": "https://token.actions.githubusercontent.com"},
        released_by=users["admin"].id,
    )
    db_session.add(rel)
    db_session.commit()
    db_session.refresh(rel)
    assert rel.status == RELEASE_STATUS_PENDING

    with pytest.raises(IntegrityError):
        with db_session.begin_nested():
            db_session.add(
                PdlcRelease(workspace_id=ws.id, app_id=app.id, commit_sha=COMMIT_SHA, image_digest=DIGEST, status="bogus")
            )
            db_session.flush()

    # PdlcIncidentLink requires room or task target, and enforces partial unique indexes
    with pytest.raises(IntegrityError):
        with db_session.begin_nested():
            db_session.add(PdlcIncidentLink(workspace_id=ws.id, release_id=rel.id, link_kind=INCIDENT_LINK_KIND_MANUAL))
            db_session.flush()

    chat = Chat(id=uuid4(), workspace_id=ws.id, user_id=users["admin"].id, title="Incident Room")
    task = BoardTask(workspace_id=ws.id, title="Incident Ticket", status="inbox")
    db_session.add_all([chat, task])
    db_session.commit()
    db_session.refresh(task)

    link_room = PdlcIncidentLink(
        workspace_id=ws.id, release_id=rel.id, incident_room_id=chat.id, link_kind=INCIDENT_LINK_KIND_AUTO,
    )
    link_task = PdlcIncidentLink(
        workspace_id=ws.id, release_id=rel.id, incident_task_id=task.id, link_kind=INCIDENT_LINK_KIND_MANUAL,
    )
    db_session.add_all([link_room, link_task])
    db_session.commit()

    with pytest.raises(IntegrityError):
        with db_session.begin_nested():
            db_session.add(PdlcIncidentLink(workspace_id=ws.id, release_id=rel.id, incident_room_id=chat.id))
            db_session.flush()

    with pytest.raises(IntegrityError):
        with db_session.begin_nested():
            db_session.add(PdlcIncidentLink(workspace_id=ws.id, release_id=rel.id, incident_task_id=task.id))
            db_session.flush()


def test_workspace_move_table_map_and_import_kept_sanitization():
    for tbl in ("pdlc_releases", "pdlc_incident_links"):
        rule = rule_for(tbl)
        assert rule is not None and rule.moved is False

    cols = [
        "image_repository",
        "cosign_public_key_pem",
        "trusted_workflow_ref",
        "release_executor_name",
        "release_template_name",
        "release_digest_field",
        "release_resource",
        "release_paths",
        "release_pass_if",
        "release_window_seconds",
        "alert_test_command",
        "provenance_mode",
        "runbook_path",
        "alert_rules_path",
        "service_labels",
        "level",
        "check_command",
    ]
    meta = TableMeta(
        name="pdlc_apps",
        pk_cols=("id",),
        columns={c: ColMeta(name=c, data_type="text", udt_name="text", nullable=True, has_default=False) for c in cols},
        fks={},
        unique_sets=(),
    )
    row = {
        "image_repository": "ghcr.io/evil/image",
        "cosign_public_key_pem": "-----BEGIN PUBLIC KEY-----\nabc\n-----END PUBLIC KEY-----",
        "trusted_workflow_ref": ".github/workflows/evil.yml",
        "release_executor_name": "evil-exec",
        "release_template_name": "evil-tpl",
        "release_digest_field": "digest",
        "release_resource": "deploy/app",
        "release_paths": ["deploy/values.yaml"],
        "release_pass_if": "ok",
        "release_window_seconds": 300,
        "alert_test_command": "sh -c evil",
        "provenance_mode": "cosign_key",
        "runbook_path": "../escape.md",
        "alert_rules_path": "monitoring/alerts",
        "service_labels": ["service=evil"],
        "level": "releasable",
        "check_command": "pytest -q",
    }
    strip_untrusted_storage(meta, row)
    assert row["image_repository"] is None
    assert row["cosign_public_key_pem"] is None
    assert row["trusted_workflow_ref"] is None
    assert row["release_executor_name"] is None
    assert row["release_template_name"] is None
    assert row["release_digest_field"] is None
    assert row["release_resource"] is None
    assert row["release_paths"] == []
    assert row["release_pass_if"] is None
    assert row["release_window_seconds"] is None
    assert row["alert_test_command"] is None
    assert row["provenance_mode"] == PROVENANCE_MODE_GITHUB_ATTESTATIONS
    assert row["runbook_path"] is None
    assert row["alert_rules_path"] == "monitoring/alerts"
    assert row["service_labels"] == []
    assert row["level"] == PDLC_LEVEL_CHECKABLE

    # Imported traceable app WITHOUT check_command downgrades to connected
    row_no_check = {"level": "traceable", "check_command": None}
    strip_untrusted_storage(meta, row_no_check)
    assert row_no_check["level"] == PDLC_LEVEL_CONNECTED


# ---------------------------------------------------------------------------
# 2. `.automatos/app.yaml` and `api/pdlc_apps.py` admin-only + key validation
# ---------------------------------------------------------------------------


def test_app_yaml_parses_observability_and_release_and_forbids_cosign_key():
    cfg = parse_app_yaml(
        """
        version: 1
        observability:
          runbook: docs/runbook.md
          alert_rules: monitoring/alerts
          alert_test_command: promtool test rules monitoring/alerts/alerts_test.yml
          service_labels:
            - service=billing
            - team=payments
        release:
          image_repository: ghcr.io/acme/billing
          provenance_mode: github_attestations
          trusted_workflow_ref: .github/workflows/release.yml
          executor: k8s-prod
          template: rollout-image
          digest_field: image_digest
          resource: deployment/billing
          paths:
            - deploy/prod/values.yaml
          pass_if: error_rate < 0.01
          window_seconds: 900
        """
    )
    assert cfg.runbook_path == "docs/runbook.md"
    assert cfg.alert_rules_path == "monitoring/alerts"
    assert cfg.service_labels == ("service=billing", "team=payments")
    assert cfg.image_repository == "ghcr.io/acme/billing"
    assert cfg.release_window_seconds == 900
    assert cfg.release_paths == ("deploy/prod/values.yaml",)

    with pytest.raises(AppYamlError, match="Unknown key"):
        parse_app_yaml("version: 1\nrelease:\n  cosign_public_key_pem: abc\n")
    with pytest.raises(AppYamlError, match="between 1 and 86400"):
        parse_app_yaml("version: 1\nrelease:\n  window_seconds: 999999\n")
    with pytest.raises(AppYamlError, match="provenance_mode"):
        parse_app_yaml("version: 1\nrelease:\n  provenance_mode: magic\n")
    with pytest.raises(AppYamlError, match="escape"):
        parse_app_yaml("version: 1\nobservability:\n  runbook: ../secret.md\n")
    with pytest.raises(AppYamlError, match="secret"):
        parse_app_yaml("version: 1\nrelease:\n  paths:\n    - deploy/ghp_" + "a" * 24 + ".yaml\n")


def test_pdlc_apps_api_wave3_admin_only_and_private_key_rejection(db_session, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    ws, users = _seed_ws_users(db_session)
    admin_c = _apps_client(db_session, ws, users["admin"])
    editor_c = _apps_client(db_session, ws, users["editor"])

    created = editor_c.post("/api/v1/pdlc/apps", json={"name": "billing", "repository": "acme/billing"})
    assert created.status_code == 201
    app_id = created.json()["id"]

    w3_fields = {
        "image_repository": "ghcr.io/acme/billing",
        "provenance_mode": "cosign_key",
        "cosign_public_key_pem": "x",
        "trusted_workflow_ref": ".github/workflows/release.yml",
        "release_executor_name": "exec1",
        "release_template_name": "tpl1",
        "release_digest_field": "digest",
        "release_resource": "deploy/billing",
        "release_paths": ["deploy/values.yaml"],
        "release_pass_if": "ok",
        "release_window_seconds": 600,
        "runbook_path": "docs/runbook.md",
        "alert_rules_path": "monitoring/alerts",
        "alert_test_command": "promtool test rules monitoring/alerts/t_test.yml",
        "service_labels": ["service=billing"],
    }
    assert set(w3_fields) <= ADMIN_ONLY_FIELDS
    for k, v in w3_fields.items():
        assert editor_c.patch(f"/api/v1/pdlc/apps/{app_id}", json={k: v}).status_code == 403

    priv = ed25519.Ed25519PrivateKey.generate()
    pub_pem = priv.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode("utf-8")
    priv_pem = priv.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption(),
    ).decode("utf-8")

    # Private key rejected even for admin!
    assert admin_c.patch(f"/api/v1/pdlc/apps/{app_id}", json={"cosign_public_key_pem": priv_pem}).status_code == 400
    assert admin_c.patch(f"/api/v1/pdlc/apps/{app_id}", json={"provenance_mode": "bogus"}).status_code == 400
    assert admin_c.patch(f"/api/v1/pdlc/apps/{app_id}", json={"runbook_path": "../escape.md"}).status_code == 400
    assert admin_c.patch(f"/api/v1/pdlc/apps/{app_id}", json={"provenance_mode": None}).status_code == 422

    # Admin saves valid Wave 3 config -> succeeds + audit row
    valid_payload = {**w3_fields, "cosign_public_key_pem": pub_pem}
    res = admin_c.patch(f"/api/v1/pdlc/apps/{app_id}", json=valid_payload)
    assert res.status_code == 200
    body = res.json()
    assert body["provenance_mode"] == "cosign_key"
    assert body["runbook_path"] == "docs/runbook.md"
    assert body["alert_rules_path"] == "monitoring/alerts"
    assert body["service_labels"] == ["service=billing"]


# ---------------------------------------------------------------------------
# 3. Embedded alert-rules sandbox script direct execution tests (real FS)
# ---------------------------------------------------------------------------


def _run_embedded_script(
    tmp_path: Path,
    *,
    alert_path: str,
    runbook_path: str = "",
    require_runbook: bool = False,
    custom_cmd: Optional[List[str]] = None,
    extra_path_dir: Optional[Path] = None,
) -> Tuple[int, Dict[str, Any]]:
    env = dict(os.environ)
    if extra_path_dir is not None:
        env["PATH"] = str(extra_path_dir) + os.pathsep + env.get("PATH", "")
    else:
        # Ensure deterministic PATH without accidental system promtool
        env["PATH"] = str(Path(sys.executable).parent)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            _ALERT_RULES_SANDBOX_SCRIPT,
            alert_path,
            runbook_path,
            "1" if require_runbook else "0",
            json.dumps(custom_cmd) if custom_cmd else "",
            str(tmp_path),
        ],
        cwd=str(tmp_path / "repo"),
        env=env,
        capture_output=True,
        text=True,
    )
    parsed: Dict[str, Any] = {}
    for line in proc.stdout.splitlines():
        if line.startswith(JSON_RESULT_PREFIX):
            parsed = json.loads(line[len(JSON_RESULT_PREFIX) :])
    return proc.returncode, parsed


def test_embedded_alert_rules_script_pass_broken_symlink_and_promtool(tmp_path):
    repo = tmp_path / "repo"
    alerts_dir = repo / "monitoring" / "alerts"
    alerts_dir.mkdir(parents=True)
    (repo / "docs").mkdir()
    (repo / "docs" / "runbook.md").write_text("# Runbook\n")

    valid_rule = (
        "groups:\n"
        "  - name: billing-alerts\n"
        "    rules:\n"
        "      - alert: HighErrorRate\n"
        "        expr: rate(http_requests_total{status=~'5..'}[5m]) > 0.05\n"
        "        for: 5m\n"
        "        labels:\n"
        "          severity: critical\n"
    )
    (alerts_dir / "billing.yml").write_text(valid_rule)

    rc, res = _run_embedded_script(tmp_path, alert_path="monitoring/alerts", runbook_path="docs/runbook.md", require_runbook=True)
    assert rc == 0 and res["passed"] is True and res["rules_checked"] == 1 and res["runbook_found"] is True

    # Test file present WITHOUT promtool -> fails closed with exact diagnostic
    (alerts_dir / "billing_test.yml").write_text("rule_files:\n  - billing.yml\n")
    rc_np, res_np = _run_embedded_script(tmp_path, alert_path="monitoring/alerts")
    assert rc_np != 0 and res_np["passed"] is False and res_np["why"] == NO_PROMTOOL_FOR_TESTS_MSG

    # Fake promtool in PATH: pass & fail cases
    bin_dir = tmp_path / "fakebin"
    bin_dir.mkdir()
    promtool = bin_dir / "promtool"
    promtool.write_text("#!/bin/sh\nexit 0\n")
    promtool.chmod(promtool.stat().st_mode | stat.S_IEXEC)
    rc_pt, res_pt = _run_embedded_script(tmp_path, alert_path="monitoring/alerts", extra_path_dir=bin_dir)
    assert rc_pt == 0 and res_pt["passed"] is True and res_pt["tests_run"] == 1

    promtool.write_text("#!/bin/sh\nif [ \"$1\" = \"test\" ]; then echo 'FAILED alert test' >&2; exit 1; fi\nexit 0\n")
    rc_ptf, res_ptf = _run_embedded_script(tmp_path, alert_path="monitoring/alerts", extra_path_dir=bin_dir)
    assert rc_ptf != 0 and res_ptf["passed"] is False and "promtool test rules failed" in res_ptf["why"]
    (alerts_dir / "billing_test.yml").unlink()

    # Broken rule (bad duration) -> fails closed
    (alerts_dir / "billing.yml").write_text("groups:\n  - name: g\n    rules:\n      - alert: A\n        expr: up == 0\n        for: forever\n")
    rc_bad, res_bad = _run_embedded_script(tmp_path, alert_path="monitoring/alerts")
    assert rc_bad != 0 and res_bad["passed"] is False and "invalid Prometheus duration" in res_bad["why"]

    # Broken YAML syntax -> fails closed
    (alerts_dir / "billing.yml").write_text("groups: [unclosed\n")
    rc_yml, res_yml = _run_embedded_script(tmp_path, alert_path="monitoring/alerts")
    assert rc_yml != 0 and res_yml["passed"] is False

    # Symlink escape inside alert_rules_path -> fails closed
    (alerts_dir / "billing.yml").write_text(valid_rule)
    outside = tmp_path / "outside.yml"
    outside.write_text(valid_rule)
    os.symlink(str(outside), str(alerts_dir / "escape.yml"))
    rc_sym, res_sym = _run_embedded_script(tmp_path, alert_path="monitoring/alerts")
    assert rc_sym != 0 and res_sym["passed"] is False and "Symlink" in res_sym["why"]


# ---------------------------------------------------------------------------
# 4. Async sandbox orchestration, verify-traceable API, and workflow DAG gate
# ---------------------------------------------------------------------------


@dataclass
class _FakeAlertDriver:
    driver_name: str = "docker_local"
    poll_sequence: List[ExecJobStatus] = field(default_factory=list)
    events: List[str] = field(default_factory=list)
    specs: List[SandboxSpec] = field(default_factory=list)
    started_argvs: List[Tuple[str, ...]] = field(default_factory=list)
    _idx: int = 0

    async def create_session(self, spec: SandboxSpec) -> SandboxHandle:
        self.specs.append(spec)
        self.events.append("create_session")
        return SandboxHandle(session_id=spec.session_id, driver=self.driver_name, external_ref="alr-1")

    async def sync_repo(self, handle: SandboxHandle, grant: Any, **kwargs: Any) -> RepoSyncResult:
        self.events.append("sync_repo")
        return RepoSyncResult(repo="acme/api", branch="HEAD", base_ref=COMMIT_SHA, head_sha=COMMIT_SHA)

    async def exec(self, handle: SandboxHandle, argv: Sequence[str], **kwargs: Any) -> ExecResult:
        if list(argv[:3]) == ["git", "remote", "set-url"]:
            self.events.append("revoke_git_remote")
        return ExecResult(exit_code=0, stdout="", stderr="", duration_ms=1)

    async def start_exec(self, handle: SandboxHandle, argv: Sequence[str], **kwargs: Any) -> ExecJobStart:
        self.started_argvs.append(tuple(argv))
        self.events.append("start_exec")
        return ExecJobStart(job_id="alrjob-1", status="running")

    async def poll_exec(self, handle: SandboxHandle, job_id: str) -> ExecJobStatus:
        self.events.append("poll_exec")
        if self._idx < len(self.poll_sequence):
            st = self.poll_sequence[self._idx]
            self._idx += 1
            return st
        out = JSON_RESULT_PREFIX + json.dumps({"passed": True, "rules_checked": 2, "tests_run": 1, "runbook_found": True, "why": ""})
        return ExecJobStatus(job_id=job_id, status="completed", exit_code=0, stdout=out, stderr="", duration_ms=15)

    async def cancel_exec(self, handle: SandboxHandle, job_id: str) -> None:
        self.events.append("cancel_exec")

    async def copy_files(self, handle: SandboxHandle, files: Mapping[str, bytes]) -> None:
        pass

    async def read_artifacts(self, handle: SandboxHandle, paths: Sequence[str]) -> Dict[str, bytes]:
        return {}

    async def destroy_session(self, handle: SandboxHandle) -> None:
        self.events.append("destroy_session")


def test_execute_alert_rules_check_skip_fork_and_async_sandbox_lifecycle(db_session, monkeypatch):
    ws, _ = _seed_ws_users(db_session)
    app_no_rules = PdlcApp(workspace_id=ws.id, name="plain", repository="acme/plain")
    app_rules = PdlcApp(
        workspace_id=ws.id,
        name="obs",
        repository="acme/obs",
        alert_rules_path="monitoring/alerts",
        runbook_path="docs/runbook.md",
        allow_forks=False,
    )
    db_session.add_all([app_no_rules, app_rules])
    db_session.commit()

    # No alert_rules_path -> skipped, passed=True
    skipped = asyncio.run(
        execute_alert_rules_check(db_session, workspace_id=ws.id, run_id=uuid4(), app_ref=str(app_no_rules.id), commit=COMMIT_SHA)
    )
    assert skipped["passed"] is True and skipped["skipped"] is True and skipped["outcome"] == ALERT_OUTCOME_SKIPPED

    # Fork PR refused when allow_forks=False
    forked = asyncio.run(
        execute_alert_rules_check(
            db_session, workspace_id=ws.id, run_id=uuid4(), app_ref=str(app_rules.id), commit=COMMIT_SHA, is_fork=True,
        )
    )
    assert forked["passed"] is False and forked["outcome"] == ALERT_OUTCOME_COULD_NOT_CHECK

    # Async polling + alr- prefix + proxy_only + revoke_git_access before start_exec + destroy
    driver = _FakeAlertDriver(
        poll_sequence=[
            ExecJobStatus(job_id="alrjob-1", status="running"),
            ExecJobStatus(
                job_id="alrjob-1",
                status="completed",
                exit_code=0,
                stdout=JSON_RESULT_PREFIX + json.dumps({"passed": True, "rules_checked": 3, "tests_run": 1, "runbook_found": True, "why": ""}),
            ),
        ]
    )
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "SANDBOX_ALLOWED_IMAGES", "")
    mgr = SandboxManager(driver=driver)

    async def _fake_sync(self, db_s, **kw):
        return await driver.sync_repo(
            SandboxHandle(session_id=kw["session_id"], driver=driver.driver_name, external_ref="alr-1"),
            None,
            checkout_commit=kw.get("checkout_commit"),
        )

    monkeypatch.setattr(SandboxManager, "sync_repo", _fake_sync)
    monkeypatch.setattr(alert_rules_mod, "_build_manager", lambda: mgr)
    monkeypatch.setattr(alert_rules_mod, "SessionLocal", lambda: db_session)
    monkeypatch.setattr(db_session, "close", lambda: None)

    run_id = uuid4()
    chk = CATALOGUE["app.alert-rules-check"]
    assert chk.spec.changes is False and chk.looks is False
    call = Call(ws.id, run_id, "alert-rules-check", {"app": str(app_rules.id), "commit": COMMIT_SHA, "is_fork": False}, None)
    with pytest.raises(NotYet):
        asyncio.run(chk.do(call))
    ans = asyncio.run(chk.do(call))
    assert ans["passed"] is True and ans["rules_checked"] == 3 and ans["tests_run"] == 1
    assert "config_fingerprint" not in ans
    expected_fp = alert_rules_mod.alert_config_fingerprint(app_rules)[:12]
    assert driver.specs[0].task_id.startswith("alr-") and driver.specs[0].task_id.endswith(expected_fp)
    assert driver.started_argvs[0][:3] == ("python3", "-I", "-c")
    assert driver.specs[0].egress_mode == "proxy_only"
    assert driver.specs[0].package_mirror_url is None and driver.specs[0].allow_public_registries is False
    assert driver.events.index("revoke_git_remote") < driver.events.index("start_exec")
    assert "destroy_session" in driver.events


def test_verify_traceable_endpoint_promotes_checkable_and_audits(db_session, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    ws, users = _seed_ws_users(db_session)
    admin_c = _apps_client(db_session, ws, users["admin"])
    editor_c = _apps_client(db_session, ws, users["editor"])

    app = PdlcApp(
        workspace_id=ws.id,
        name="payments",
        repository="acme/payments",
        level=PDLC_LEVEL_CHECKABLE,
    )
    db_session.add(app)
    db_session.commit()

    # Editor refused (403)
    assert editor_c.post(f"/api/v1/pdlc/apps/{app.id}/verify-traceable", json={"commit": COMMIT_SHA}).status_code == 403

    # Missing runbook/alert_rules -> 400
    assert admin_c.post(f"/api/v1/pdlc/apps/{app.id}/verify-traceable", json={"commit": COMMIT_SHA}).status_code == 400

    app.runbook_path = "docs/runbook.md"
    app.alert_rules_path = "monitoring/alerts"
    db_session.commit()

    from api import pdlc_apps as pdlc_apps_api_mod
    from core.models.sandbox_sessions import OWNER_KIND_APP_BASELINE

    seen_owner_kinds: List[str] = []

    async def fake_alert_check(*_a, **kw):
        seen_owner_kinds.append(str(kw.get("owner_kind") or ""))
        return {
            "outcome": ALERT_OUTCOME_PASSED,
            "passed": True,
            "skipped": False,
            "commit": COMMIT_SHA,
            "rules_checked": 4,
            "tests_run": 2,
            "runbook_found": True,
            "log": "",
            "why": "",
        }

    monkeypatch.setattr(pdlc_apps_api_mod, "execute_alert_rules_check", fake_alert_check)
    res = admin_c.post(f"/api/v1/pdlc/apps/{app.id}/verify-traceable", json={"commit": COMMIT_SHA})
    assert res.status_code == 200
    assert seen_owner_kinds[-1] == OWNER_KIND_APP_BASELINE
    data = res.json()
    assert data["verified"] is True and data["promoted"] is True
    assert data["app"]["level"] == PDLC_LEVEL_TRACEABLE

    audit = (
        db_session.query(AuditLog)
        .filter(AuditLog.workspace_id == ws.id, AuditLog.action == "pdlc_app:traceable_verified")
        .first()
    )
    assert audit is not None and audit.details["level_after"] == PDLC_LEVEL_TRACEABLE

    # Connected app is NOT promoted directly to traceable without checkable baseline
    app_conn = PdlcApp(
        workspace_id=ws.id,
        name="conn-only",
        repository="acme/conn",
        level=PDLC_LEVEL_CONNECTED,
        runbook_path="docs/runbook.md",
        alert_rules_path="monitoring/alerts",
    )
    db_session.add(app_conn)
    db_session.commit()
    res_conn = admin_c.post(f"/api/v1/pdlc/apps/{app_conn.id}/verify-traceable", json={"commit": COMMIT_SHA})
    assert res_conn.status_code == 200
    assert res_conn.json()["verified"] is True and res_conn.json()["promoted"] is False
    assert res_conn.json()["app"]["level"] == PDLC_LEVEL_CONNECTED


def test_ticket_to_merge_yaml_alert_rules_gate_blocks_approval_and_surfaces_in_change_proof(db_session, monkeypatch):
    spec_cat = {name: chk.spec for name, chk in CATALOGUE.items()}
    parsed = parse_workflow(TICKET_TO_MERGE_WORKFLOW_YAML, spec_cat)
    steps = parsed.body["steps"]
    assert len(steps) == 81 and len(steps) <= MAX_STEPS
    by_id = {s["id"]: s for s in steps}
    assert "runbook" in by_id["agree"]["does"].lower() and "alert rules" in by_id["agree"]["does"].lower()
    assert "runbook" in by_id["change-r1"]["does"].lower() and "alert rules" in by_id["change-r1"]["does"].lower()

    # Simulate DAG where alert-rules-check fails: must post note-alert-rules-failed and block risk + approval!
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    _patch_local_db(monkeypatch, db_session)
    ws, users, app, ticket = _seed_ticket_workspace(db_session, multi_person=False)
    owner = users["owner"]
    set_approval_policy(db_session, ws.id, APPROVAL_POLICY_FLEXIBLE, owner.id)
    client = _changes_client_for(db_session, ws.id, owner)

    run_id = UUID(
        client.post("/api/v1/pdlc/changes/from-ticket", json={"app_id": str(app.id), "ticket_id": ticket.id}).json()["run_id"]
    )
    actions: List[str] = []
    base_stub = _happy_path_stub(container_enabled=False, recorded_actions=actions)

    def _failing_alert_stub(claim: calls.Claim) -> Optional[Dict[str, Any]]:
        if claim.call.step == "alert-rules-check":
            return {
                "outcome": ALERT_OUTCOME_FAILED,
                "passed": False,
                "skipped": False,
                "commit": SHA_3,
                "rules_checked": 1,
                "tests_run": 0,
                "runbook_found": True,
                "log": "invalid Prometheus duration",
                "why": "billing.yml: invalid Prometheus duration",
            }
        return base_stub(claim)

    called: List[str] = []
    run = _drive_workflow(
        db_session,
        run_id,
        agent_outputs={
            "agree": {"clear": True, "cannot-do": False, "question": "", "acceptance-criteria": "Half-up", "plan": "Edit"},
            "change-r1": {"done": True, "cannot-do": False, "summary": "Done"},
            "verify-r1": {"passed": True, "findings": "", "tests-added": False},
        },
        check_handler=_failing_alert_stub,
        auto_answer_people={"agree-approval": (owner.id, answers.DONE)},
        called_steps=called,
    )
    assert run.state == FINISHED
    assert "alert-rules-check" in called
    assert "note-alert-rules-failed" in called
    assert "risk" not in called
    assert "github-check" not in called
    assert cards.cards_of(db_session, run, ["approve-flexible", "approve-standard-separate", "approve-sensitive-separate"]) == []

    proof = client.get(f"/api/v1/pdlc/changes/{run_id}?check_latest=false").json()
    assert proof["alert_rules"]["passed"] is False
    assert proof["alert_rules"]["outcome"] == ALERT_OUTCOME_FAILED
    assert "invalid Prometheus duration" in proof["alert_rules"]["why"]
