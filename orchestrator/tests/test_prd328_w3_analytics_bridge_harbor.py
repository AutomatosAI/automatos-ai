"""PRD-328 Wave 3 tests: hardened DuckDB analytics, HARNESS/Compound bridge, Auto tools & Harbor adapter."""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from api.trajectories import router as trajectories_router
from core.auth.dependencies import RequestContext, UserContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.models.pdlc_compound import PdlcCompoundLearning
from evals.harbor_adapter import HarborAgentAdapter, HarborTaskSpec
from modules.tools.discovery.action_registry import get_action_registry
from modules.tools.discovery.handlers_trajectories import (
    trajectories_list,
    trajectory_diagnose,
    trajectory_inspect,
)
from services.mcp_server.catalogue import LISTED_BY_DEFAULT
from services.trajectories.analytics import (
    MAX_ANALYTICS_SCAN_BYTES,
    compute_workspace_trajectory_analytics,
)
from services.trajectories.harness_bridge import (
    diagnose_trajectory_record,
    extract_compound_learnings_from_trajectory,
)
from services.trajectories.repository import create_trajectory_record


def _build_sqlite_session():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    with engine.begin() as conn:
        conn.exec_driver_sql("CREATE TABLE workspaces (id CHAR(36) PRIMARY KEY, name VARCHAR(255), slug VARCHAR(255))")
        conn.exec_driver_sql("CREATE TABLE pdlc_apps (id CHAR(36) PRIMARY KEY)")
        conn.exec_driver_sql("CREATE TABLE users (id INTEGER PRIMARY KEY, clerk_user_id VARCHAR(255), email VARCHAR(255))")
        conn.exec_driver_sql(
            """
            CREATE TABLE trajectories (
                id CHAR(36) PRIMARY KEY,
                workspace_id CHAR(36) NOT NULL,
                source_kind VARCHAR(32) NOT NULL,
                source_id VARCHAR(128),
                source_runtime VARCHAR(64) NOT NULL,
                status VARCHAR(32) NOT NULL,
                title VARCHAR(255) NOT NULL,
                otel_trace_id VARCHAR(64),
                trajectory_sha256 VARCHAR(64) NOT NULL,
                storage_key VARCHAR(512),
                inline_jsonl TEXT,
                blob_digests JSON NOT NULL DEFAULT '[]',
                step_count INTEGER NOT NULL DEFAULT 0,
                action_count INTEGER NOT NULL DEFAULT 0,
                failed_action_count INTEGER NOT NULL DEFAULT 0,
                canonical_action_count INTEGER NOT NULL DEFAULT 0,
                input_tokens INTEGER NOT NULL DEFAULT 0,
                output_tokens INTEGER NOT NULL DEFAULT 0,
                estimated_cost_usd FLOAT NOT NULL DEFAULT 0.0,
                interrupted_actions JSON NOT NULL DEFAULT '[]',
                pii_redacted BOOLEAN NOT NULL DEFAULT 1,
                created_by VARCHAR(128),
                created_at DATETIME NOT NULL,
                expires_at DATETIME
            )
            """
        )
        conn.exec_driver_sql(
            """
            CREATE TABLE pdlc_compound_learnings (
                id CHAR(36) PRIMARY KEY,
                workspace_id CHAR(36) NOT NULL,
                app_id CHAR(36),
                source_run_id CHAR(36),
                fingerprint VARCHAR(64) NOT NULL,
                kind VARCHAR(32) NOT NULL,
                title VARCHAR(240) NOT NULL,
                statement TEXT NOT NULL,
                target_artifact VARCHAR(255) NOT NULL,
                provenance JSON NOT NULL DEFAULT '{}',
                evidence_summary TEXT NOT NULL,
                test_evidence_path VARCHAR(512),
                confidence FLOAT NOT NULL,
                severity VARCHAR(16) NOT NULL,
                stage_b1_decision VARCHAR(32) NOT NULL,
                stage_b2_nli JSON,
                decision VARCHAR(32) NOT NULL,
                reason_code VARCHAR(64) NOT NULL,
                explanation TEXT NOT NULL,
                conflicting_rule_ids JSON NOT NULL DEFAULT '[]',
                duplicate_of_rule_id VARCHAR(128),
                stale_paths JSON NOT NULL DEFAULT '[]',
                supersede_approval_grant_id CHAR(36),
                status VARCHAR(32) NOT NULL DEFAULT 'pending',
                proposed_pr_url VARCHAR(512),
                patch_diff_sha256 VARCHAR(64),
                academy_drill JSON,
                created_by_user_id INTEGER,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.exec_driver_sql(
            """
            CREATE TABLE audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                workspace_id CHAR(36),
                user_id INTEGER,
                actor_type VARCHAR(20) NOT NULL DEFAULT 'user',
                action VARCHAR(100) NOT NULL,
                resource_type VARCHAR(50),
                resource_id VARCHAR(255),
                resource_name VARCHAR(255),
                details JSON,
                ip_address VARCHAR(45),
                user_agent VARCHAR(500),
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                actor_erased BOOLEAN DEFAULT 0,
                content_erased BOOLEAN DEFAULT 0,
                event_id CHAR(36),
                actor_salt VARCHAR(128),
                actor_digest VARCHAR(128),
                content_salt VARCHAR(128),
                content_digest VARCHAR(128),
                key_id VARCHAR(128),
                signature VARCHAR(256),
                actor_mark VARCHAR(128),
                content_mark VARCHAR(128)
            )
            """
        )
    return sessionmaker(bind=engine)()


def _sample_atif_jsonl(
    *,
    session_id: str,
    runtime: str,
    parent_session_id: str | None = None,
    fail_shell: bool = False,
) -> str:
    now = datetime.now(timezone.utc).isoformat()
    traj_id = f"traj-{session_id}"
    meta = {"type": "meta", "meta": {"schema_version": "ATIF-v2.0", "document_type": "trajectories"}}
    sess = {"type": "session", "session_id": session_id, "session": {"start_time": now, "end_time": now}}
    traj_body = {"title": session_id, "status": "failed" if fail_shell else "completed", "agent": {"name": runtime, "version": "1.0.0"}}
    if parent_session_id:
        traj_body["parent_trajectory_id"] = f"traj-{parent_session_id}"
    traj = {"type": "trajectory", "session_id": session_id, "trajectory_id": traj_id, "trajectory": traj_body}
    step = {
        "type": "step",
        "session_id": session_id,
        "trajectory_id": traj_id,
        "step": {
            "step_id": 1,
            "source": "agent",
            "content": [{"type": "text", "text": "Executed build and read files"}],
            "actions": [
                {
                    "action_id": "a-1",
                    "type": "tool",
                    "name": "bash",
                    "errored": fail_shell,
                    "canonical": {"type": "shell_command", "shell_command": {"command": "pytest -q"}},
                    **({"error": {"code": "EXIT_1", "message": "AssertionError in test_auth.py"}} if fail_shell else {}),
                },
                {
                    "action_id": "a-2",
                    "type": "tool",
                    "name": "read_file",
                    "errored": False,
                    "canonical": {"type": "file_read", "file_read": {"path": "orchestrator/main.py"}},
                },
            ],
        },
    }
    return "\n".join(json.dumps(r) for r in (meta, sess, traj, step)) + "\n"


def _seed_two_workspaces(db):
    from sqlalchemy import text
    ws1, ws2 = uuid4(), uuid4()
    db.execute(text("INSERT INTO workspaces (id, name, slug) VALUES (:id, :n, :s)"), {"id": str(ws1), "n": "WS1", "s": f"ws1-{ws1.hex[:6]}"})
    db.execute(text("INSERT INTO workspaces (id, name, slug) VALUES (:id, :n, :s)"), {"id": str(ws2), "n": "WS2", "s": f"ws2-{ws2.hex[:6]}"})
    db.commit()
    return ws1, ws2


def test_us301_duckdb_and_python_fallback_parity_and_tenant_isolation():
    db = _build_sqlite_session()
    ws1, ws2 = _seed_two_workspaces(db)

    create_trajectory_record(
        db,
        workspace_id=ws1,
        jsonl_text=_sample_atif_jsonl(session_id="s-1", runtime="claude-code", fail_shell=True),
        source_kind="imported_cli",
        source_runtime="claude-code",
        status="interrupted",
        title="Claude Code crash",
        step_count=1,
        action_count=2,
        failed_action_count=1,
        canonical_action_count=2,
        input_tokens=1000,
        output_tokens=200,
        estimated_cost_usd=0.015,
        interrupted_actions=[{"action_id": "a-9", "name": "pytest", "kind": "shell"}],
    )
    create_trajectory_record(
        db,
        workspace_id=ws1,
        jsonl_text=_sample_atif_jsonl(session_id="s-2", runtime="automatos", parent_session_id="s-1"),
        source_kind="mission",
        source_runtime="automatos",
        status="completed",
        title="Subagent mission",
        step_count=1,
        action_count=2,
        failed_action_count=0,
        canonical_action_count=2,
        input_tokens=500,
        output_tokens=100,
        estimated_cost_usd=0.005,
    )
    # Tenant 2 record MUST NEVER bleed into Tenant 1 analytics
    create_trajectory_record(
        db,
        workspace_id=ws2,
        jsonl_text=_sample_atif_jsonl(session_id="s-other", runtime="codex", fail_shell=True),
        source_kind="imported_cli",
        source_runtime="codex",
        status="failed",
        title="Other tenant",
        step_count=1,
        action_count=2,
        failed_action_count=1,
        canonical_action_count=2,
        input_tokens=99999,
        output_tokens=99999,
        estimated_cost_usd=99.0,
    )

    duck = compute_workspace_trajectory_analytics(db, ws1, prefer_duckdb=True)
    py = compute_workspace_trajectory_analytics(db, ws1, prefer_duckdb=False)

    assert duck["engine"] == "duckdb"
    assert py["engine"] == "python_fallback"
    assert duck["summary"] == py["summary"]
    assert duck["by_runtime"] == py["by_runtime"]
    assert duck["by_canonical_action"] == py["by_canonical_action"]
    assert duck["crashed_hotspots"] == py["crashed_hotspots"]
    assert duck["token_cost_rollup"] == py["token_cost_rollup"]

    assert duck["summary"]["total_trajectories"] == 2
    assert duck["summary"]["interrupted_trajectories"] == 1
    assert duck["token_cost_rollup"]["total_input_tokens"] == 1500
    assert duck["token_cost_rollup"]["subagent_trajectories"] == 1
    assert duck["token_cost_rollup"]["parent_trajectories"] == 1
    assert all(r["source_runtime"] != "codex" for r in duck["by_runtime"])
    assert duck["crashed_hotspots"] == [{"source_runtime": "claude-code", "action_name": "pytest", "occurrences": 1}]
    shell_row = next(r for r in duck["by_canonical_action"] if r["kind"] == "shell_command")
    assert shell_row["total_calls"] == 2 and shell_row["failed_calls"] == 1 and shell_row["failure_rate"] == 0.5


def test_us302_harness_bridge_diagnoses_and_gates_into_compound_queue():
    db = _build_sqlite_session()
    ws1, _ = _seed_two_workspaces(db)

    rec = create_trajectory_record(
        db,
        workspace_id=ws1,
        jsonl_text=_sample_atif_jsonl(session_id="s-fail", runtime="antigravity-cli", fail_shell=True),
        source_kind="imported_cli",
        source_runtime="antigravity-cli",
        status="interrupted",
        title="Crashed pytest run",
        step_count=1,
        action_count=2,
        failed_action_count=1,
        canonical_action_count=2,
        interrupted_actions=[{"action_id": "a-crash", "name": "docker_build", "kind": "shell"}],
    )

    report = diagnose_trajectory_record(rec)
    assert report.failed_action_count == 1
    assert len(report.failure_clusters) == 1
    assert report.failure_clusters[0].action_name == "bash"
    assert len(report.interrupted_actions) == 1

    res = extract_compound_learnings_from_trajectory(db, ws1, rec, persist=True)
    assert len(res["proposals"]) == 2
    assert all(p["target_artifact"].startswith("workspace_memory/") for p in res["proposals"])
    assert all(p["decision"] == "ACCEPT" for p in res["proposals"])
    assert len(res["persisted_learning_ids"]) == 2

    rows = db.query(PdlcCompoundLearning).filter(PdlcCompoundLearning.workspace_id == ws1).all()
    assert len(rows) == 2
    # Idempotent re-run does not duplicate rows
    res2 = extract_compound_learnings_from_trajectory(db, ws1, rec, persist=True)
    assert len(res2["persisted_learning_ids"]) == 2
    assert db.query(PdlcCompoundLearning).filter(PdlcCompoundLearning.workspace_id == ws1).count() == 2


def test_us303_auto_tools_registered_not_default_listed_and_workspace_scoped():
    registry = get_action_registry()
    for name in ("platform_trajectories_list", "platform_trajectory_inspect", "platform_trajectory_diagnose"):
        action = registry.get(name)
        assert action is not None, name
        assert action.permission_level == "read"
        assert name not in LISTED_BY_DEFAULT

    db = _build_sqlite_session()
    ws1, ws2 = _seed_two_workspaces(db)
    rec = create_trajectory_record(
        db,
        workspace_id=ws1,
        jsonl_text=_sample_atif_jsonl(session_id="s-auto", runtime="claude-code", fail_shell=True),
        source_kind="imported_cli",
        source_runtime="claude-code",
        status="failed",
        title="Auto inspectable",
        step_count=1,
        action_count=2,
        failed_action_count=1,
        canonical_action_count=2,
    )

    listed = asyncio.run(trajectories_list(db, ws1, {}))
    assert listed["success"] is True and listed["count"] == 1

    inspected = asyncio.run(trajectory_inspect(db, ws1, {"trajectory_id": str(rec.id)}))
    assert inspected["success"] is True and len(inspected["steps"]) == 1

    # Cross-tenant isolation check
    denied = asyncio.run(trajectory_inspect(db, ws2, {"trajectory_id": str(rec.id)}))
    assert denied["success"] is False

    diag_one = asyncio.run(trajectory_diagnose(db, ws1, {"trajectory_id": str(rec.id)}))
    assert diag_one["success"] is True and diag_one["mode"] == "single"

    diag_ws = asyncio.run(trajectory_diagnose(db, ws1, {}))
    assert diag_ws["success"] is True and diag_ws["mode"] == "workspace_analytics"
    assert diag_ws["analytics"]["summary"]["total_trajectories"] == 1


def test_us305_harbor_adapter_runs_streams_redacts_and_writes_manifest(tmp_path: Path):
    spec = HarborTaskSpec.from_dict({
        "task_id": "harbor-smoke-01",
        "instruction": "Verify redaction and Harbor result manifest",
        "commands": [
            "echo token sk-or-v1-1234567890abcdef1234567890abcdef",
            "echo HARBOR_GREEN",
        ],
        "expected_substring": "HARBOR_GREEN",
    })
    out_dir = tmp_path / "trial-out"
    result = HarborAgentAdapter().run_task(spec, out_dir)

    assert result.passed is True
    assert result.reward == 1.0
    assert result.action_count == 2
    assert result.failed_action_count == 0
    assert (out_dir / "result.json").is_file()
    assert (out_dir / "trajectory.atif.jsonl").is_file()
    raw_traj = (out_dir / "trajectory.atif.jsonl").read_text(encoding="utf-8")
    assert "sk-or-v1-1234567890abcdef1234567890abcdef" not in raw_traj
    assert "ATIF-v2.0" in raw_traj


def test_wave3_rest_analytics_and_extract_learnings_routes(monkeypatch):
    db = _build_sqlite_session()
    ws1, _ = _seed_two_workspaces(db)
    rec = create_trajectory_record(
        db,
        workspace_id=ws1,
        jsonl_text=_sample_atif_jsonl(session_id="s-rest", runtime="claude-code", fail_shell=True),
        source_kind="imported_cli",
        source_runtime="claude-code",
        status="failed",
        title="REST test",
        step_count=1,
        action_count=2,
        failed_action_count=1,
        canonical_action_count=2,
    )

    monkeypatch.setattr("core.auth.workspace_permission.workspace_permission_granted", lambda *a, **kw: True)
    app = FastAPI()
    app.include_router(trajectories_router)
    ctx = RequestContext(
        workspace_id=ws1,
        user=UserContext(id="1", email="dave@example.test", system_role="super_admin"),
        auth_type="local",
    )
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    client = TestClient(app)

    r_analytics = client.get("/api/v1/trajectories/analytics")
    assert r_analytics.status_code == 200
    body = r_analytics.json()
    assert body["engine"] == "duckdb"
    assert body["summary"]["total_trajectories"] == 1

    r_extract = client.post(f"/api/v1/trajectories/{rec.id}/extract-learnings")
    assert r_extract.status_code == 200
    ebody = r_extract.json()
    assert len(ebody["persisted_learning_ids"]) == 1
    assert MAX_ANALYTICS_SCAN_BYTES == 50 * 1024 * 1024

def test_us301_duckdb_interrupt_exception_falls_back_cleanly(monkeypatch):
    import duckdb
    import services.trajectories.analytics as analytics_mod

    db = _build_sqlite_session()
    ws1, _ = _seed_two_workspaces(db)
    create_trajectory_record(
        db,
        workspace_id=ws1,
        jsonl_text=_sample_atif_jsonl(session_id="s-timeout", runtime="claude-code", fail_shell=True),
        source_kind="imported_cli",
        source_runtime="claude-code",
        status="failed",
        title="Timeout fallback test",
        step_count=1,
        action_count=2,
        failed_action_count=1,
        canonical_action_count=2,
    )

    def _boom(_paths):
        raise duckdb.InterruptException("query timed out after 5s")

    monkeypatch.setattr(analytics_mod, "_run_duckdb_staged_scan", _boom)
    res = compute_workspace_trajectory_analytics(db, ws1, prefer_duckdb=True)
    assert res["engine"] == "python_fallback"
    assert res["summary"]["total_trajectories"] == 1
    shell_row = next(r for r in res["by_canonical_action"] if r["kind"] == "shell_command")
    assert shell_row["total_calls"] == 1 and shell_row["failed_calls"] == 1
