"""PRD-328 Wave 1 tests: ATIF v2.0 wire engine, redaction airlock, normalizer, exporters & API."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.trajectories import router as trajectories_router
from core.auth.dependencies import RequestContext, UserContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.models.approval_grants import ApprovalGrant, GrantStatus
from core.models.core import LLMUsage
from core.models.orchestration import OrchestrationRun, OrchestrationTask
from core.models.workflow_definitions import WorkflowRun
from services.trajectories.atif_v2 import (
    ATIF_SCHEMA_VERSION,
    Action,
    CanonicalAction,
    Step,
    Trajectory,
    TrajectoryDocument,
    consolidate_events,
    dump_atif_jsonl,
    load_atif_jsonl,
    validate_atif_jsonl,
)
from services.trajectories.exporter import (
    export_mission_trajectory,
    export_pdlc_change_trajectory,
    export_workflow_run_trajectory,
)
from services.trajectories.normalizer import AutomatosActionNormalizer, normalize_document_actions
from services.trajectories.redaction import (
    REDACTED_EMAIL,
    REDACTED_IP,
    REDACTED_PHONE,
    redact_json_value,
    redact_jsonl_lines,
    scrub_text_bounded,
)
from services.trajectories.storage import BlobOffloadTracker, validate_sha256_urn


def _fake_secrets():
    # Dynamically built to avoid triggering static secret scanners in test fixtures
    return {
        "or_key": "sk-or-v1-" + "a1b2c3d4e5f6g7h8i9j0k1l2",
        "aws_key": "AKIA" + "IOSFODNN7EXAMPLE",
        "gh_pat": "ghp_" + "x" * 24,
        "srv_key": "ak_srv_" + "0123456789abcdef",
        "jwt": "eyJhbGciOiJIUzI1NiJ9." + "eyJzdWIiOiJ1c2VyMSJ9." + "sig1234567890abcd",
        "pem": "-----BEGIN " + "PRIVATE KEY-----\nMIIBVQIBADAN\n-----END " + "PRIVATE KEY-----",
    }


def test_redaction_catches_all_secrets_escaped_json_and_unprefixed_dict_keys():
    sec = _fake_secrets()
    # Includes JSON unicode-escaped sk- prefix (\u0073\u006b-) and unprefixed password / x-api-key
    raw_line = (
        '{"api_key":"' + sec["or_key"].replace("sk-", "\\u0073\\u006b-") + '",'
        '"password":"super-plain-password-123",'
        '"x-api-key":"raw-unprefixed-header-secret",'
        '"nested":{"aws":"' + sec["aws_key"] + '","gh":"' + sec["gh_pat"] + '",'
        '"srv":"' + sec["srv_key"] + '","jwt":"' + sec["jwt"] + '"},'
        '"email":"alice@example.com","phone":"+44 7700 900123","ip":"203.0.113.42"}'
    )
    scrubbed_lines = redact_jsonl_lines([raw_line], redact_pii=True)
    assert len(scrubbed_lines) == 1
    out = scrubbed_lines[0]
    for k, v in sec.items():
        if k != "pem":
            assert v not in out, f"Secret {k} leaked!"
    assert "super-plain-password-123" not in out
    assert "raw-unprefixed-header-secret" not in out
    assert "alice@example.com" not in out
    assert REDACTED_EMAIL in out
    assert REDACTED_PHONE in out
    assert REDACTED_IP in out

    # PEM block + 128 KiB cross-boundary secret chunk test
    big_text = ("A" * 65_519) + " " + sec["or_key"] + " " + ("B" * 1000) + "\n" + sec["pem"]
    scrubbed_big = scrub_text_bounded(big_text, redact_pii=False)
    assert sec["or_key"] not in scrubbed_big
    assert "MIIBVQIBADAN" not in scrubbed_big


def test_redaction_depth_bound_prevents_recursion_error():
    deep: dict = {"leaf": "ok"}
    for _ in range(100):
        deep = {"child": deep}
    result = redact_json_value(deep, redact_pii=True)
    assert isinstance(result, dict)
    # Walk down to verify bounded truncation instead of RecursionError
    cur = result
    depth = 0
    while isinstance(cur, dict) and "child" in cur:
        cur = cur["child"]
        depth += 1
    assert cur == "[TRUNCATED_MAX_DEPTH]"
    assert depth <= 65


def test_automatos_action_normalizer_maps_workspace_tools_and_preserves_adapter_fields():
    norm = AutomatosActionNormalizer()
    cases = [
        ("workspace_exec", {"command": "pytest -q", "cwd": "/repo", "exit_code": 0}, "shell_command"),
        ("shell_exec", {"cmd": "ls -la"}, "shell_command"),
        ("workspace_read_file", {"path": "orchestrator/main.py"}, "file_read"),
        ("workspace_write_file", {"path": "orchestrator/main.py"}, "file_write"),
        ("workspace_edit_file", {"path": "a.py", "diff": "+x"}, "file_write"),
        ("workspace_search_files", {"pattern": "NO_KEY"}, "search"),
        ("invoke_subagent", {"role": "AppSec Reviewer"}, "subagent"),
    ]
    for name, args, expected_type in cases:
        act = Action(action_id=f"a-{name}", name=name, arguments=args)
        canon = norm.normalize(act)
        assert canon is not None and canon.type == expected_type, f"Failed for {name}"

    # Verify normalize_document_actions(overwrite=False) preserves adapter-populated cwd/exit_code
    existing = CanonicalAction(
        type="shell_command",
        shell_command={"command": "pytest", "cwd": "/adapter-cwd", "exit_code": 2},
    )
    doc = TrajectoryDocument(
        session_id="s-1",
        trajectories=[
            Trajectory(
                trajectory_id="t-1",
                session_id="s-1",
                steps=[
                    Step(
                        step_id=1,
                        source="agent",
                        actions=[
                            Action(action_id="a1", name="Bash", arguments={"command": "pytest"}, canonical=existing),
                            Action(action_id="a2", name="workspace_read_file", arguments={"path": "x.py"}),
                        ],
                    )
                ],
            )
        ],
    )
    updated = normalize_document_actions(doc, norm, overwrite=False)
    assert updated == 1
    assert doc.trajectories[0].steps[0].actions[0].canonical.shell_command["cwd"] == "/adapter-cwd"
    assert doc.trajectories[0].steps[0].actions[0].canonical.shell_command["exit_code"] == 2
    assert doc.trajectories[0].steps[0].actions[1].canonical.type == "file_read"


def test_blob_offload_and_inline_fallback_and_urn_validation():
    ws_id = uuid4()
    sec = _fake_secrets()
    big_log = f"token={sec['or_key']}\n" + ("PASSED test_case\n" * 2000)

    # 1. Storage unconfigured -> inline truncation <= 16 KiB, zero secret leak
    with patch("services.trajectories.storage.storage_configured", return_value=False):
        tracker = BlobOffloadTracker(workspace_id=ws_id, redact_pii=True)
        parts, offloaded = tracker.process_text_output(big_log)
        assert offloaded is True
        assert tracker.truncated_count == 1
        assert len(parts) == 1
        assert len(parts[0].text.encode("utf-8")) <= 16 * 1024
        assert sec["or_key"] not in parts[0].text
        assert "[truncated: true]" in parts[0].text

    # 2. Storage configured -> urn:sha256 blob offload + type="document"
    mock_s3 = MagicMock()
    with (
        patch("services.trajectories.storage.storage_configured", return_value=True),
        patch("services.trajectories.storage._documents_bucket", return_value="automatos-docs"),
        patch("core.storage.ensure_bucket"),
        patch("core.storage.get_s3_client", return_value=mock_s3),
    ):
        tracker = BlobOffloadTracker(workspace_id=ws_id, redact_pii=True)
        parts, offloaded = tracker.process_text_output(big_log, filename="pytest.log")
        assert offloaded is True
        assert len(parts) == 2
        assert parts[1].type == "document"
        assert parts[1].source is not None
        assert parts[1].source.digest.startswith("urn:sha256:")
        validate_sha256_urn(parts[1].source.digest)
        uploaded_body = mock_s3.put_object.call_args.kwargs["Body"].decode("utf-8")
        assert sec["or_key"] not in uploaded_body

    # Invalid URN rejected (traversal guard)
    with pytest.raises(ValueError):
        validate_sha256_urn("sha256:../../etc/passwd")


def test_atif_v2_roundtrip_and_event_consolidation():
    events_jsonl = "\n".join([
        json.dumps({"type": "meta", "meta": {"schema_version": ATIF_SCHEMA_VERSION, "document_type": "events"}}),
        json.dumps({
            "type": "event",
            "session_id": "sess-1",
            "trajectory_id": "traj-1",
            "event": {"event_id": "e0", "timestamp": "2027-01-02T13:00:00Z", "trajectory": {"title": "Test"}},
        }),
        json.dumps({
            "type": "event",
            "session_id": "sess-1",
            "trajectory_id": "traj-1",
            "event": {
                "event_id": "e1",
                "timestamp": "2027-01-02T13:00:01Z",
                "step": {
                    "source": "agent",
                    "content": [{"action_id": "a1"}],
                    "actions": [{"action_id": "a1", "name": "workspace_exec", "arguments": {"command": "pytest"}}],
                },
            },
        }),
    ])
    assert validate_atif_jsonl(events_jsonl) == []
    doc, interrupted = consolidate_events(events_jsonl)
    assert len(interrupted) == 1
    assert interrupted[0] == {"trajectory_id": "traj-1", "action_id": "a1", "name": "workspace_exec"}
    dumped = dump_atif_jsonl(doc)
    assert validate_atif_jsonl(dumped) == []
    reloaded = load_atif_jsonl(dumped)
    assert reloaded.session_id == "sess-1"
    assert len(reloaded.trajectories[0].steps) == 1


class _FakeQuery:
    def __init__(self, rows):
        self._rows = list(rows)

    def filter(self, *args, **kwargs):
        return self

    def order_by(self, *args, **kwargs):
        return self

    def limit(self, n):
        self._rows = self._rows[:n]
        return self

    def first(self):
        return self._rows[0] if self._rows else None

    def all(self):
        return list(self._rows)


def _mock_db(model_map):
    db = MagicMock()
    db.query.side_effect = lambda model: _FakeQuery(model_map.get(model, []))
    return db


def test_export_mission_workflow_and_pdlc_change_proof_valid_atif():
    ws_id = uuid4()
    mission_id = uuid4()
    wf_id = uuid4()
    sec = _fake_secrets()
    now = datetime(2027, 1, 2, 13, 0, 0, tzinfo=timezone.utc)

    mission = SimpleNamespace(
        id=mission_id,
        workspace_id=ws_id,
        goal=f"Deploy fix for alice@example.com using {sec['or_key']}",
        state="completed",
        budget_spent={"cost": 0.0123},
        started_at=now,
        completed_at=now,
        created_at=now,
        updated_at=now,
    )
    task = SimpleNamespace(
        id=uuid4(),
        run_id=mission_id,
        sequence_number=1,
        title="Run pytest",
        task_type="workspace_exec",
        agent_role="builder",
        state="completed",
        assigned_agent_id=7,
        attempt_number=1,
        input_context={"command": "pytest -q"},
        output=f"All green; leaked={sec['aws_key']}",
        failure_reason_code=None,
        failure_detail=None,
        tokens_used=250,
        started_at=now,
        completed_at=now,
    )
    grant = SimpleNamespace(
        workspace_id=ws_id,
        subject_id=str(mission_id),
        tool_name="invoke_subagent",
        status=GrantStatus.GRANTED,
        reason="Reviewed by Dave",
        details={},
    )
    usage = SimpleNamespace(workspace_id=ws_id, execution_id=str(mission_id), input_tokens=1000, output_tokens=200, total_cost=0.015)

    db = _mock_db({
        OrchestrationRun: [mission],
        OrchestrationTask: [task],
        ApprovalGrant: [grant],
        LLMUsage: [usage],
    })
    with patch("services.trajectories.storage.storage_configured", return_value=False):
        exp = export_mission_trajectory(db, ws_id, mission_id, redact_pii=True)
    assert exp is not None
    assert validate_atif_jsonl(exp.jsonl) == []
    assert sec["or_key"] not in exp.jsonl
    assert sec["aws_key"] not in exp.jsonl
    assert "alice@example.com" not in exp.jsonl
    assert exp.canonical_action_count >= 1
    # Flat sibling subagent trajectory emitted
    doc = load_atif_jsonl(exp.jsonl)
    assert len(doc.trajectories) == 2
    assert doc.trajectories[0].final_metrics.total_input_tokens == 1000
    assert doc.trajectories[0].final_metrics.total_cost_usd == 0.015
    assert doc.trajectories[1].parent_trajectory_id == doc.trajectories[0].trajectory_id

    # Workflow + PDLC Change Proof export
    wf_run = SimpleNamespace(
        id=wf_id,
        workspace_id=ws_id,
        title="Prove PR #42",
        about="Verify tests and deploy for bob@example.com",
        state="completed",
        outcome="passed",
        started_at=now,
        ended_at=now,
        record={"steps": {"check": {"check": "workspace_exec", "state": "done", "gave": {"ok": True}}}},
    )
    wf_db = _mock_db({WorkflowRun: [wf_run], ApprovalGrant: [], LLMUsage: []})
    with patch("services.trajectories.storage.storage_configured", return_value=False):
        wf_exp = export_workflow_run_trajectory(wf_db, ws_id, wf_id, redact_pii=True)
        pdlc_exp = export_pdlc_change_trajectory(wf_db, ws_id, wf_id, redact_pii=True)
    assert wf_exp is not None and validate_atif_jsonl(wf_exp.jsonl) == []
    assert pdlc_exp is not None and validate_atif_jsonl(pdlc_exp.jsonl) == []
    assert "app.automatos.pdlc.scorecard" in pdlc_exp.jsonl
    assert "bob@example.com" not in pdlc_exp.jsonl


def test_api_routes_enforce_pii_policy_server_keys_audit_and_404():
    ws_id = uuid4()
    mission_id = uuid4()
    fake_db = MagicMock()

    def _make_app(auth_type: str, is_manager: bool, export_return):
        app = FastAPI()
        app.include_router(trajectories_router)
        ctx = RequestContext(
            workspace_id=ws_id,
            user=UserContext(id="u1", email="d@example.com", system_role="user"),
            auth_type=auth_type,
        )
        app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
        app.dependency_overrides[get_db] = lambda: fake_db
        return app, ctx, is_manager, export_return

    exported_stub = SimpleNamespace(
        jsonl='{"type":"meta","meta":{"schema_version":"ATIF-v2.0","document_type":"trajectories"}}\n',
        sha256="a" * 64,
        pii_redacted=False,
    )

    # 1. Server key requesting redact_pii=false -> 403
    app, _, _, _ = _make_app("api_key", True, exported_stub)
    with (
        patch("core.auth.workspace_permission.workspace_permission_granted", return_value=True),
        patch("api.trajectories.workspace_permission_granted", return_value=True),
    ):
        client = TestClient(app)
        resp = client.get(f"/api/missions/{mission_id}/trajectory.atif.jsonl?redact_pii=false")
        assert resp.status_code == 403

    # 2. Non-admin human requesting redact_pii=false -> 403
    app, _, _, _ = _make_app("session", False, exported_stub)
    with (
        patch("core.auth.workspace_permission.workspace_permission_granted", side_effect=lambda db, ctx, perm: perm != "workspace:manage"),
        patch("api.trajectories.workspace_permission_granted", return_value=False),
    ):
        client = TestClient(app)
        resp = client.get(f"/api/missions/{mission_id}/trajectory.atif.jsonl?redact_pii=false")
        assert resp.status_code == 403

    # 3. Admin human requesting redact_pii=false -> 200 + AuditLog written + X-ATIF-SHA256 header
    fake_db.reset_mock()
    app, _, _, _ = _make_app("session", True, exported_stub)
    with (
        patch("core.auth.workspace_permission.workspace_permission_granted", return_value=True),
        patch("api.trajectories.workspace_permission_granted", return_value=True),
        patch("api.trajectories.export_mission_trajectory", return_value=exported_stub),
        patch("api.trajectories.resolve_user_pk", return_value=42),
    ):
        client = TestClient(app)
        resp = client.get(f"/api/missions/{mission_id}/trajectory.atif.jsonl?redact_pii=false")
        assert resp.status_code == 200
        assert resp.headers["x-atif-sha256"] == "a" * 64
        assert fake_db.add.called
        audit_row = fake_db.add.call_args[0][0]
        assert audit_row.action == "trajectory.exported_unredacted_pii"
        assert audit_row.user_id == 42

    # 4. Cross-workspace / missing ID -> 404 (and NO AuditLog written!)
    fake_db.reset_mock()
    app, _, _, _ = _make_app("session", True, None)
    with (
        patch("core.auth.workspace_permission.workspace_permission_granted", return_value=True),
        patch("api.trajectories.workspace_permission_granted", return_value=True),
        patch("api.trajectories.export_mission_trajectory", return_value=None),
    ):
        client = TestClient(app)
        resp = client.get(f"/api/missions/{mission_id}/trajectory.atif.jsonl?redact_pii=false")
        assert resp.status_code == 404
        assert not fake_db.add.called
