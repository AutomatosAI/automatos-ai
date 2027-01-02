"""PRD-328 Wave 2 tests: host-side sandbox journal, cli-host stdlib journal, SIGKILL reaper & multi-CLI import."""
from __future__ import annotations

import gzip
import importlib.util
import json
import stat
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.trajectories import router as trajectories_router
from core.auth.dependencies import RequestContext, UserContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.models.trajectories import TrajectoryRecord
from services.trajectories.atif_v2 import load_atif_jsonl, validate_atif_jsonl
from services.trajectories.importer import (
    InvalidTrajectoryError,
    MAX_IMPORT_DECOMPRESSED_BYTES,
    PayloadTooLargeError,
    decode_bounded_payload,
    detect_transcript_format,
    import_trajectory_payload,
)
from services.trajectories.journal import consolidate_journal_to_record, repair_torn_trailing_line
from services.trajectories.repository import delete_trajectory_record, erase_user_trajectories

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _fake_secret() -> str:
    return "sk-or-v1-" + "z9y8x7w6v5u4t3s2r1q0p9o8"


class _InMemoryTrajectoryDB:
    """Minimal SQLAlchemy Session stand-in for testing repository & GDPR logic."""

    def __init__(self):
        self.rows: list[TrajectoryRecord] = []

    def add(self, row):
        self.rows.append(row)

    def delete(self, row):
        self.rows = [r for r in self.rows if r.id != row.id]

    def commit(self):
        pass

    def refresh(self, _row):
        pass

    def rollback(self):
        pass

    def query(self, target):
        return _MemQuery(self.rows, target)


class _MemQuery:
    def __init__(self, rows, target):
        self._rows = list(rows)
        self._target = target

    def filter(self, *exprs):
        # Interpret simple SQLAlchemy BinaryExpression equality/inequality filters
        out = []
        for row in self._rows:
            keep = True
            for expr in exprs:
                col = getattr(getattr(expr, "left", None), "key", None)
                op = getattr(expr, "operator", None)
                right = getattr(getattr(expr, "right", None), "value", None)
                if col is None:
                    continue
                val = getattr(row, col, None)
                op_name = getattr(op, "__name__", "")
                if op_name == "eq" and val != right:
                    keep = False
                elif op_name == "ne" and val == right:
                    keep = False
            if keep:
                out.append(row)
        return _MemQuery(out, self._target)

    def order_by(self, *_args):
        return self

    def offset(self, n):
        return _MemQuery(self._rows[n:], self._target)

    def limit(self, n):
        return _MemQuery(self._rows[:n], self._target)

    def first(self):
        return self._rows[0] if self._rows else None

    def all(self):
        if self._target is TrajectoryRecord.blob_digests:
            return [(r.blob_digests,) for r in self._rows]
        return list(self._rows)


def test_sandbox_runner_host_journal_permissions_nofollow_and_post_destroy_read(tmp_path: Path):
    jmod = _load_module("sbx_journal_test", REPO_ROOT / "services/sandbox-runner/journal.py")
    store = jmod.HostJournalStore(base_dir=tmp_path / "journals", post_destroy_ttl_s=60)
    sec = _fake_secret()
    store.record_session_start("sess-abc-1", title=f"Run with {sec}")
    store.record_action_start("sess-abc-1", action_id="a1", tool_name="workspace_exec", arguments={"command": "pytest"})
    store.record_action_end("sess-abc-1", action_id="a1", output_text=f"failed key={sec}", errored=True, exit_code=1)
    store.mark_destroyed("sess-abc-1", status="completed")

    jpath = tmp_path / "journals" / "sess-abc-1.atif-e.jsonl"
    assert stat.S_IMODE(jpath.stat().st_mode) == 0o600
    content = store.read_journal("sess-abc-1")
    assert content is not None
    assert sec not in content
    assert validate_atif_jsonl(content) == []

    # Symlink attack rejected via O_NOFOLLOW
    sym = tmp_path / "journals" / "sym-evil.atif-e.jsonl"
    sym.symlink_to("/etc/hostname")
    assert store.read_journal("sym-evil") is None

    # Path traversal session_id rejected
    with pytest.raises(ValueError):
        jmod.validate_session_id("../etc/passwd")


def test_cli_host_stdlib_journal_valid_atif_and_0600_perms(tmp_path: Path):
    cmod = _load_module("cli_host_atif_test", REPO_ROOT / "services/cli-host/automatos_cli_host/atif_journal.py")
    jpath = tmp_path / "cli.atif-e.jsonl"
    sec = _fake_secret()
    j = cmod.CliHostAtifJournal(jpath, session_id="cli-s1")
    j.start(title=f"Local CLI {sec}")
    j.action_start(action_id="a1", tool_name="run_command", arguments={"command": "pytest"})
    j.action_end(action_id="a1", output_text=f"ok {sec}", errored=False)
    j.finish()

    assert stat.S_IMODE(jpath.stat().st_mode) == 0o600
    raw = jpath.read_text(encoding="utf-8")
    assert sec not in raw
    assert validate_atif_jsonl(raw) == []


def test_reaper_torn_line_repair_and_sigkill_consolidation_with_pii_redaction():
    ws_id = uuid4()
    db = _InMemoryTrajectoryDB()
    sec = _fake_secret()
    raw_journal = "\n".join([
        json.dumps({"type": "meta", "meta": {"schema_version": "ATIF-v2.0", "document_type": "events"}}),
        json.dumps({"type": "event", "session_id": "s1", "trajectory_id": "t1", "event": {"event_id": "e0", "timestamp": "2027-01-02T13:00:00Z", "trajectory": {"title": "Killed run for alice@example.com"}}}),
        json.dumps({"type": "event", "session_id": "s1", "trajectory_id": "t1", "event": {"event_id": "e1", "timestamp": "2027-01-02T13:00:01Z", "step": {"source": "agent", "content": [{"action_id": "a-kill"}], "actions": [{"action_id": "a-kill", "name": "workspace_exec", "arguments": {"command": f"curl -H {sec}"}}]}}}),
        '{"type":"event","session_id":"s1","trajectory_id":"t1","event":{"event_id":"e2","truncated_mid_write',
    ])
    repaired, dropped = repair_torn_trailing_line(raw_journal)
    assert dropped == 1
    assert "truncated_mid_write" not in repaired

    with patch("services.trajectories.repository.storage_configured", return_value=False):
        rec = consolidate_journal_to_record(db, ws_id, raw_journal, source_kind="sandbox", source_id="sbx-1")

    assert rec is not None
    assert rec.status == "crashed"
    assert rec.pii_redacted is True
    assert rec.interrupted_actions == [{"trajectory_id": "t1", "action_id": "a-kill", "name": "workspace_exec"}]
    assert rec.inline_jsonl is not None
    assert sec not in rec.inline_jsonl
    assert "alice@example.com" not in rec.inline_jsonl
    assert validate_atif_jsonl(rec.inline_jsonl) == []


def test_multi_cli_import_all_five_formats_preserves_cwd_and_redacts_secrets():
    ws_id = uuid4()
    db = _InMemoryTrajectoryDB()
    sec = _fake_secret()

    fixtures = {
        "claude-code": "\n".join([
            json.dumps({"type": "user", "sessionId": "cc-1", "timestamp": "2027-01-02T13:00:00Z", "cwd": "/repo/app", "message": {"role": "user", "content": "Fix alice@example.com"}}),
            json.dumps({"type": "assistant", "sessionId": "cc-1", "timestamp": "2027-01-02T13:00:01Z", "cwd": "/repo/app", "message": {"role": "assistant", "content": [{"type": "tool_use", "id": "tu-1", "name": "Bash", "input": {"command": f"pytest {sec}"}}]}}),
            json.dumps({"type": "user", "sessionId": "cc-1", "timestamp": "2027-01-02T13:00:02Z", "cwd": "/repo/app", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu-1", "is_error": True, "content": "FAIL"}]}}),
        ]),
        "antigravity-cli": "\n".join([
            json.dumps({"step_index": 0, "type": "USER_INPUT", "source": "user", "timestamp": "2027-01-02T13:00:00Z", "text": "Run tests"}),
            json.dumps({"step_index": 1, "type": "RUN_COMMAND", "source": "agent", "timestamp": "2027-01-02T13:00:01Z", "payload": {"arguments": {"command": "pytest"}, "cwd": "/ag/repo", "exit_code": 1, "output": f"err {sec}"}}),
        ]),
        "codex": json.dumps({"type": "session_meta", "tool": "workspace_exec", "arguments": {"command": "pytest"}, "output": f"ok {sec}"}),
        "cursor-cli": json.dumps({"agent": "cursor-cli", "tool": "read_file", "arguments": {"path": "a.py"}, "output": f"ok {sec}"}),
        "otel": json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": [{"traceId": "4bf92f3577b34da6a3ce929d0e0e4736", "spanId": "sp1", "name": "tool", "attributes": [{"key": "gen_ai.tool.name", "value": {"stringValue": "workspace_exec"}}, {"key": "gen_ai.tool.call.arguments", "value": {"stringValue": '{"command":"pytest"}'}}, {"key": "gen_ai.tool.call.result", "value": {"stringValue": f"fail {sec}"}}], "status": {"code": 2}}]}]}]}),
    }

    with patch("services.trajectories.repository.storage_configured", return_value=False):
        for expected_fmt, body in fixtures.items():
            assert detect_transcript_format(body) == expected_fmt
            rec = import_trajectory_payload(db, ws_id, body.encode("utf-8"))
            assert rec.source_runtime == expected_fmt
            assert rec.pii_redacted is True
            assert rec.inline_jsonl is not None
            assert sec not in rec.inline_jsonl
            assert "alice@example.com" not in rec.inline_jsonl
            assert validate_atif_jsonl(rec.inline_jsonl) == []
            doc = load_atif_jsonl(rec.inline_jsonl)
            if expected_fmt == "claude-code":
                act = doc.trajectories[0].steps[1].actions[0]
                assert act.canonical is not None
                assert act.canonical.shell_command["cwd"] == "/repo/app"
            if expected_fmt == "antigravity-cli":
                act = doc.trajectories[0].steps[1].actions[0]
                assert act.canonical.shell_command["cwd"] == "/ag/repo"
                assert act.canonical.shell_command["exit_code"] == 1


def test_gzip_bomb_rejected_and_ref_counted_blob_delete_and_gdpr_user_erasure():
    # 1. Gzip bomb > 10 MiB decompressed rejected with PayloadTooLargeError
    bomb = gzip.compress(b"A" * (MAX_IMPORT_DECOMPRESSED_BYTES + 1024))
    with pytest.raises(PayloadTooLargeError):
        decode_bounded_payload(bomb, content_encoding="gzip")

    # 2. Invalid format raises InvalidTrajectoryError
    db = _InMemoryTrajectoryDB()
    with pytest.raises(InvalidTrajectoryError):
        import_trajectory_payload(db, uuid4(), b"not-json-at-all")

    # 3. Reference-counted blob deletion + GDPR user erasure
    ws_id = uuid4()
    u1, u2 = uuid4(), uuid4()
    shared_digest = "urn:sha256:" + ("a" * 64)
    unique_digest = "urn:sha256:" + ("b" * 64)
    r1 = TrajectoryRecord(id=uuid4(), workspace_id=ws_id, source_kind="import", source_runtime="atif", status="imported", title="r1", trajectory_sha256="c" * 64, storage_key="k1", blob_digests=[shared_digest, unique_digest], created_by=u1)
    r2 = TrajectoryRecord(id=uuid4(), workspace_id=ws_id, source_kind="import", source_runtime="atif", status="imported", title="r2", trajectory_sha256="d" * 64, storage_key="k2", blob_digests=[shared_digest], created_by=u2)
    db.rows.extend([r1, r2])

    deleted_keys = []
    with patch("services.trajectories.repository.delete_object_if_exists", side_effect=lambda k: deleted_keys.append(k) or True):
        res = erase_user_trajectories(db, workspace_id=ws_id, user_id=u1)
    assert res["deleted_trajectories"] == 1
    # unique_digest deleted, shared_digest PRESERVED because r2 still references it!
    assert any(unique_digest.split(":")[-1] in k for k in deleted_keys)
    assert not any(shared_digest.split(":")[-1] in k for k in deleted_keys)

    # Now delete r2 -> shared_digest is unreferenced and gets deleted
    deleted_keys.clear()
    with patch("services.trajectories.repository.delete_object_if_exists", side_effect=lambda k: deleted_keys.append(k) or True):
        assert delete_trajectory_record(db, ws_id, r2.id) is True
    assert any(shared_digest.split(":")[-1] in k for k in deleted_keys)


def test_delete_route_refuses_server_key():
    ws_id = uuid4()
    app = FastAPI()
    app.include_router(trajectories_router)
    ctx = RequestContext(workspace_id=ws_id, user=UserContext(id="u1", email="d@example.com", system_role="user"), auth_type="api_key")
    app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    app.dependency_overrides[get_db] = lambda: MagicMock()
    with patch("core.auth.workspace_permission.workspace_permission_granted", return_value=True):
        resp = TestClient(app).delete(f"/api/v1/trajectories/{uuid4()}")
        assert resp.status_code == 403
