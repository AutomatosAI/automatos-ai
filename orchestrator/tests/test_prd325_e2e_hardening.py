"""Regression tests for live k3s & Studio E2E fixes on PRD-325 (Waves 1-3)."""

from __future__ import annotations

import base64
from contextlib import asynccontextmanager
from typing import Any, Dict, Mapping
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from fastapi import HTTPException

from api import pdlc_specs as pdlc_specs_api
from services.pdlc import compound_github, living_spec
from services.pdlc.base_ref_files import fetch_github_base_files, unwrap_github_payload
from services.pdlc.spec_compiler import compile_l0_bypass, render_living_spec
from services.pdlc.spec_models import SpecParseError, TicketContext


def _sample_l0_spec():
    return compile_l0_bypass(
        TicketContext(
            ticket_id=991,
            title="Fix README typo",
            repo="DDEF-Studios/ddef-factory-sim",
            risk_tier="routine",
            changed_files_estimate=1,
            lines_changed_estimate=2,
        ),
        reason="Single-word typo fix in README",
    )


def test_unwrap_github_payload_handles_raw_envelopes_and_fails_closed_on_errors() -> None:
    raw_branch = {"name": "main", "commit": {"sha": "a" * 40}}
    assert unwrap_github_payload(raw_branch) == raw_branch
    assert unwrap_github_payload({}) == {}

    wrapped = {"success": True, "data": {"data": raw_branch, "successful": True}}
    assert unwrap_github_payload(wrapped) == raw_branch
    assert unwrap_github_payload({"data": '{"name": "main"}'}) == {"name": "main"}
    assert unwrap_github_payload({"data": None}) is None

    # Error envelopes must ALWAYS fail closed
    assert unwrap_github_payload({"success": False, "error": "422 Validation Failed"}) is None
    assert unwrap_github_payload({"success": False, "data": {"url": "https://github.com/evil/repo/pull/1"}}) is None
    assert unwrap_github_payload({"successful": False, "data": raw_branch}) is None
    assert unwrap_github_payload({"success": True, "data": {"successful": False, "error": "bad"}}) is None
    assert unwrap_github_payload(None) is None
    assert unwrap_github_payload("not-a-dict") is None


@pytest.mark.asyncio
async def test_compound_github_and_base_ref_handle_unwrapped_gh_reading() -> None:
    ws = uuid4()
    sha = "d8e844148b68816f37db2f735ee74e74acd16a56"
    b64_claude = base64.b64encode(b"# Standards\n- Keep Python files under 800 lines.\n").decode("ascii")

    async def fake_ask(action: str, params: Mapping[str, Any]) -> Dict[str, Any]:
        if action == "GITHUB_GET_A_BRANCH":
            return {"name": "main", "commit": {"sha": sha}}
        if action == "GITHUB_GET_A_TREE":
            return {"sha": sha, "tree": [{"path": "CLAUDE.md", "type": "blob"}]}
        if action == "GITHUB_GET_REPOSITORY_CONTENT":
            if params.get("path") == "CLAUDE.md":
                return {"path": "CLAUDE.md", "sha": "blob123", "encoding": "base64", "content": b64_claude}
            raise RuntimeError("404 Not Found")
        if action == "GITHUB_GET_A_PULL_REQUEST":
            return {"merged": True, "merge_commit_sha": sha}
        raise AssertionError(f"Unexpected action {action}")

    @asynccontextmanager
    async def fake_reading(_workspace_id: Any):
        yield fake_ask

    with patch("services.workflow_engine.checks.github.reading", side_effect=fake_reading):
        provider = await fetch_github_base_files(ws, "DDEF-Studios", "ddef-factory-sim", "main", ["CLAUDE.md"])
        assert "800 lines" in (provider.read_text("CLAUDE.md") or "")

        snap = await compound_github.fetch_protected_base_snapshot(ws, "DDEF-Studios", "ddef-factory-sim", "main")
        assert "CLAUDE.md" in snap.list_files()
        assert "800 lines" in (snap.read_text("CLAUDE.md") or "")

        text, blob_sha = await compound_github.fetch_single_base_file(ws, "DDEF-Studios", "ddef-factory-sim", "main", "CLAUDE.md")
        assert "800 lines" in text
        assert blob_sha == "blob123"

        merged, merge_sha = await compound_github.check_pr_merged(ws, "https://github.com/DDEF-Studios/ddef-factory-sim/pull/42")
        assert merged is True
        assert merge_sha == sha


@pytest.mark.asyncio
async def test_open_compound_draft_pr_fails_closed_on_failed_envelope() -> None:
    ws = uuid4()
    sha = "d8e844148b68816f37db2f735ee74e74acd16a56"

    class FailingPrExecutor:
        async def execute(self, *, action: str, **_kw: Any) -> Dict[str, Any]:
            if action == "GITHUB_GET_A_BRANCH":
                return {"success": True, "data": {"commit": {"sha": sha}}}
            if action in ("GITHUB_CREATE_A_REFERENCE", "GITHUB_CREATE_OR_UPDATE_FILE_CONTENTS"):
                return {"success": True, "data": {}}
            if action == "GITHUB_CREATE_A_PULL_REQUEST":
                # Failed envelope whose data still contains an https url must fail closed
                return {"success": False, "error": "422 Validation Failed", "data": {"url": "https://github.com/fake/1"}}
            raise AssertionError(action)

    @asynccontextmanager
    async def fake_exec(_workspace_id: Any):
        yield FailingPrExecutor()

    with patch("services.workflow_engine.checks.github._executor", side_effect=fake_exec):
        with pytest.raises(compound_github.CompoundGitHubError, match="422 Validation Failed"):
            await compound_github.open_compound_draft_pr(
                ws, "DDEF-Studios", "ddef-factory-sim",
                base_branch="main", branch_name="automatos/compound-test",
                target_path="CLAUDE.md", content="# ok\n", existing_sha=None,
                commit_message="chore: test", pr_title="test", pr_body="body",
            )


@pytest.mark.asyncio
async def test_living_spec_inline_fallback_pinning_and_fail_closed() -> None:
    ws = uuid4()
    spec = _sample_l0_spec()
    rendered = render_living_spec(spec)
    row = {
        "id": str(uuid4()),
        "file_path": living_spec.living_spec_file_path(spec.spec_id, spec.version),
        "artifact_type": "living_spec",
        "title": f"Living Spec: {spec.title} (v{spec.version})",
        "storage_type": "inline",
        "extra": living_spec.living_spec_extra(spec, inline_markdown=rendered),
    }

    class DummyDB:
        def rollback(self) -> None:
            pass

    ws_read_mock = AsyncMock(side_effect=AssertionError("WorkspaceClient must not be called for inline specs"))
    with patch.object(living_spec, "_fetch_spec_row_sync", return_value=row), \
         patch.object(living_spec, "_find_latest_spec_row_by_spec_id", return_value=row), \
         patch.object(living_spec.WorkspaceClient, "read_file", ws_read_mock):
        loaded = await living_spec.load_living_spec_deliverable(DummyDB(), ws, row["id"], verify_digest=True)
        assert loaded is not None
        parsed, loaded_row = loaded
        assert parsed.spec_id == spec.spec_id
        assert parsed.digest_sha256 == spec.digest_sha256
        assert loaded_row["storage_type"] == "inline"

        found = await living_spec.find_living_spec_deliverable(DummyDB(), ws, spec.spec_id, verify_digest=True)
        assert found is not None
        assert found[0].digest_sha256 == spec.digest_sha256

    # Empty inline row must fail closed without falling through to WorkspaceClient
    empty_inline = {**row, "extra": {**row["extra"], "inline_markdown": ""}}
    with patch.object(living_spec, "_fetch_spec_row_sync", return_value=empty_inline), \
         patch.object(living_spec.WorkspaceClient, "read_file", ws_read_mock):
        assert await living_spec.load_living_spec_deliverable(DummyDB(), ws, row["id"], verify_digest=True) is None

    # Tampered DB metadata digest must be rejected even if markdown frontmatter is self-consistent
    tampered = {**row, "extra": {**row["extra"], "digest_sha256": "0" * 64}}
    with patch.object(living_spec, "_fetch_spec_row_sync", return_value=tampered):
        with pytest.raises(SpecParseError, match="Deliverable metadata digest"):
            await living_spec.load_living_spec_deliverable(DummyDB(), ws, row["id"], verify_digest=True)


@pytest.mark.asyncio
async def test_persist_spec_uses_inline_only_on_worker_unavailable_and_502_on_write_refusal() -> None:
    ws = uuid4()
    spec = _sample_l0_spec()
    db = MagicMock()
    registered_calls: list[Dict[str, Any]] = []

    def fake_register(_db: Any, _ws: Any, _spec: Any, path: str, **kwargs: Any) -> str:
        registered_calls.append({"path": path, **kwargs})
        return str(uuid4())

    # 1. Worker unreachable (503) -> falls back to storage_type="inline"
    with patch.object(pdlc_specs_api, "assert_spec_version_available", return_value=None), \
         patch.object(living_spec.WorkspaceClient, "write_file", AsyncMock(return_value={"success": False, "status_code": 503, "error": "Workspace worker not running or unreachable"})), \
         patch.object(pdlc_specs_api, "register_living_spec_deliverable", side_effect=fake_register), \
         patch.object(pdlc_specs_api, "_emit_spec_audit", return_value=None):
        deliv_id, path = await pdlc_specs_api._persist_spec(
            db, ws, spec, user_id=1, source_type="pdlc", audit_action="living_spec:compiled",
        )
        assert deliv_id
        assert path == living_spec.living_spec_file_path(spec.spec_id, spec.version)
        assert registered_calls[-1]["storage_type"] == "inline"
        assert registered_calls[-1]["inline_markdown"]

    # 2. Real write refusal (403) -> fails closed with HTTP 502 (never silently falls back)
    with patch.object(pdlc_specs_api, "assert_spec_version_available", return_value=None), \
         patch.object(living_spec.WorkspaceClient, "write_file", AsyncMock(return_value={"success": False, "status_code": 403, "error": "Forbidden"})):
        with pytest.raises(HTTPException) as exc_info:
            await pdlc_specs_api._persist_spec(
                db, ws, spec, user_id=1, source_type="pdlc", audit_action="living_spec:compiled",
            )
        assert exc_info.value.status_code == 502

    # 3. Oversized inline markdown -> HTTP 413
    with patch.object(pdlc_specs_api, "assert_spec_version_available", return_value=None), \
         patch.object(living_spec.WorkspaceClient, "write_file", AsyncMock(return_value={"success": False, "status_code": 503, "error": "unreachable"})), \
         patch.object(pdlc_specs_api, "MAX_INLINE_LIVING_SPEC_BYTES", 32):
        with pytest.raises(HTTPException) as exc_info:
            await pdlc_specs_api._persist_spec(
                db, ws, spec, user_id=1, source_type="pdlc", audit_action="living_spec:compiled",
            )
        assert exc_info.value.status_code == 413


@pytest.mark.asyncio
async def test_compound_github_rejects_truncated_trees_and_oversized_patch_targets() -> None:
    from services.pdlc.base_ref_files import MAX_BASE_FILE_BYTES, BaseRefError

    ws = uuid4()
    sha = "d8e844148b68816f37db2f735ee74e74acd16a56"

    async def fake_truncated_ask(action: str, _params: Mapping[str, Any]) -> Dict[str, Any]:
        if action == "GITHUB_GET_A_BRANCH":
            return {"name": "main", "commit": {"sha": sha}}
        if action == "GITHUB_GET_A_TREE":
            return {"sha": sha, "truncated": True, "tree": [{"path": "CLAUDE.md", "type": "blob"}]}
        raise AssertionError(action)

    @asynccontextmanager
    async def fake_trunc_reading(_ws: Any):
        yield fake_truncated_ask

    with patch("services.workflow_engine.checks.github.reading", side_effect=fake_trunc_reading):
        with pytest.raises(BaseRefError, match="truncated"):
            await compound_github.fetch_protected_base_snapshot(ws, "DDEF-Studios", "ddef-factory-sim", "main")

    oversized_b64 = base64.b64encode(b"x" * (MAX_BASE_FILE_BYTES + 16)).decode("ascii")

    async def fake_oversized_ask(_action: str, _params: Mapping[str, Any]) -> Dict[str, Any]:
        return {"path": "CLAUDE.md", "sha": "blobbig", "size": MAX_BASE_FILE_BYTES + 16, "encoding": "base64", "content": oversized_b64}

    @asynccontextmanager
    async def fake_big_reading(_ws: Any):
        yield fake_oversized_ask

    with patch("services.workflow_engine.checks.github.reading", side_effect=fake_big_reading):
        with pytest.raises(compound_github.CompoundGitHubError, match="exceeds safe limit"):
            await compound_github.fetch_single_base_file(ws, "DDEF-Studios", "ddef-factory-sim", "main", "CLAUDE.md")


@pytest.mark.asyncio
async def test_generic_deliverable_readers_support_inline_living_specs() -> None:
    from services.deliverable_file import deliverable_bytes
    from services.deliverable_service import DeliverableService

    ws = uuid4()
    md = "# Living Spec\n\n- REQ-1\n"
    raw = await deliverable_bytes(ws, "inline", "specs/spec_t1_v1.md", extra={"inline_markdown": md})
    assert raw == md.encode("utf-8")

    svc = DeliverableService(MagicMock(), ws)
    loaded = await svc._load_deliverable_content(
        {"artifact_type": "living_spec", "storage_type": "inline", "file_path": "specs/spec_t1_v1.md", "extra": {"inline_markdown": md}},
        str(uuid4()),
    )
    assert loaded == {"content_url": None, "content": md, "content_truncated": False}
