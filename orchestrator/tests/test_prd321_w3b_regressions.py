"""PRD-321 Wave 3B security & contract regression tests (Neon review hardening)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from core.database.database import SessionLocal
from core.models.change_proposals import ChangeExecutor, ChangeProposal
from core.models.core import BoardTask
from core.models.pdlc_apps import PDLC_LEVEL_CHECKABLE, PDLC_LEVEL_RELEASABLE, PdlcApp
from core.models.pdlc_releases import (
    RELEASE_STATUS_PENDING,
    RELEASE_STATUS_RELEASED,
    PdlcRelease,
)
from core.models.workflow_definitions import WorkflowRun, WorkflowVersion
from services.changes import states
from services.changes.approvals import approval_id
from services.changes.executor_calls import Caller, Report, take_report
from services.pdlc.release_build import do_release_change, start_release_build_run
from services.workflow_engine.checks.base import Call, CheckFailed
from tests.test_prd321_w3b_signed_release import (
    COMMIT_A,
    DIGEST_A,
    EXECUTOR_NAME,
    IMAGE_REF_A,
    RESOURCE_NAME,
    TEMPLATE_NAME,
    _attach_verified_step,
    _make_client,
    _seed_workspace,
    _user_info,
)


def test_release_change_rejects_spoofed_version_empty_repo_and_untrusted_image_ref():
    """Finding 1: fail closed on spoofed workflow version, empty repo, empty/mismatched image_ref."""
    with SessionLocal() as db:
        ws, users, app, _ = _seed_workspace(db)
        run = start_release_build_run(
            db, ws.id, actor_id=users["owner"].id, created_by=users["owner"].clerk_user_id,
            digest=DIGEST_A, app=app, commit=COMMIT_A,
        )
        db.commit()
        run_id, ws_id, app_id = run.id, ws.id, app.id

    base_inputs = {
        "app": str(app_id),
        "commit": COMMIT_A,
        "digest": DIGEST_A,
        "image_ref": IMAGE_REF_A,
        "source_run": "none",
    }

    # 1. Empty repository on verify-build answer -> fail closed
    with SessionLocal() as db:
        run = db.query(WorkflowRun).filter(WorkflowRun.id == run_id).one()
        _attach_verified_step(db, run, verified=True, repo="")
    with pytest.raises(CheckFailed, match="repository"):
        asyncio.run(do_release_change(Call(ws_id, run_id, "release", base_inputs, None)))

    # 2. Non-empty expected image_ref when verify-build answer has empty image_ref -> fail closed
    with SessionLocal() as db:
        run = db.query(WorkflowRun).filter(WorkflowRun.id == run_id).one()
        _attach_verified_step(db, run, verified=True, image_ref="")
    with pytest.raises(CheckFailed, match="image_ref"):
        asyncio.run(do_release_change(Call(ws_id, run_id, "release", base_inputs, None)))

    # 3. image_ref with wrong registry/repo vs app.image_repository -> fail closed
    evil_ref = f"ghcr.io/evil/billing@{DIGEST_A}"
    with SessionLocal() as db:
        run = db.query(WorkflowRun).filter(WorkflowRun.id == run_id).one()
        _attach_verified_step(db, run, verified=True, image_ref=evil_ref)
    with pytest.raises(CheckFailed, match="image_repository"):
        asyncio.run(do_release_change(Call(ws_id, run_id, "release", {**base_inputs, "image_ref": evil_ref}, None)))

    # 4. Spoofed WorkflowVersion where verify-build is NOT app.verified-build -> fail closed
    spoof_yaml = """\
name: spoofed-release
title: Spoofed release
about: "Spoof ${app}"
facts:
  app: text
starts: {by: hand}
steps:
  - id: verify-build
    title: Fake verify step
    check: pdlc.approval-policy
    with: {}
"""
    with SessionLocal() as db:
        run = db.query(WorkflowRun).filter(WorkflowRun.id == run_id).one()
        _attach_verified_step(db, run, verified=True, image_ref=IMAGE_REF_A)
        saved_ver = db.get(WorkflowVersion, (run.definition_id, run.version))
        orig_source = saved_ver.source
        saved_ver.source = spoof_yaml
        db.commit()
    try:
        with pytest.raises(CheckFailed, match="app.verified-build"):
            asyncio.run(do_release_change(Call(ws_id, run_id, "release", base_inputs, None)))
    finally:
        with SessionLocal() as db:
            run = db.query(WorkflowRun).filter(WorkflowRun.id == run_id).one()
            saved_ver = db.get(WorkflowVersion, (run.definition_id, run.version))
            saved_ver.source = orig_source
            db.commit()

    with SessionLocal() as db:
        assert db.query(ChangeProposal).filter(ChangeProposal.workspace_id == ws_id).count() == 0
        assert db.query(PdlcRelease).filter(PdlcRelease.workspace_id == ws_id).count() == 0


def test_executor_liveness_paused_and_template_contract_validation():
    """Finding 4: quiet/paused Executor, path_globs, pass_if ops, max_length, and param pattern validation."""
    with SessionLocal() as db:
        ws, users, app, _ = _seed_workspace(db, app_level=PDLC_LEVEL_CHECKABLE, with_executor=True)
        ws_id, app_id, owner_info = ws.id, app.id, _user_info(users["owner"])
        db.commit()

    client = _make_client(ws_id, owner_info, role="owner")

    # 1. Quiet/stale Executor fails verify-releasable
    with SessionLocal() as db:
        ex = db.query(ChangeExecutor).filter(ChangeExecutor.workspace_id == ws_id).one()
        ex.last_seen_at = datetime.now(timezone.utc) - timedelta(hours=2)
        db.commit()
    r_quiet = client.post(f"/api/v1/pdlc/apps/{app_id}/verify-releasable")
    assert r_quiet.json()["verified"] is False
    assert any("checked in" in msg for msg in r_quiet.json()["reasons"])

    # 2. Paused Executor fails verify-releasable
    with SessionLocal() as db:
        ex = db.query(ChangeExecutor).filter(ChangeExecutor.workspace_id == ws_id).one()
        ex.last_seen_at = datetime.now(timezone.utc)
        ex.hello = {**dict(ex.hello), "paused": True}
        db.commit()
    r_paused = client.post(f"/api/v1/pdlc/apps/{app_id}/verify-releasable")
    assert r_paused.json()["verified"] is False
    assert any("paused" in msg for msg in r_paused.json()["reasons"])

    # 3. Path outside template path_globs fails verify-releasable
    with SessionLocal() as db:
        ex = db.query(ChangeExecutor).filter(ChangeExecutor.workspace_id == ws_id).one()
        ex.hello = {**dict(ex.hello), "paused": False}
        a = db.query(PdlcApp).filter(PdlcApp.id == app_id).one()
        a.release_paths = ["secrets/prod.yaml"]
        db.commit()
    r_path = client.post(f"/api/v1/pdlc/apps/{app_id}/verify-releasable")
    assert r_path.json()["verified"] is False
    assert any("path_globs" in msg for msg in r_path.json()["reasons"])

    # 4. Disallowed pass_if operator fails verify-releasable
    with SessionLocal() as db:
        a = db.query(PdlcApp).filter(PdlcApp.id == app_id).one()
        a.release_paths = ["deploy/billing.yaml"]
        a.release_pass_if = "gt 99"
        db.commit()
    r_pass = client.post(f"/api/v1/pdlc/apps/{app_id}/verify-releasable")
    assert r_pass.json()["verified"] is False
    assert any("release_pass_if" in msg for msg in r_pass.json()["reasons"])

    # 5. Template param max_length violation fails verify-releasable
    with SessionLocal() as db:
        a = db.query(PdlcApp).filter(PdlcApp.id == app_id).one()
        a.release_pass_if = "lt 1"
        ex = db.query(ChangeExecutor).filter(ChangeExecutor.workspace_id == ws_id).one()
        hello = dict(ex.hello)
        tmpl = dict(hello["templates"][0])
        tmpl["params"] = [{"name": "digest", "type": "string", "pattern": r"^sha256:[0-9a-f]{64}$", "max_length": 64}]
        hello["templates"] = [tmpl]
        ex.hello = hello
        db.commit()
    r_len = client.post(f"/api/v1/pdlc/apps/{app_id}/verify-releasable")
    assert r_len.json()["verified"] is False
    assert any("max_length" in msg for msg in r_len.json()["reasons"])

    # 6. Template param pattern mismatch fails verify-releasable
    with SessionLocal() as db:
        ex = db.query(ChangeExecutor).filter(ChangeExecutor.workspace_id == ws_id).one()
        hello = dict(ex.hello)
        tmpl = dict(hello["templates"][0])
        tmpl["params"] = [{"name": "digest", "type": "string", "pattern": r"^custom:[0-9]+$", "max_length": 256}]
        hello["templates"] = [tmpl]
        ex.hello = hello
        db.commit()
    r_pat = client.post(f"/api/v1/pdlc/apps/{app_id}/verify-releasable")
    assert r_pat.json()["verified"] is False
    assert any("pattern" in msg for msg in r_pat.json()["reasons"])


def test_get_release_routes_are_read_only_and_executor_report_syncs_on_write():
    """PRD-277: GET routes compute live state read-only without DB writes; take_report persists on write."""
    now = datetime.now(timezone.utc)
    with SessionLocal() as db:
        ws, users, app, executor = _seed_workspace(db, app_level=PDLC_LEVEL_CHECKABLE, with_executor=True)
        task = BoardTask(workspace_id=ws.id, title="Release write-sync ticket", status="inbox")
        db.add(task)
        db.flush()
        prop = ChangeProposal(
            workspace_id=ws.id,
            task_id=task.id,
            executor_id=EXECUTOR_NAME,
            state=states.VERIFIED,
            asked={"template": TEMPLATE_NAME, "resource": RESOURCE_NAME},
            history=[{"state": states.SIGNED, "at": now.isoformat(), "by": "user:1"}],
            signatures=[{"name": "Owner"}],
        )
        db.add(prop)
        db.flush()
        # Simulate stale DB status ('pending') while proposal is already 'verified'
        rel = PdlcRelease(
            workspace_id=ws.id,
            app_id=app.id,
            change_proposal_id=prop.id,
            commit_sha=COMMIT_A,
            image_digest=DIGEST_A,
            image_ref=IMAGE_REF_A,
            provenance_verified=True,
            status=RELEASE_STATUS_PENDING,
            released_by=users["owner"].id,
        )
        db.add(rel)
        db.commit()
        ws_id, app_id, rel_id, prop_id, api_key_id = ws.id, app.id, rel.id, prop.id, executor.api_key_id
        owner_info = _user_info(users["owner"])

    client = _make_client(ws_id, owner_info, role="owner")
    # GET shows live computed status ('released') WITHOUT mutating Postgres
    fetched = client.get(f"/api/v1/pdlc/releases/{rel_id}")
    assert fetched.status_code == 200
    assert fetched.json()["status"] == RELEASE_STATUS_RELEASED
    with SessionLocal() as db:
        db_rel = db.query(PdlcRelease).filter(PdlcRelease.id == rel_id).one()
        assert db_rel.status == RELEASE_STATUS_PENDING

    # Executor report write-path persists status -> 'released' and promotes app -> 'releasable'
    with SessionLocal() as db:
        prop = db.query(ChangeProposal).filter(ChangeProposal.id == prop_id).one()
        prop.state = states.APPLIED
        db.commit()
        caller = Caller(workspace_id=ws_id, executor_id=EXECUTOR_NAME, api_key_id=api_key_id)
        take_report(
            db, caller, prop_id,
            Report(grant_id=approval_id(prop_id), status=states.VERIFIED, code=None, detail=None, at=now.isoformat()),
            now=now,
        )
        db.commit()
        db_rel = db.query(PdlcRelease).filter(PdlcRelease.id == rel_id).one()
        db_app = db.query(PdlcApp).filter(PdlcApp.id == app_id).one()
        assert db_rel.status == RELEASE_STATUS_RELEASED
        assert db_rel.released_at is not None
        assert db_app.level == PDLC_LEVEL_RELEASABLE
