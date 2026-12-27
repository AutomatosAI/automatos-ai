"""Track A edge-case regressions: live lock audit, legacy cards, standing rules, PDLC risk, flow comments, split warnings."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from config import config
from core.models.approval_grants import ApprovalGrant
from core.models.workflow_definitions import WorkflowDefinition, WorkflowRun, WorkflowVersion
from services.workflow_engine import answers, people, standing, views
from services.workflow_engine.format.edit import change
from services.workflow_engine.format.parse import parse
from services.workflow_engine.format.spec import CheckSpec
from services.workflow_engine.people import Members
from tests.helpers_prd320 import world  # noqa: F401

CATALOGUE = {
    "test.staging": CheckSpec(takes={"app": "text"}, gives={"ok": "yes/no"}, changes=True),
}


def test_live_lock_audit_on_already_independent_and_legacy_card(world, monkeypatch):  # noqa: F811
    """Live org_lock_enforced records True even when asker_may was False; legacy card resolves sensitivity."""
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    steps_prod = """  - id: approve-prod
    title: Production deploy
    approval:
      - from: [role:admin]
        requester_may_approve: false
  - id: merge
    title: Merge it
    after: [approve-prod]
    check: test.merge
    with: {repo: "${repo}", number: "${pull}"}
"""
    run_id = world.start(steps_prod, by="admin")
    world.go(run_id)
    card_id = world.cards(run_id, "approve-prod")[0].id

    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "ENTERPRISE_LOCK_INDEPENDENT_APPROVAL", "production_and_sensitive")
    world.answer(run_id, "approve-prod", "admin2")
    with world.sessions() as db:
        granted = db.get(ApprovalGrant, card_id)
        assert granted.details["org_lock_enforced"] is True

    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    steps_legacy = """  - id: approve-prod
    title: Production deploy
    approval:
      - from: [role:admin]
        requester_may_approve: true
  - id: merge
    title: Merge it
    after: [approve-prod]
    check: test.merge
    with: {repo: "${repo}", number: "${pull}"}
"""
    run_legacy = world.start(steps_legacy, by="admin")
    world.go(run_legacy)
    legacy_card_id = world.cards(run_legacy, "approve-prod")[0].id
    with world.sessions() as db:
        legacy = db.get(ApprovalGrant, legacy_card_id)
        legacy.details = {k: v for k, v in legacy.details.items() if k != "step_sensitivity"}
        db.commit()

    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "ENTERPRISE_LOCK_INDEPENDENT_APPROVAL", "production_and_sensitive")
    with pytest.raises(answers.NotYours):
        world.answer(run_legacy, "approve-prod", "admin")


def test_standing_rule_only_blocked_under_org_lock(world, monkeypatch):  # noqa: F811
    """Under org_lock=all, a standing-rule-only approval turned on by the starter cannot self-clear."""
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "ENTERPRISE_LOCK_INDEPENDENT_APPROVAL", "all")
    with world.sessions() as db:
        standing.turn_on(
            db, world.id, name="auto-merge", check="test.merge",
            only_for={"repo": ["acme/shop"]}, reason="Pre-approved",
            ends_at=datetime.now(timezone.utc) + timedelta(days=30),
            by=world.people["admin"],
        )
        db.commit()

    steps_rule = """  - id: approve-rule
    title: Rule approval
    approval: [{standing_rule: auto-merge}]
  - id: merge
    title: Merge it
    after: [approve-rule]
    check: test.merge
    with: {repo: "${repo}", number: "${pull}"}
"""
    run_self = world.start(steps_rule, by="admin")
    state_self = world.go(run_self)
    assert state_self.state == "running"
    assert standing.ASKER_LOCKED in (state_self.record["steps"]["approve-rule"].get("why") or "")

    run_other = world.start(steps_rule, by="admin2")
    assert world.go(run_other).state == "finished"


def test_pdlc_risk_sensitivity_blocks_flexible_approval_and_flow_comment(world, monkeypatch):  # noqa: F811
    """Recorded PDLC risk.is_sensitive=True enforces production_and_sensitive lock on approve-flexible; flow comment edit stays valid YAML."""
    flow_comment = (
        "name: comment-flow\ntitle: Comment Flow\nabout: ${app}\nfacts: {app: text}\n"
        "starts: {by: hand}\nsteps:\n  - id: approve\n    title: Approve\n"
        "    approval: [\n      {from: [role:admin] # Keep this comment\n      }\n    ]\n"
        "  - id: run-staging\n    title: Run\n    after: [approve]\n"
        "    check: test.staging\n    with: {app: \"${app}\"}\n"
    )
    edited = change(flow_comment, ("steps", 0, "approval", 0, "requester_may_approve"), True, checks=CATALOGUE, org_lock="off")
    assert "# Keep this comment" in edited
    assert parse(edited, CATALOGUE).body["steps"][0]["approval"][0]["requester_may_approve"] is True

    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    steps_pdlc = """  - id: approve-flexible
    title: Approve pull request
    approval:
      - from: [role:admin]
        requester_may_approve: true
  - id: merge
    title: Merge it
    after: [approve-flexible]
    check: test.merge
    with: {repo: "${repo}", number: "${pull}"}
"""
    run_id = world.start(steps_pdlc, by="admin")
    with world.sessions() as db:
        run_row = db.get(WorkflowRun, run_id)
        steps_rec = dict((run_row.record or {}).get("steps") or {})
        steps_rec["risk"] = {"state": "done", "gave": {"is_sensitive": True, "tier": "sensitive"}}
        run_row.record = {**(run_row.record or {}), "steps": steps_rec}
        db.commit()
    world.go(run_id)

    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "ENTERPRISE_LOCK_INDEPENDENT_APPROVAL", "production_and_sensitive")
    with pytest.raises(answers.NotYours):
        world.answer(run_id, "approve-flexible", "admin")
    world.answer(run_id, "approve-flexible", "admin2")
    assert world.go(run_id).state == "finished"


def test_views_separates_runs_approval_warnings(world, monkeypatch):  # noqa: F811
    """views.workflow returns separate runs_approval_warnings for runs_version when latest version awaits confirmation."""
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(
        people, "members_of", lambda _db, _wid, _u=None: Members(roles={world.people["admin"]: {"owner"}}, groups={}),
    )

    v1_yaml = (
        "name: split-warn\ntitle: Split Warn\nabout: ${repo}\nfacts: {repo: text, pull: number}\n"
        "starts: {by: hand}\nsteps:\n  - id: approve\n    title: Strict Gate\n"
        "    approval: [{from: [role:admin], requester_may_approve: false}]\n"
        "  - id: merge\n    title: Merge\n    after: [approve]\n"
        "    check: test.merge\n    with: {repo: \"${repo}\", number: \"${pull}\"}\n"
    )
    v2_yaml = v1_yaml.replace("requester_may_approve: false", "requester_may_approve: true")
    with world.sessions() as db:
        defn = WorkflowDefinition(workspace_id=world.id, name="split-warn", title="Split Warn", latest_version=2)
        db.add(defn)
        db.flush()
        now = datetime.now(timezone.utc)
        db.add(WorkflowVersion(
            definition_id=defn.id, version=1, source=v1_yaml, digest="d1",
            saved_by=world.people["admin"], saved_at=now, confirmed_at=now,
        ))
        db.add(WorkflowVersion(
            definition_id=defn.id, version=2, source=v2_yaml, digest="d2",
            saved_by=world.people["admin"], saved_at=now, confirmed_at=None,
        ))
        db.commit()
        view = views.workflow(db, world.id, defn.id, viewer=world.people["admin"])
        assert view["approval_warnings"] == []
        assert len(view["runs_approval_warnings"]) == 1
        assert "Strict Gate" in view["runs_approval_warnings"][0]
