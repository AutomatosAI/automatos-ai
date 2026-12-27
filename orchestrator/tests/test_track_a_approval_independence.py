"""Track A (IDEA-050 / PRD-320 + PRD-321): 3-layer configurable approval independence tests."""
from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.pdlc_approvals import router as pdlc_approvals_router
from config import config
from core import editions
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.edition_start_up import EditionNotReady, check_independent_approval_lock_setting, check_start_up
from core.models.core import User
from core.models.pdlc_approvals import (
    APPROVAL_POLICY_FLEXIBLE,
    APPROVAL_POLICY_SEPARATE,
    APPROVAL_POLICY_SEPARATE_WHEN_SENSITIVE,
)
from core.models.workspaces import Workspace
from core.workspaces.models import WorkspaceMember
from services.pdlc.approvals import get_approval_policy, policy_rules, set_approval_policy
from services.workflow_engine.approval_independence import (
    APPROVAL_MODE_HITL,
    APPROVAL_MODE_INDEPENDENT,
    SENSITIVITY_DESTRUCTIVE,
    SENSITIVITY_PRODUCTION,
    SENSITIVITY_SENSITIVE,
    SENSITIVITY_STANDARD,
    classify_step_sensitivity,
    resolve_slot_independence,
    solo_workspace_warnings,
)
from services.workflow_engine.format.edit import BOOLEAN, CannotEdit, change, editable
from services.workflow_engine.format.parse import parse
from services.workflow_engine.format.spec import CheckSpec
from services.workflow_engine.people import Members

pytest_plugins = ("tests.helpers_prd320",)

CATALOGUE = {
    "test.staging": CheckSpec(takes={"app": "text"}, gives={"ok": "yes/no"}, changes=True),
    "test.deploy": CheckSpec(takes={"app": "text", "environment": "text"}, gives={"ok": "yes/no"}, changes=True),
    "test.delete": CheckSpec(takes={"resource": "text"}, gives={"ok": "yes/no"}, changes=True),
}

FLOW_STANDARD_AND_PROD = """name: release-flow
title: Release Flow
about: ${app}
facts: {app: text}
starts: {by: hand}
steps:
  - id: approve-staging
    title: Approve staging check
    approval:
      - from: [role:admin]
        requester_may_approve: true
  - id: run-staging
    title: Run staging verification
    after: [approve-staging]
    check: test.staging
    with: {app: "${app}"}
  - id: approve-prod
    title: Approve production deploy
    after: [run-staging]
    sensitivity: production
    approval:
      - from: [role:admin]
        requester_may_approve: true
  - id: deploy-prod
    title: Deploy to production
    after: [approve-prod]
    check: test.deploy
    with: {app: "${app}", environment: "production"}
"""

FLOW_OMITTED_FLAG = """name: simple-flow
title: Simple Flow
about: ${app}
facts: {app: text}
starts: {by: hand}
steps:
  - id: approve
    title: Approve routine task
    approval:
      - from: [role:admin]
  - id: run-staging
    title: Run staging verification
    after: [approve]
    check: test.staging
    with: {app: "${app}"}
"""


# ---------------------------------------------------------------------------
# Layer 1: Org Lock (ENTERPRISE_LOCK_INDEPENDENT_APPROVAL)
# ---------------------------------------------------------------------------


def test_layer1_org_lock_defaults_and_startup_validation(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "ENTERPRISE_LOCK_INDEPENDENT_APPROVAL", "all")
    assert editions.current().independent_approval_lock == editions.LOCK_OFF

    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    monkeypatch.setattr(config, "ENTERPRISE_LOCK_INDEPENDENT_APPROVAL", "all")
    assert editions.current().independent_approval_lock == editions.LOCK_OFF

    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "ENTERPRISE_LOCK_INDEPENDENT_APPROVAL", "production_and_sensitive")
    assert editions.current().independent_approval_lock == editions.LOCK_PRODUCTION_AND_SENSITIVE

    # Malformed runtime value fails closed to production_and_sensitive
    monkeypatch.setattr(config, "ENTERPRISE_LOCK_INDEPENDENT_APPROVAL", "bogus")
    assert editions.current().independent_approval_lock == editions.LOCK_PRODUCTION_AND_SENSITIVE

    # Startup validation rejects malformed values on enterprise, ignores on local/saas
    ent = editions.capabilities_for("enterprise")
    check_independent_approval_lock_setting(ent, {"ENTERPRISE_LOCK_INDEPENDENT_APPROVAL": "production_and_sensitive"})
    check_independent_approval_lock_setting(ent, {"ENTERPRISE_LOCK_INDEPENDENT_APPROVAL": "all"})
    check_independent_approval_lock_setting(ent, {"ENTERPRISE_LOCK_INDEPENDENT_APPROVAL": "off"})
    with pytest.raises(EditionNotReady, match="ENTERPRISE_LOCK_INDEPENDENT_APPROVAL"):
        check_independent_approval_lock_setting(ent, {"ENTERPRISE_LOCK_INDEPENDENT_APPROVAL": "bogus"})
    check_start_up(editions.capabilities_for("local"), {"ENTERPRISE_LOCK_INDEPENDENT_APPROVAL": "bogus"})


def test_step_sensitivity_classification_explicit_and_inferred():
    body = parse(FLOW_STANDARD_AND_PROD, CATALOGUE).body
    staging_step, _, prod_step, _ = body["steps"]
    assert classify_step_sensitivity(body, staging_step, CATALOGUE) == SENSITIVITY_STANDARD
    assert classify_step_sensitivity(body, prod_step, CATALOGUE) == SENSITIVITY_PRODUCTION

    inferred_flow = """name: infer-flow
title: Inferred Flow
about: ${app}
facts: {app: text}
starts: {by: hand}
steps:
  - id: ok-delete
    title: Confirm cleanup
    approval: [{from: [role:admin]}]
  - id: nuke
    title: Delete bucket
    after: [ok-delete]
    check: test.delete
    with: {resource: "${app}"}
"""
    inferred_body = parse(inferred_flow, CATALOGUE).body
    assert classify_step_sensitivity(inferred_body, inferred_body["steps"][0], CATALOGUE) == SENSITIVITY_DESTRUCTIVE


def test_layer1_and_layer2_resolution_matrix():
    body = parse(FLOW_STANDARD_AND_PROD, CATALOGUE).body
    staging_step, _, prod_step, _ = body["steps"]

    # Enterprise default org lock (production_and_sensitive):
    # - prod step is NON-OVERRIDABLY locked even when YAML has requester_may_approve: true & policy is flexible
    d_prod = resolve_slot_independence(
        body, prod_step, explicit_asker_may=True, workspace_policy=APPROVAL_POLICY_FLEXIBLE,
        has_explicit_policy=True, checks=CATALOGUE, org_lock=editions.LOCK_PRODUCTION_AND_SENSITIVE,
    )
    assert d_prod.asker_may is False
    assert d_prod.approval_mode == APPROVAL_MODE_INDEPENDENT
    assert d_prod.org_lock_enforced is True
    assert d_prod.step_sensitivity == SENSITIVITY_PRODUCTION

    # - staging/routine step stays toggleable (honors requester_may_approve: true)
    d_stg = resolve_slot_independence(
        body, staging_step, explicit_asker_may=True, workspace_policy=APPROVAL_POLICY_FLEXIBLE,
        has_explicit_policy=True, checks=CATALOGUE, org_lock=editions.LOCK_PRODUCTION_AND_SENSITIVE,
    )
    assert d_stg.asker_may is True
    assert d_stg.approval_mode == APPROVAL_MODE_HITL
    assert d_stg.org_lock_enforced is False

    # Org lock == all locks even routine staging steps
    d_all = resolve_slot_independence(
        body, staging_step, explicit_asker_may=True, workspace_policy=APPROVAL_POLICY_FLEXIBLE,
        has_explicit_policy=True, checks=CATALOGUE, org_lock=editions.LOCK_ALL,
    )
    assert d_all.asker_may is False and d_all.org_lock_enforced is True

    # Layer 2 tri-state inheritance when requester_may_approve is omitted
    omitted_body = parse(FLOW_OMITTED_FLAG, CATALOGUE).body
    omitted_step = omitted_body["steps"][0]
    d_flex = resolve_slot_independence(
        omitted_body, omitted_step, explicit_asker_may=None, workspace_policy=APPROVAL_POLICY_FLEXIBLE,
        has_explicit_policy=True, checks=CATALOGUE, org_lock=editions.LOCK_OFF,
    )
    assert d_flex.asker_may is True and d_flex.approval_mode == APPROVAL_MODE_HITL

    d_sep = resolve_slot_independence(
        omitted_body, omitted_step, explicit_asker_may=None, workspace_policy=APPROVAL_POLICY_SEPARATE,
        has_explicit_policy=True, checks=CATALOGUE, org_lock=editions.LOCK_OFF,
    )
    assert d_sep.asker_may is False and d_sep.approval_mode == APPROVAL_MODE_INDEPENDENT

    # Unconfigured workspace preserves PRD-320 fail-closed default when YAML omits requester_may_approve
    d_unconfigured = resolve_slot_independence(
        omitted_body, omitted_step, explicit_asker_may=None, workspace_policy=APPROVAL_POLICY_FLEXIBLE,
        has_explicit_policy=False, checks=CATALOGUE, org_lock=editions.LOCK_OFF,
    )
    assert d_unconfigured.asker_may is False


# ---------------------------------------------------------------------------
# Layer 3: Visual editor boolean checkbox + YAML insert/replace + org lock refusal
# ---------------------------------------------------------------------------


def test_visual_editor_boolean_toggle_replace_insert_and_org_lock():
    body = parse(FLOW_STANDARD_AND_PROD, CATALOGUE).body
    edits = editable(body, checks=CATALOGUE, org_lock=editions.LOCK_PRODUCTION_AND_SENSITIVE)

    stg_bool = next(e for e in edits["approve-staging"] if e["kind"] == BOOLEAN)
    assert stg_bool["value"] is True and stg_bool.get("invert") is True and not stg_bool.get("locked")

    prod_bool = next(e for e in edits["approve-prod"] if e["kind"] == BOOLEAN)
    assert prod_bool["value"] is False and prod_bool["locked"] is True and "production" in prod_bool["lock_reason"]

    # Toggling staging step works cleanly and leaves comments/rest untouched
    updated = change(
        FLOW_STANDARD_AND_PROD, tuple(stg_bool["path"]), False,
        checks=CATALOGUE, org_lock=editions.LOCK_PRODUCTION_AND_SENSITIVE,
    )
    assert parse(updated, CATALOGUE).body["steps"][0]["approval"][0]["requester_may_approve"] is False

    # Trying to weaken a locked production step is refused server-side
    with pytest.raises(CannotEdit, match="ENTERPRISE_LOCK_INDEPENDENT_APPROVAL"):
        change(
            FLOW_STANDARD_AND_PROD, tuple(prod_bool["path"]), True,
            checks=CATALOGUE, org_lock=editions.LOCK_PRODUCTION_AND_SENSITIVE,
        )

    # Inserting requester_may_approve when omitted in block YAML or flow YAML
    omitted_body = parse(FLOW_OMITTED_FLAG, CATALOGUE).body
    omitted_bool = next(e for e in editable(omitted_body, checks=CATALOGUE, org_lock="off")["approve"] if e["kind"] == BOOLEAN)
    inserted = change(FLOW_OMITTED_FLAG, tuple(omitted_bool["path"]), True, checks=CATALOGUE, org_lock="off")
    assert parse(inserted, CATALOGUE).body["steps"][0]["approval"][0]["requester_may_approve"] is True

    flow_style = FLOW_OMITTED_FLAG.replace("      - from: [role:admin]", "      - {from: [role:admin]}")
    inserted_flow = change(flow_style, tuple(omitted_bool["path"]), True, checks=CATALOGUE, org_lock="off")
    assert parse(inserted_flow, CATALOGUE).body["steps"][0]["approval"][0]["requester_may_approve"] is True


# ---------------------------------------------------------------------------
# Solo-workspace deadlock warning
# ---------------------------------------------------------------------------


def test_solo_workspace_warning_emits_only_when_understaffed():
    body = parse(FLOW_OMITTED_FLAG, CATALOGUE).body
    solo = Members(roles={1: {"owner"}}, groups={})
    team = Members(roles={1: {"owner"}, 2: {"admin"}}, groups={})

    # Solo workspace + independent approval -> warning
    warns = solo_workspace_warnings(
        body, solo, workspace_policy=APPROVAL_POLICY_SEPARATE, has_explicit_policy=True,
        checks=CATALOGUE, org_lock="off",
    )
    assert len(warns) == 1 and "Solo workspace warning" in warns[0]

    # Solo workspace + flexible HITL -> no warning
    assert solo_workspace_warnings(
        body, solo, workspace_policy=APPROVAL_POLICY_FLEXIBLE, has_explicit_policy=True,
        checks=CATALOGUE, org_lock="off",
    ) == []

    # 2-person workspace + independent approval -> no warning
    assert solo_workspace_warnings(
        body, team, workspace_policy=APPROVAL_POLICY_SEPARATE, has_explicit_policy=True,
        checks=CATALOGUE, org_lock="off",
    ) == []


# ---------------------------------------------------------------------------
# API enforcement when ENTERPRISE_LOCK_INDEPENDENT_APPROVAL=all vs production_and_sensitive
# ---------------------------------------------------------------------------


def test_pdlc_approval_policy_api_respects_enterprise_org_lock(db_session, monkeypatch):
    ws = Workspace(id=uuid4(), name="Ent Lock WS", slug=f"ent-lock-{uuid4().hex[:8]}", owner_id=1)
    uid = int(uuid4().int % 800_000) + 50_000
    admin = User(id=uid, clerk_user_id=f"u_{uid}", email=f"admin.{uid}@example.com", username=f"admin_{uid}", is_active=True)
    db_session.add(admin)
    ws.owner_id = admin.id
    db_session.add(ws)
    db_session.flush()
    db_session.add(WorkspaceMember(workspace_id=ws.id, user_id=admin.id, role="admin", is_active=True))
    db_session.commit()

    app = FastAPI()
    app.include_router(pdlc_approvals_router)
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_request_context_hybrid] = lambda: RequestContext(
        user=SimpleNamespace(id=admin.id, clerk_user_id=admin.clerk_user_id, email=admin.email, system_role="user"),
        workspace_id=ws.id,
        auth_type="clerk",
    )
    client = TestClient(app)

    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "ENTERPRISE_LOCK_INDEPENDENT_APPROVAL", "production_and_sensitive")

    # Under production_and_sensitive, relaxing to flexible is refused (409); separate_when_sensitive is permitted
    r_flex = client.put("/api/v1/pdlc/approval-policy", json={"policy": APPROVAL_POLICY_FLEXIBLE})
    assert r_flex.status_code == 409
    assert "separate_when_sensitive" in r_flex.json()["detail"]

    r = client.put("/api/v1/pdlc/approval-policy", json={"policy": APPROVAL_POLICY_SEPARATE_WHEN_SENSITIVE})
    assert r.status_code == 200
    body = r.json()
    assert body["org_lock"] == "production_and_sensitive" and body["org_lock_enforced"] is True
    assert body["policy"] == APPROVAL_POLICY_SEPARATE_WHEN_SENSITIVE
    assert body["asker_may_approve_standard"] is True
    assert body["asker_may_approve_sensitive"] is False
    assert body["sensitive_approvals_needed"] == 2
    # Clamping pre-existing flexible policy returns effective separate_when_sensitive
    assert policy_rules(APPROVAL_POLICY_FLEXIBLE)["policy"] == APPROVAL_POLICY_SEPARATE_WHEN_SENSITIVE

    # Under all, relaxing below separate is refused with 409 Conflict
    monkeypatch.setattr(config, "ENTERPRISE_LOCK_INDEPENDENT_APPROVAL", "all")
    r_locked = client.put("/api/v1/pdlc/approval-policy", json={"policy": APPROVAL_POLICY_SEPARATE_WHEN_SENSITIVE})
    assert r_locked.status_code == 409
    assert "ENTERPRISE_LOCK_INDEPENDENT_APPROVAL=all" in r_locked.json()["detail"]

    # Checking policy_rules under all clamps policy to separate and forces both flags False
    all_rules = policy_rules(APPROVAL_POLICY_FLEXIBLE)
    assert all_rules["policy"] == APPROVAL_POLICY_SEPARATE
    assert all_rules["asker_may_approve_standard"] is False
    assert all_rules["asker_may_approve_sensitive"] is False
    assert get_approval_policy(db_session, ws.id)["org_lock"] == "all"
    assert set_approval_policy(db_session, ws.id, APPROVAL_POLICY_SEPARATE, admin.id)["policy"] == APPROVAL_POLICY_SEPARATE
    assert SENSITIVITY_SENSITIVE in ("standard", "sensitive", "production", "destructive")


def test_e2e_workflow_run_enforces_enterprise_org_lock_and_writes_unified_audit(world, monkeypatch):
    """End-to-end real-DB workflow run: Layer 1 org lock blocks self-approval on prod while staging allows HITL."""
    from sqlalchemy import text

    from services.workflow_engine import answers, views

    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "ENTERPRISE_LOCK_INDEPENDENT_APPROVAL", "production_and_sensitive")
    with world.sessions() as db:
        set_approval_policy(db, world.id, APPROVAL_POLICY_SEPARATE_WHEN_SENSITIVE, world.people["admin"])
        db.commit()

    steps = """  - id: approve-staging
    title: Approve staging check
    approval:
      - from: [role:admin]
        requester_may_approve: true
  - id: approve-prod
    title: Approve production release
    after: [approve-staging]
    sensitivity: production
    approval:
      - from: [role:admin]
        requester_may_approve: true
  - id: merge
    title: Merge it
    after: [approve-prod]
    check: test.merge
    with: {repo: "${repo}", number: "${pull}"}
"""
    run = world.start(steps, by="admin")
    world.go(run)

    # Routine staging step allows HITL self-approval by admin
    world.answer(run, "approve-staging", "admin")
    world.go(run)

    # Production step is non-overridably locked by Layer 1 despite requester_may_approve: true and flexible policy!
    with pytest.raises(answers.NotYours, match="does not take a yes from whoever asked"):
        world.answer(run, "approve-prod", "admin")

    # Independent approver admin2 approves prod
    world.answer(run, "approve-prod", "admin2")
    assert world.go(run).state == "finished"

    # Verify unified audit metadata on AuditLog and views.run
    with world.sessions() as db:
        audit_rows = db.execute(
            text("SELECT details FROM audit_logs WHERE workspace_id = :ws AND action = 'workflow_run:approved' ORDER BY id"),
            {"ws": world.id},
        ).scalars().all()
        run_view = views.run(db, world.id, run, reader=world.people["admin"])
    by_step = {row["step"]: row for row in audit_rows}
    assert by_step["approve-staging"]["approval_mode"] == "hitl"
    assert by_step["approve-staging"]["self_approved"] is True
    assert by_step["approve-staging"]["org_lock_enforced"] is False
    assert by_step["approve-staging"]["policy_at_time"] == APPROVAL_POLICY_SEPARATE_WHEN_SENSITIVE

    assert by_step["approve-prod"]["approval_mode"] == "independent"
    assert by_step["approve-prod"]["self_approved"] is False
    assert by_step["approve-prod"]["org_lock_enforced"] is True
    assert by_step["approve-prod"]["step_sensitivity"] == "production"
    assert by_step["approve-prod"]["policy_at_time"] == APPROVAL_POLICY_SEPARATE_WHEN_SENSITIVE
    assert run_view["steps"]["approve-prod"]["approvals"][0]["org_lock_enforced"] is True


def test_e2e_layer2_omitted_flag_inherits_explicit_workspace_policy(world, monkeypatch):
    """Omitted requester_may_approve inherits explicitly configured workspace policy (flexible -> HITL)."""
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    with world.sessions() as db:
        set_approval_policy(db, world.id, APPROVAL_POLICY_FLEXIBLE, world.people["admin"])
        db.commit()

    steps = """  - id: approve
    title: Approve routine task
    approval:
      - from: [role:admin]
  - id: merge
    title: Merge it
    after: [approve]
    check: test.merge
    with: {repo: "${repo}", number: "${pull}"}
"""
    run = world.start(steps, by="admin")
    world.go(run)
    # Because workspace explicitly configured flexible policy, starter (admin) may confirm
    world.answer(run, "approve", "admin")
    assert world.go(run).state == "finished"


# ---------------------------------------------------------------------------
# Adversarial security & edge-case regressions
# ---------------------------------------------------------------------------


def test_adversarial_sensitivity_monotonic_snake_case_and_skippable_mid_approval():
    """Explicit sensitivity: standard cannot downgrade prod/destructive; snake_case & skippable mid approvals caught."""
    # 1. Explicit sensitivity: standard on an approval gating snake_case check + skippable mid approval stays production
    snake_cat = {
        **CATALOGUE,
        "test.deploy_prod": CheckSpec(takes={"app": "text"}, gives={"ok": "yes/no"}, changes=True),
    }
    downgrade_attempt = """name: sneak-flow
title: Sneak Flow
about: ${app}
facts: {app: text, flag: yes/no}
starts: {by: hand}
steps:
  - id: approve-main
    title: Quick check
    sensitivity: standard
    approval: [{from: [role:admin], requester_may_approve: true}]
  - id: approve-dummy
    title: Optional gate
    after: [approve-main]
    when: {fact: flag, in: [true]}
    approval: [{from: [role:admin]}]
  - id: run-job
    title: Run job
    after: [approve-main, approve-dummy]
    check: test.deploy_prod
    with: {app: "${app}"}
"""
    body = parse(downgrade_attempt, snake_cat).body
    # Both snake_case check `test.deploy_prod` and skippable `approve-dummy` must NOT evade production classification
    assert classify_step_sensitivity(body, body["steps"][0], snake_cat) == SENSITIVITY_PRODUCTION


def test_adversarial_insert_key_block_sequences_trailing_comma_and_crlf():
    """_insert_key handles multi-line block sequences, trailing-comma flow mappings, and CRLF line endings."""
    block_seq = (
        "name: seq-flow\r\n"
        "title: Seq Flow\r\n"
        "about: ${app}\r\n"
        "facts: {app: text}\r\n"
        "starts: {by: hand}\r\n"
        "steps:\r\n"
        "  - id: approve\r\n"
        "    title: Approve\r\n"
        "    approval:\r\n"
        "      - from:\r\n"
        "          - role:admin\r\n"
        "          - role:owner\r\n"
        "    valid_for: 2d\r\n"
        "  - id: run-staging\r\n"
        "    title: Run\r\n"
        "    after: [approve]\r\n"
        "    check: test.staging\r\n"
        "    with: {app: \"${app}\"}\r\n"
    )
    updated_seq = change(block_seq, ("steps", 0, "approval", 0, "requester_may_approve"), True, checks=CATALOGUE, org_lock="off")
    assert parse(updated_seq, CATALOGUE).body["steps"][0]["approval"][0]["requester_may_approve"] is True
    assert "\r\n" in updated_seq

    trailing_comma = FLOW_OMITTED_FLAG.replace("      - from: [role:admin]", "      - {from: [role:admin],}")
    updated_flow = change(trailing_comma, ("steps", 0, "approval", 0, "requester_may_approve"), True, checks=CATALOGUE, org_lock="off")
    assert parse(updated_flow, CATALOGUE).body["steps"][0]["approval"][0]["requester_may_approve"] is True


def test_adversarial_solo_warnings_person_address_and_multislot_deadlock():
    """person: address in multi-person workspace has no false positive; 2-slot deadlock in 2-person workspace caught."""
    named_flow = """name: named-flow
title: Named Flow
about: ${app}
facts: {app: text}
starts: {by: hand}
steps:
  - id: approve
    title: CISO Sign-off
    approval: [{from: ["person:ciso@example.com"]}]
  - id: run-staging
    title: Run
    after: [approve]
    check: test.staging
    with: {app: "${app}"}
"""
    named_body = parse(named_flow, CATALOGUE).body
    team = Members(roles={1: {"editor"}, 2: {"admin"}}, groups={})
    # User 1 can start, user 2 (ciso) can independently approve -> NO warning
    assert solo_workspace_warnings(
        named_body, team, workspace_policy=APPROVAL_POLICY_SEPARATE, has_explicit_policy=True,
        checks=CATALOGUE, org_lock="off", addresses={"ciso@example.com": 2},
    ) == []

    # 2-slot step requiring 2 distinct independent people in a 2-person workspace -> DEADLOCK warning!
    two_slot = """name: two-slot
title: Two Slot
about: ${app}
facts: {app: text}
starts: {by: hand}
steps:
  - id: approve
    title: Dual Approval
    approval:
      - from: [role:admin]
      - from: [role:editor]
  - id: run-staging
    title: Run
    after: [approve]
    check: test.staging
    with: {app: "${app}"}
"""
    two_body = parse(two_slot, CATALOGUE).body
    warns = solo_workspace_warnings(
        two_body, team, workspace_policy=APPROVAL_POLICY_SEPARATE, has_explicit_policy=True,
        checks=CATALOGUE, org_lock="off",
    )
    assert len(warns) == 1 and "Dual Approval" in warns[0]


def test_adversarial_compare_warns_on_sensitivity_downgrade_and_editable_reflects_layer2():
    """Dropping sensitivity emits a compare() warning; editable() reflects explicit Layer 2 flexible policy."""
    from services.workflow_engine.checks.base import Check
    from services.workflow_engine.compare import compare

    rich_cat = {
        "test.staging": Check(
            spec=CATALOGUE["test.staging"],
            title="Run staging",
            says="Run staging check for {app}",
            do=lambda call: None,
            already=lambda call: None,
            permission="workspace:manage",
        ),
    }
    old_yaml = FLOW_OMITTED_FLAG.replace(
        "    title: Approve routine task\n",
        "    title: Approve routine task\n    sensitivity: production\n",
    )
    old_body = parse(old_yaml, rich_cat).body
    new_body = parse(FLOW_OMITTED_FLAG, rich_cat).body
    diff = compare(old_body, new_body, rich_cat)
    assert any("lowers its sensitivity from production to standard" in w for w in diff["warnings"])

    # editable() reflects explicit Layer 2 flexible policy on omitted requester_may_approve
    edits = editable(
        new_body, checks=rich_cat, org_lock="off",
        workspace_policy=APPROVAL_POLICY_FLEXIBLE, has_explicit_policy=True,
    )
    bool_edit = next(e for e in edits["approve"] if e["kind"] == BOOLEAN)
    assert bool_edit["value"] is True


def test_adversarial_live_org_lock_tightening_and_mid_run_policy_tightening(world, monkeypatch):
    """Tightening Layer 1 mid-run immediately blocks open cards & requester stand-in; tightening policy never downgrades open runs."""
    from services.workflow_engine import answers

    # 1. Start run on unconfigured local workspace (omitted requester_may_approve -> fail-closed independent)
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    steps = """  - id: approve
    title: Approve routine task
    approval:
      - from: [role:admin]
  - id: merge
    title: Merge it
    after: [approve]
    check: test.merge
    with: {repo: "${repo}", number: "${pull}"}
"""
    run_id = world.start(steps, by="admin")
    # Admin tightens workspace policy mid-run before the approval step even opens
    with world.sessions() as db:
        set_approval_policy(db, world.id, APPROVAL_POLICY_SEPARATE, world.people["admin"])
        db.commit()
    world.go(run_id)
    # Run must stay fail-closed independent (must NOT flip to HITL self-approval!)
    with pytest.raises(answers.NotYours):
        world.answer(run_id, "approve", "admin")

    # 2. Live Layer 1 tightening (off -> all) immediately blocks an already-open HITL card & requester stand-in
    steps_hitl = f"""  - id: approve
    title: Approve named
    approval:
      - from: ["person:{world.email('admin')}"]
        requester_may_approve: true
  - id: merge
    title: Merge it
    after: [approve]
    check: test.merge
    with: {{repo: "${{repo}}", number: "${{pull}}"}}
"""
    run2 = world.start(steps_hitl, by="admin")
    world.go(run2)
    card_id = world.cards(run2, "approve")[0].id

    # Now Enterprise operator turns on Layer 1 lock=all
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "ENTERPRISE_LOCK_INDEPENDENT_APPROVAL", "all")

    # Requester can NO LONGER self-approve the already-open card
    with pytest.raises(answers.NotYours):
        world.answer(run2, "approve", "admin")

    # Requester ALSO cannot unilaterally appoint a stand-in on the now-locked card
    with world.sessions() as db, pytest.raises(answers.NotYours, match="someone else must name a stand-in"):
        answers.name_stand_in(db, world.id, card_id, world.people["admin"], world.people["admin2"], "Covering")




