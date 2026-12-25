"""PRD-321 Wave 2C Pass 1 Adversarial Review regressions (CRITICAL-2/3, MAJOR-1/2/3/4, MINOR-1/2/3)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from uuid import UUID

import pytest
from sqlalchemy import text

from config import config
from core.database.database import SessionLocal
from core.models.core import BoardTask
from core.models.pdlc_approvals import APPROVAL_POLICY_FLEXIBLE, APPROVAL_POLICY_SEPARATE
from core.models.workflow_definitions import FINISHED
from services.pdlc.approvals import set_approval_policy
from services.pdlc.ticket_to_merge import (
    TicketToMergeError,
    resolve_workspace_ticket,
    start_ticket_to_merge_run,
)
from services.workflow_engine import answers, calls, cards
from tests.test_prd321_w2c_ticket_to_merge import (
    SHA_1,
    SHA_2,
    _check_ans,
    _client_for,
    _confirm_workflow,
    _drive_workflow,
    _happy_path_stub,
    _patch_local_db,
    _seed_workspace,
)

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


def test_critical2_non_admin_editor_starts_opens_draft_pr_and_reaches_approval(db_session, monkeypatch):
    """CRITICAL-2: workspace editor (non-admin) starts from-ticket, completes open-pr, and reaches Stage 5 approval."""
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    ws, users, app, ticket = _seed_workspace(db_session, multi_person=True, merge_enabled=False)
    set_approval_policy(db_session, ws.id, APPROVAL_POLICY_SEPARATE, users["admin"].id)
    _confirm_workflow(db_session, ws.id, users["admin"].id, users["carol"].id)
    _patch_local_db(monkeypatch, db_session)

    # Alice has role='editor' (NOT workspace:manage!)
    alice_c = _client_for(db_session, ws.id, users["alice"])
    resp = alice_c.post("/api/v1/pdlc/changes/from-ticket", json={"app_id": str(app.id), "ticket_id": ticket.id})
    assert resp.status_code == 201
    run_id = UUID(resp.json()["run_id"])

    actions: List[str] = []
    agent_outputs = {
        "agree": {"clear": True, "cannot-do": False, "question": "", "acceptance-criteria": "Half-up", "plan": "Edit"},
        "change-r1": {"done": True, "cannot-do": False, "summary": "Done"},
        "verify-r1": {"passed": True, "findings": "", "tests-added": False},
    }
    stub = _happy_path_stub(container_enabled=False, recorded_actions=actions)

    # First stop at agree-approval and verify MAJOR-1 surfaces pending_card in Change Proof!
    run = _drive_workflow(db_session, run_id, agent_outputs=agent_outputs, check_handler=stub)
    proof_mid = alice_c.get(f"/api/v1/pdlc/changes/{run_id}?check_latest=false").json()
    pending_agree = proof_mid["agreement"]["pending_card"]
    assert pending_agree is not None
    assert pending_agree["step"] == "agree-approval"
    assert pending_agree["yours"] is True

    answers.answer(db_session, ws.id, pending_agree["card_id"], users["alice"].id, answers.DONE, run_id=run_id)
    db_session.commit()

    run = _drive_workflow(db_session, run_id, agent_outputs=agent_outputs, check_handler=stub)
    assert "open-pr" in actions
    assert run.state == "running"
    open_approvals = [c for c in cards.cards_of(db_session, run, ["approve-standard-separate"]) if cards.is_open(c)]
    assert len(open_approvals) == 1


def test_critical3_mid_run_merge_disabled_kill_switch_blocks_mark_ready_and_merge(db_session, monkeypatch):
    """CRITICAL-3: toggling app.merge_enabled=False after start (before github-check) blocks mark-ready & merge."""
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "TICKET_APPROVE_MERGES_PR_REPOS", "acme/billing")
    ws, users, app, ticket = _seed_workspace(db_session, multi_person=False, merge_enabled=True)
    owner = users["owner"]
    set_approval_policy(db_session, ws.id, APPROVAL_POLICY_FLEXIBLE, owner.id)
    _patch_local_db(monkeypatch, db_session)

    client = _client_for(db_session, ws.id, owner)
    run_id = UUID(
        client.post("/api/v1/pdlc/changes/from-ticket", json={"app_id": str(app.id), "ticket_id": ticket.id}).json()["run_id"]
    )
    actions: List[str] = []
    agent_outputs = {
        "agree": {"clear": True, "cannot-do": False, "question": "", "acceptance-criteria": "Half-up", "plan": "Edit"},
        "change-r1": {"done": True, "cannot-do": False, "summary": "Done"},
        "verify-r1": {"passed": True, "findings": "", "tests-added": False},
    }
    stub = _happy_path_stub(container_enabled=False, recorded_actions=actions)
    run = _drive_workflow(
        db_session,
        run_id,
        agent_outputs=agent_outputs,
        check_handler=stub,
        auto_answer_people={"agree-approval": (owner.id, answers.DONE)},
    )
    assert "github-check" not in actions

    # Admin flips kill-switch OFF mid-run BEFORE final approval / github-check!
    app.merge_enabled = False
    db_session.commit()

    open_cards = [c for c in cards.cards_of(db_session, run, ["approve-flexible"]) if cards.is_open(c)]
    answers.answer(db_session, ws.id, open_cards[0].id, owner.id, answers.YES, run_id=run_id)
    db_session.commit()

    run = _drive_workflow(db_session, run_id, agent_outputs=agent_outputs, check_handler=stub)
    assert run.state == FINISHED
    assert actions == ["open-pr", "build", "github-check"]
    assert "mark-ready" not in actions and "merge" not in actions

    proof = client.get(f"/api/v1/pdlc/changes/{run_id}?check_latest=false").json()
    assert proof["merge"]["allowed"] is False
    assert proof["merge"]["merged"] is False


def test_major2_resolve_workspace_ticket_prefers_workspace_seq_over_global_id(db_session):
    """MAJOR-2 (F241): workspace_seq match takes precedence over global BoardTask.id collision."""
    ws, _, _, _ = _seed_workspace(db_session, multi_person=False)
    ticket_a = BoardTask(id=42042, workspace_id=ws.id, workspace_seq=5, title="Ticket A", status="inbox")
    ticket_b = BoardTask(id=42310, workspace_id=ws.id, workspace_seq=42042, title="Ticket B", status="inbox")
    db_session.add_all([ticket_a, ticket_b])
    db_session.commit()

    found = resolve_workspace_ticket(db_session, ws.id, 42042)
    assert found is not None
    assert found.id == ticket_b.id


def test_major3_incomplete_coder_or_missing_head_never_exits_silently(db_session, monkeypatch):
    """MAJOR-3: change-r1 done=False or head-r1.exists=False posts a ticket note instead of silent FINISHED."""
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    _patch_local_db(monkeypatch, db_session)
    ws, users, app, ticket = _seed_workspace(db_session, multi_person=False)
    owner = users["owner"]
    client = _client_for(db_session, ws.id, owner)

    # Case A: change-r1 returns done=False, cannot-do=False -> note-change-r1-incomplete
    run_a = UUID(
        client.post("/api/v1/pdlc/changes/from-ticket", json={"app_id": str(app.id), "ticket_id": ticket.id}).json()["run_id"]
    )
    called_a: List[str] = []
    res_a = _drive_workflow(
        db_session,
        run_a,
        agent_outputs={
            "agree": {"clear": True, "cannot-do": False, "question": "", "acceptance-criteria": "Done", "plan": "Plan"},
            "change-r1": {"done": False, "cannot-do": False, "summary": "Could not locate module"},
        },
        check_handler=lambda _c: None,
        auto_answer_people={"agree-approval": (owner.id, answers.DONE)},
        called_steps=called_a,
    )
    assert res_a.state == FINISHED
    assert "note-change-r1-incomplete" in called_a

    # Case B: change-r1 returns done=True, but head-r1.exists=False -> note-head-r1-missing
    run_b = UUID(
        client.post("/api/v1/pdlc/changes/from-ticket", json={"app_id": str(app.id), "ticket_id": ticket.id}).json()["run_id"]
    )
    called_b: List[str] = []

    def _missing_head(claim: calls.Claim) -> Optional[Dict[str, Any]]:
        if claim.call.step == "head-r1":
            return {"commit": "", "branch": claim.call.inputs["branch"], "exists": False}
        return None

    res_b = _drive_workflow(
        db_session,
        run_b,
        agent_outputs={
            "agree": {"clear": True, "cannot-do": False, "question": "", "acceptance-criteria": "Done", "plan": "Plan"},
            "change-r1": {"done": True, "cannot-do": False, "summary": "Forgot to push"},
        },
        check_handler=_missing_head,
        auto_answer_people={"agree-approval": (owner.id, answers.DONE)},
        called_steps=called_b,
    )
    assert res_b.state == FINISHED
    assert "note-head-r1-missing" in called_b
    assert "open-pr" not in called_b


def test_major3_fix_check_r2_incomplete_escalates_with_card(db_session, monkeypatch):
    """MAJOR-1/3: incomplete fix-check-r2 routes into escalate-checks + ask-escalate-checks escalation_card."""
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    _patch_local_db(monkeypatch, db_session)
    ws, users, app, ticket = _seed_workspace(db_session, multi_person=False)
    owner = users["owner"]
    client = _client_for(db_session, ws.id, owner)
    run_chk = UUID(
        client.post("/api/v1/pdlc/changes/from-ticket", json={"app_id": str(app.id), "ticket_id": ticket.id}).json()["run_id"]
    )

    def _chk_stub(claim: calls.Claim) -> Optional[Dict[str, Any]]:
        sid = claim.call.step
        if sid == "head-r1":
            return {"commit": SHA_1, "branch": claim.call.inputs["branch"], "exists": True}
        if sid == "open-pr":
            return {"pull": 301, "pr_url": "https://github.com/acme/billing/pull/301", "commit": SHA_1, "branch": claim.call.inputs["head"], "node_id": "PR_301", "draft": True}
        if sid == "check-r1":
            return _check_ans(False, commit=SHA_1, failed="test_x")
        return None

    called_chk: List[str] = []
    _drive_workflow(
        db_session,
        run_chk,
        agent_outputs={
            "agree": {"clear": True, "cannot-do": False, "question": "", "acceptance-criteria": "A", "plan": "P"},
            "change-r1": {"done": True, "cannot-do": False, "summary": "R1"},
            "fix-check-r2": {"done": False, "cannot-do": False, "summary": "No commit pushed"},
        },
        check_handler=_chk_stub,
        auto_answer_people={"agree-approval": (owner.id, answers.DONE)},
        called_steps=called_chk,
    )
    assert "escalate-checks" in called_chk
    proof_chk = client.get(f"/api/v1/pdlc/changes/{run_chk}?check_latest=false").json()
    assert proof_chk["rounds"]["escalated"] is True
    assert proof_chk["rounds"]["escalation_card"]["step"] == "ask-escalate-checks"


def test_major4_review_rv2_check_failure_escalates_and_surfaces_fix_check_failed(db_session, monkeypatch):
    """MAJOR-1/4: review round 2 fix-check failure escalates with card and surfaces fix_check_passed=False."""
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    _patch_local_db(monkeypatch, db_session)
    ws, users, app, ticket = _seed_workspace(db_session, multi_person=False)
    owner = users["owner"]
    client = _client_for(db_session, ws.id, owner)
    run_rv = UUID(
        client.post("/api/v1/pdlc/changes/from-ticket", json={"app_id": str(app.id), "ticket_id": ticket.id}).json()["run_id"]
    )

    def _rv_stub(claim: calls.Claim) -> Optional[Dict[str, Any]]:
        sid = claim.call.step
        if claim.check.title == "Read a branch head commit on GitHub":
            return {"commit": SHA_2 if sid == "head-rv2" else SHA_1, "branch": claim.call.inputs["branch"], "exists": True}
        if sid == "open-pr":
            return {"pull": 302, "pr_url": "https://github.com/acme/billing/pull/302", "commit": SHA_1, "branch": claim.call.inputs["head"], "node_id": "PR_302", "draft": True}
        if sid == "check-r1":
            return _check_ans(True, commit=SHA_1)
        if sid == "diff-v1":
            return {"commit": SHA_1, "files_changed": 1, "changed_files": "a.py", "diff": "+x", "truncated": False}
        if sid == "check-rv2":
            return _check_ans(False, commit=SHA_2, failed="test_regression")
        return None

    _drive_workflow(
        db_session,
        run_rv,
        agent_outputs={
            "agree": {"clear": True, "cannot-do": False, "question": "", "acceptance-criteria": "A", "plan": "P"},
            "change-r1": {"done": True, "cannot-do": False, "summary": "R1"},
            "verify-r1": {"passed": False, "findings": "Missing null guard", "tests-added": False},
            "fix-review-r2": {"done": True, "cannot-do": False, "summary": "Added guard"},
        },
        check_handler=_rv_stub,
        auto_answer_people={"agree-approval": (owner.id, answers.DONE)},
    )
    proof_rv = client.get(f"/api/v1/pdlc/changes/{run_rv}?check_latest=false").json()
    assert proof_rv["rounds"]["escalated"] is True
    assert proof_rv["rounds"]["escalation_card"]["step"] == "ask-escalate-review"
    r2 = next(r for r in proof_rv["rounds"]["review_rounds"] if r["round"] == 2)
    assert r2["fix_check_passed"] is False
    assert r2["fix_check_outcome"] == "failed"
    assert r2["state"] != "off"


def test_minor3_start_ticket_to_merge_run_enforces_workspace_match(db_session, monkeypatch):
    """MINOR-3: defense-in-depth workspace_id ownership check on app and ticket inside start_ticket_to_merge_run."""
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    ws1, users1, app1, ticket1 = _seed_workspace(db_session, multi_person=False)
    ws2, _, app2, ticket2 = _seed_workspace(db_session, multi_person=False)

    with pytest.raises(TicketToMergeError, match="app"):
        start_ticket_to_merge_run(
            db_session, ws1.id, actor_id=users1["owner"].id, created_by="owner", app=app2, ticket=ticket1,
        )
    with pytest.raises(TicketToMergeError, match="Ticket"):
        start_ticket_to_merge_run(
            db_session, ws1.id, actor_id=users1["owner"].id, created_by="owner", app=app1, ticket=ticket2,
        )
