"""PRD-294 US-305 (apply) — a system admin's approval makes HARNESS's draft live; a denial changes nothing.

``services.harness_prompt_change.propose`` raises one Approvals card for a stored prompt's draft. On the
card's Approve, ``platform_harness_apply`` checks the grant and the live version number (the prior value),
then makes exactly that draft live through the prompt store's Make live: the change row's action is
``harness``, its reason "Proposed by HARNESS, approved by <person>", its audit row ``prompts:harness``.

* **Deny** leaves the draft a draft and the live version live.
* **Drift.** When another version went live after the proposal, the row ends ``drifted`` and nothing goes
  live.
* **D19.** Only a system admin signed in as a person approves, denies or withdraws the card. A workspace
  owner who is not one is refused (403) on each, as is a key, whatever its role; other cards keep their rule.
* **D12.** The kind is proposed and applied only in the install's default workspace, in ``propose`` mode,
  with HARNESS_SELF_MANAGEMENT_ENABLED on.

Routes through the real ``api/approval_grants.py`` router on Postgres; the session joins the test's
transaction by SAVEPOINT, so the routes' and the store's commits never outlive the test. The rate limiter,
the approval routes' audit and chat notes and the approval_pending notice are stubbed.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text

from core.auth import workspace_admin as admin
from core.auth.dependencies import RequestContext, UserContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from services import harness_changes as hc
from services import harness_grants
from services import harness_prompt_change as hpcx
from tests import helpers_harness_diagnose as hdx
from tests import helpers_harness_grants as hgx
from tests.helpers_prd294_prompts import (  # noqa: F401 - db_session is a fixture used by name
    SLUG, audit_rows, changes, clerk_ctx, db_session, filled, person, settle, stored_prompt, versions,
)

GRANTS = "/api/v1/approval-grants"
RUN = 41
LIVE, DRAFT, OTHER_DRAFT = 1, 2, 3
APPROVER_NAME = "System Admin"
PROPOSE = '{"orchestrator": {"harness": {"mode": "propose"}}}'
REPORT_ONLY = '{"orchestrator": {"harness": {"mode": "report_only"}}}'
DIAGNOSIS = {"window": "2026-W49"}
LEDGER = text("SELECT * FROM harness_task_ledger WHERE workspace_id = CAST(:ws AS uuid) ORDER BY id")
GRANT_ROWS = text("SELECT * FROM approval_grants WHERE workspace_id = CAST(:ws AS uuid) ORDER BY id")
# The application code a writer of ``granted_by`` could live in (not tests, migrations or scripts).
WRITER_TREES = ("api", "core", "modules", "services")


@pytest.fixture(autouse=True)
def _quiet(monkeypatch):
    """No rate limiter, and the approval routes' audit, chat notes and approval_pending notice off."""
    import api.approval_grants as ag

    monkeypatch.setattr("core.security.rate_limiter.check_rate_limit", AsyncMock(return_value=None))
    monkeypatch.setattr(ag, "_audit", lambda *a, **k: None)
    monkeypatch.setattr(ag, "said_in_the_chat", lambda *a, **k: None)
    monkeypatch.setattr(ag, "_confirm_answer_into_chat", lambda db, grant, *, resumed: None)
    monkeypatch.setattr("modules.tools.execution.tool_grants._notify_approval_pending", lambda grant, ws: None)


@pytest.fixture
def home(db_session, seed_workspace, monkeypatch):  # noqa: F811
    """The install's default workspace, in propose mode with proposals on, its Auto, a system admin, and the
    stored prompt: version 1 live, versions 2 and 3 drafts."""
    from config import config

    ws = seed_workspace(name="harness-prompt-apply")
    monkeypatch.setattr(config, "DEFAULT_WORKSPACE_ID", ws)
    monkeypatch.setattr(config, "HARNESS_SELF_MANAGEMENT_ENABLED", True)
    _mode(db_session, ws, PROPOSE)
    hdx.auto(db_session, ws)
    prompt = stored_prompt(db_session, versions=[(filled(), "active"), (filled(extra=" Be brief."), "draft"),
                                                 (filled(extra=" Be kind."), "draft")])
    system_admin = person(db_session, "super_admin")
    db_session.execute(text("UPDATE users SET name = :n WHERE id = :id"), {"n": APPROVER_NAME, "id": system_admin.pk})
    settle(db_session)
    return NS(ws=ws, ws_id=uuid.UUID(ws), prompt=prompt, admin=system_admin)


def _mode(db, ws: str, settings: str) -> None:
    db.execute(text("UPDATE workspaces SET settings = CAST(:s AS jsonb) WHERE id = CAST(:id AS uuid)"),
               {"s": settings, "id": ws})


def _propose(db, home, seq: int = 1) -> harness_grants.Raised:
    return hpcx.propose(db, home.ws, RUN, seq, slug=SLUG, draft_version=DRAFT, live_version=LIVE,
                        rationale="Two of its cases fail on version 1", diagnosis=DIAGNOSIS)


def _rows(db, home, query) -> list:
    db.expire_all()
    return [dict(row) for row in db.execute(query, {"ws": home.ws}).mappings()]


def _raised(db, home):
    """One proposal, then its one grant and ledger row."""
    assert _propose(db, home).pending == 1
    (grant,), (row,) = _rows(db, home, GRANT_ROWS), _rows(db, home, LEDGER)
    return grant, row


def _client(db, ctx) -> TestClient:
    from api import approval_grants

    app = FastAPI()
    app.include_router(approval_grants.router)
    app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    app.dependency_overrides[get_db] = lambda: db
    return TestClient(app)


def _owner(db, home) -> NS:
    """The workspace's owner, a person whose install role is ``user``."""
    owner = person(db, "user")
    db.execute(text("INSERT INTO workspace_members (workspace_id, user_id, role, is_active) "
                    "VALUES (CAST(:ws AS uuid), :uid, 'owner', true)"), {"ws": home.ws, "uid": owner.pk})
    db.execute(text("UPDATE workspaces SET owner_id = :uid WHERE id = CAST(:ws AS uuid)"),
               {"uid": owner.pk, "ws": home.ws})
    settle(db)
    return owner


def _nothing_went_live(db, home) -> None:
    assert versions(db, home.prompt.id) == [(1, "active"), (2, "draft"), (3, "draft")]
    assert changes(db, home.prompt.id) == [] and audit_rows(db, home.prompt.id) == []


# ── proposing ────────────────────────────────────────────────────────────────


def test_a_proposal_raises_one_card_whose_row_names_the_prompt_and_no_agent(db_session, home):  # noqa: F811
    grant, row = _raised(db_session, home)

    assert (row["kind"], row["target_slug"], row["target_agent_id"]) == (hc.PROMPT_CHANGE, SLUG, None)
    assert (row["state"], row["grant_id"], row["rx_id"]) == ("pending", grant["id"], f"rx-{RUN}-p001")
    assert (row["prior_value"], row["proposed_value"]) == ({"version": LIVE}, {"version": DRAFT})
    assert grant["details"]["action"] == hgx.APPLY and grant["details"]["params"] == {"rx_id": row["rx_id"]}
    assert hpcx.is_prompt_card(db_session, home.ws_id, grant["id"]) is True
    _nothing_went_live(db_session, home)


def test_a_prompt_has_one_open_card_at_a_time(db_session, home):  # noqa: F811
    _raised(db_session, home)

    again = _propose(db_session, home, seq=2)

    assert again.pending == 0
    assert len(_rows(db_session, home, LEDGER)) == 1 and len(_rows(db_session, home, GRANT_ROWS)) == 1


def test_a_version_that_is_not_a_draft_is_not_proposed(db_session, home):  # noqa: F811
    raised = hpcx.propose(db_session, home.ws, RUN, 1, slug=SLUG, draft_version=LIVE + 10, live_version=LIVE,
                          rationale="No such version", diagnosis=DIAGNOSIS)

    assert raised.pending == 0 and _rows(db_session, home, LEDGER) == []


# ── approve, deny, drift ─────────────────────────────────────────────────────


def test_a_system_admins_approval_makes_exactly_that_draft_live(db_session, home):  # noqa: F811
    grant, row = _raised(db_session, home)

    response = _client(db_session, clerk_ctx(home.ws_id, home.admin)).post(f"{GRANTS}/{grant['id']}/grant")

    assert response.status_code == 200, response.text
    assert versions(db_session, home.prompt.id) == [(1, "archived"), (2, "active"), (3, "draft")]
    [change] = changes(db_session, home.prompt.id)
    assert (change.from_version, change.to_version, change.action, change.made_by) == (1, 2, "harness",
                                                                                    home.admin.pk)
    assert change.reason == f"Proposed by HARNESS, approved by {APPROVER_NAME}"
    [audited] = audit_rows(db_session, home.prompt.id)
    assert (audited.action, audited.user_id, str(audited.workspace_id)) == ("prompts:harness", home.admin.pk,
                                                                            home.ws)
    after = hgx.row(db_session, row["id"])
    assert (after["state"], after["value_at_apply"]) == ("applied", {"version": LIVE})
    assert after["applied_at"] is not None
    (resumed,) = _rows(db_session, home, GRANT_ROWS)
    assert resumed["status"] == "granted" and resumed["details"]["executed_result"]["success"] is True


def test_a_denial_changes_nothing(db_session, home):  # noqa: F811
    grant, row = _raised(db_session, home)

    response = _client(db_session, clerk_ctx(home.ws_id, home.admin)).post(f"{GRANTS}/{grant['id']}/deny")
    harness_grants.reconcile(db_session, home.ws)

    assert response.status_code == 200, response.text
    assert hgx.grant_status(db_session, grant["id"]) == "denied"
    assert hgx.row(db_session, row["id"])["state"] == "denied"
    _nothing_went_live(db_session, home)


def test_a_prompt_changed_since_the_proposal_ends_drifted_and_nothing_goes_live(db_session, home):  # noqa: F811
    from core.services import prompt_versions
    from services import admin_audit

    grant, row = _raised(db_session, home)
    other = [v for v in home.prompt.versions if v.version_number == OTHER_DRAFT][0]
    prompt_versions.make_live(db_session, home.prompt.id, other.id, "A person's own change",
                              admin_audit.AdminRequest(user_id=home.admin.pk, workspace_id=home.ws))

    response = _client(db_session, clerk_ctx(home.ws_id, home.admin)).post(f"{GRANTS}/{grant['id']}/grant")

    assert response.status_code == 200, response.text
    assert hgx.row(db_session, row["id"])["state"] == "drifted"
    assert versions(db_session, home.prompt.id) == [(1, "archived"), (2, "draft"), (3, "active")]
    assert [c.action for c in changes(db_session, home.prompt.id)] == ["make_live"]


# ── who decides (D19) ────────────────────────────────────────────────────────


@pytest.mark.parametrize("verb", ["grant", "deny", "revoke"])
def test_a_workspace_owner_who_is_not_a_system_admin_is_refused(db_session, home, verb):  # noqa: F811
    grant, row = _raised(db_session, home)
    owner = _owner(db_session, home)

    response = _client(db_session, clerk_ctx(home.ws_id, owner)).post(f"{GRANTS}/{grant['id']}/{verb}")

    assert (response.status_code, response.json()["detail"]) == (403, admin.SYSTEM_ADMIN_ONLY)
    assert hgx.grant_status(db_session, grant["id"]) == "pending"
    assert hgx.row(db_session, row["id"])["state"] == "pending"
    _nothing_went_live(db_session, home)


def test_a_key_is_refused_whatever_its_role(db_session, home):  # noqa: F811
    grant, _ = _raised(db_session, home)
    key = RequestContext(workspace_id=home.ws_id, auth_type="api_key",
                         user=UserContext(id="key-1", system_role="super_admin"))

    response = _client(db_session, key).post(f"{GRANTS}/{grant['id']}/grant")

    assert (response.status_code, response.json()["detail"]) == (403, admin.SYSTEM_ADMIN_ONLY)
    _nothing_went_live(db_session, home)


def test_a_system_admin_may_withdraw_the_card(db_session, home):  # noqa: F811
    grant, _ = _raised(db_session, home)

    response = _client(db_session, clerk_ctx(home.ws_id, home.admin)).post(f"{GRANTS}/{grant['id']}/revoke")

    assert response.status_code == 200, response.text
    assert hgx.grant_status(db_session, grant["id"]) == "revoked"
    _nothing_went_live(db_session, home)


def test_the_owner_still_decides_every_other_card(db_session, home, monkeypatch):  # noqa: F811
    from api import approval_grants

    async def _requeue(db, grant):
        return False

    monkeypatch.setattr(approval_grants, "_requeue_subject", _requeue)
    other = hgx.grant(db_session, home.ws, "rx-0-001", status="pending")
    settle(db_session)
    owner = _owner(db_session, home)

    response = _client(db_session, clerk_ctx(home.ws_id, owner)).post(f"{GRANTS}/{other}/grant")

    assert hpcx.is_prompt_card(db_session, home.ws_id, other) is False
    assert response.status_code == 200, response.text
    assert hgx.grant_status(db_session, other) == "granted"


# ── where it runs (D12) ──────────────────────────────────────────────────────


@pytest.mark.parametrize("where", ["another-workspace", "switch-off", "report-only"])
def test_the_kind_is_not_offered_outside_the_default_workspace_or_with_proposals_off(db_session, home,  # noqa: F811
                                                                                    monkeypatch, where):
    _elsewhere(db_session, home, monkeypatch, where)

    raised = _propose(db_session, home)
    direct = harness_grants.raise_cards(db_session, home.ws, RUN, [hpcx.prompt_prescription(
        RUN, 2, slug=SLUG, draft_version=DRAFT, live_version=LIVE, rationale="Direct")], DIAGNOSIS)

    assert raised.pending == direct.pending == 0
    assert _rows(db_session, home, LEDGER) == [] and _rows(db_session, home, GRANT_ROWS) == []


@pytest.mark.parametrize("where", ["another-workspace", "switch-off", "report-only"])
def test_the_kind_is_not_applied_outside_the_default_workspace_or_with_proposals_off(db_session, home,  # noqa: F811
                                                                                    monkeypatch, where):
    ledger_id, _ = _granted_row(db_session, home)
    _elsewhere(db_session, home, monkeypatch, where)

    reply = _apply(db_session, home)

    assert reply["success"] is False
    after = hgx.row(db_session, ledger_id)
    assert (after["state"], after["entry"]["reason"]) == ("failed", hpcx.NOT_HERE)
    _nothing_went_live(db_session, home)


def test_a_click_whose_person_cannot_be_read_makes_nothing_live(db_session, home):  # noqa: F811
    ledger_id, _ = _granted_row(db_session, home, granted_by="user:unknown")

    reply = _apply(db_session, home)

    assert reply["success"] is False
    assert hgx.row(db_session, ledger_id)["entry"]["reason"] == hpcx.NO_APPROVER
    _nothing_went_live(db_session, home)


def test_a_version_made_live_after_the_first_check_is_never_replaced(db_session, home, monkeypatch):  # noqa: F811
    """The store reads the live version again under the prompt's lock: a person's change that landed after
    platform_harness_apply's own drift check ends the row drifted, and their version stays live."""
    from core.services import prompt_versions
    from services import admin_audit

    ledger_id, _ = _granted_row(db_session, home)
    other = [v for v in home.prompt.versions if v.version_number == OTHER_DRAFT][0]
    prompt_versions.make_live(db_session, home.prompt.id, other.id, "A person's own change",
                              admin_audit.AdminRequest(user_id=home.admin.pk, workspace_id=home.ws))
    monkeypatch.setattr(harness_grants, "unchanged", lambda current, row: True)  # the first check saw version 1

    reply = _apply(db_session, home)

    assert reply["success"] is False
    assert hgx.row(db_session, ledger_id)["state"] == "drifted"
    assert versions(db_session, home.prompt.id) == [(1, "archived"), (2, "draft"), (3, "active")]
    assert [c.action for c in changes(db_session, home.prompt.id)] == ["make_live"]


def test_the_change_and_its_ledger_entry_commit_together(db_session, home):  # noqa: F811
    """The row's ``applied`` is written in the store's transaction, so the prompt is never live with its
    card still open: what the caller had not committed is thrown away here, and the row is still applied."""
    ledger_id, _ = _granted_row(db_session, home)

    reply = _apply(db_session, home)
    db_session.rollback()

    assert reply["success"] is True
    assert hgx.row(db_session, ledger_id)["state"] == "applied"
    assert versions(db_session, home.prompt.id) == [(1, "archived"), (2, "active"), (3, "draft")]


def test_a_numbered_click_is_a_users_id_and_never_another_persons_clerk_id(db_session, home):  # noqa: F811
    numbered = "987654321"  # no users.id; one person's Clerk id reads the same
    other = person(db_session, "user")
    db_session.execute(text("UPDATE users SET clerk_user_id = :c WHERE id = :id"), {"c": numbered, "id": other.pk})
    settle(db_session)

    assert hpcx.approver_of(db_session, NS(granted_by=f"user:{numbered}", revoked_by=None)) is None
    named = hpcx.approver_of(db_session, NS(granted_by=f"user:{home.admin.pk}", revoked_by=None))
    assert named is not None and named.user_id == home.admin.pk


def test_who_granted_a_card_is_written_only_behind_the_gate():
    """D19 is enforced where ``granted_by`` is written: the approve route, behind ``require_grant_answerer``.
    The apply trusts that name. A new writer of ``granted_by`` has to take the same gate, so the files that
    write it are pinned here: board consent grants board tickets only, never a card. PRD-316's signing writes it on
    a change's own card alone (``services.changes.records.grant_of``), behind ``require_workspace_answerer`` and once
    the person's signature has been checked. PRD-320's engine writes it on a workflow's own card alone, once
    ``services.workflow_engine.answers`` has checked that the card asks this person. PRD-325's compound-learning
    supersede gate writes it on ``SUBJECT_COMPOUND_LEARNING`` cards alone, behind ``require_a_person`` +
    ``playbooks:create`` and ``independent_approval_lock``. PRD-326's unified blueprint ``approve-prod`` gate writes
    it on ``SUBJECT_PDLC_BLUEPRINT`` cards alone, behind ``require_a_person`` + ``workspace:manage``,
    ``VerificationScorecard``, build provenance, and ``independent_approval_lock`` SoD."""
    import re
    from pathlib import Path

    root = Path(hpcx.__file__).resolve().parents[1]
    writes = re.compile(r"""granted_by\s*=(?!=)|["']granted_by["']\s*:""")
    found = sorted(path.relative_to(root).as_posix() for path in root.rglob("*.py")
                   if path.relative_to(root).parts[0] in WRITER_TREES
                   and writes.search(path.read_text(encoding="utf-8")))

    assert found == ["api/approval_grants.py", "core/models/approval_grants.py", "core/services/approval_grants.py",
                     "services/board_consent.py", "services/changes/signing.py", "services/pdlc/blueprint_lifecycle.py",
                     "services/pdlc/compound_patch.py", "services/workflow_engine/answers.py"]


def _elsewhere(db, home, monkeypatch, where: str) -> None:
    """Take the workspace out of D12: another workspace is the default, the switch is off, or report_only."""
    from config import config

    if where == "another-workspace":
        monkeypatch.setattr(config, "DEFAULT_WORKSPACE_ID", str(uuid.uuid4()))
    elif where == "switch-off":
        monkeypatch.setattr(config, "HARNESS_SELF_MANAGEMENT_ENABLED", False)
    else:
        _mode(db, home.ws, REPORT_ONLY)
        settle(db)


def _granted_row(db, home, granted_by=None):
    """A prompt change's pending row and its granted card, clicked by the system admin: (ledger id, grant id)."""
    from core.models.harness import HarnessTaskLedger

    rx_id = f"rx-{RUN}-p001"
    grant_id = hgx.grant(db, home.ws, rx_id)
    db.execute(text("UPDATE approval_grants SET granted_by = :by WHERE id = :id"),
               {"by": granted_by or f"user:{home.admin.clerk_id}", "id": grant_id})
    row = HarnessTaskLedger(workspace_id=home.ws_id, state="pending", rx_id=rx_id, run_id=RUN, grant_id=grant_id,
                            kind=hc.PROMPT_CHANGE, target_agent_id=None, target_slug=SLUG,
                            prior_value={"version": LIVE}, proposed_value={"version": DRAFT})
    db.add(row)
    settle(db)
    return row.id, grant_id


def _apply(db, home):
    from modules.tools.discovery.handlers_harness import harness_apply

    return asyncio.run(harness_apply(db, home.ws_id, {"rx_id": f"rx-{RUN}-p001"}))
