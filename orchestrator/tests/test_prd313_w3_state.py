"""PRD-313 US-305 — how the log is doing, a weekly check, and who read it, on PostgreSQL."""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

from api.governance import router as governance
from api.governance_audit import router as audit_routes
from config import config
from core.auth.workspace_admin import require_workspace_admin
from core.database.database import engine
from core.workspaces import audit_failures
from core.workspaces.audit import AuditLog, AuditService
from services import audit_state, legal_holds
from services.audit_check import CheckRunning
from services.audit_erasure import erase_person, erase_subject
from services.audit_sealing import seal_new_rows
from services.audit_state import CHECKED, READ, check_those_due, state
from tests.helpers_audit_rows import forget_every_seal, remove_audit_rows
from tests.helpers_prd313 import as_person, committed_world, signed_in_api

LOG = "/api/v1/governance/audit-log"
STATE = "/api/v1/governance/audit/state"


@pytest.fixture(autouse=True)
def key(monkeypatch):
    forget_every_seal()
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEY", "state-" + "k" * 32)
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEYS_PREVIOUS", "")
    yield
    forget_every_seal()


@pytest.fixture
def world():
    with committed_world() as made:
        yield made


@pytest.fixture
def db(world):
    with Session(bind=engine) as session:
        yield session
        session.rollback()
        session.execute(text("DELETE FROM legal_holds WHERE workspace_id = CAST(:w AS uuid)"), {"w": world.workspace})
        session.commit()


@pytest.fixture
def api(world):
    return signed_in_api(as_person(world), governance, audit_routes, sign_in=require_workspace_admin)


def _write(db, world, **fields):
    row = AuditService(db).add(world.workspace, None, "agent:updated", actor_type="system", **fields)
    db.commit()
    return row


def _only_this_log(monkeypatch, world):
    monkeypatch.setattr(audit_state, "chains", lambda _db: [world.workspace])


def test_the_state_of_a_new_log(db, world, api):
    _write(db, world)
    said = api.get(STATE).json()
    assert said["last_seal"] is None and said["last_check"] is None and said["not_sealed_since"]
    assert (said["rows_lost"], said["holds"], said["waiting"], said["retention_days"]) == (0, 0, 0, 365)


def test_the_state_says_what_was_done(db, world, api):
    _write(db, world)
    seal_new_rows(db)
    assert api.post("/api/v1/governance/audit/verify").json()["intact"]
    legal_holds.place(db, world.workspace, reason="Claim 7", whom=None, placed_by=None)
    audit_failures.note(world.workspace, "agent:updated")
    said = state(db, world.workspace)
    assert said["last_seal"]["number"] == 1 and said["last_seal"]["signed"]
    assert said["last_check"]["intact"] and said["last_check"]["problems"] == {}
    assert (said["rows_lost"], said["holds"]) == (1, 1)
    assert datetime.fromisoformat(said["last_seal"]["sealed_at"]) > datetime.now(timezone.utc) - timedelta(minutes=5)


def test_a_row_that_waits_for_its_seal_is_seen(db, world):
    _write(db, world)
    seal_new_rows(db)
    assert state(db, world.workspace)["not_sealed_since"] is None
    late = _write(db, world, details={"n": 2})
    assert state(db, world.workspace)["not_sealed_since"] == late.created_at.replace(tzinfo=timezone.utc).isoformat()


def test_a_log_is_checked_once_a_week(db, world, monkeypatch):
    _only_this_log(monkeypatch, world)
    _write(db, world)
    seal_new_rows(db)
    assert check_those_due(db) == {"checked": 1, "not_intact": 0}
    assert check_those_due(db) == {"checked": 0, "not_intact": 0}
    (row,) = world.rows(CHECKED)
    assert row.actor_type == "system" and row.details["intact"]
    monkeypatch.setattr(audit_state, "CHECK_EVERY", timedelta(0))
    assert check_those_due(db)["checked"] == 1


def test_the_weekly_check_finds_a_row_that_was_removed(db, world, monkeypatch, caplog):
    _only_this_log(monkeypatch, world)
    row_id = _write(db, world).id
    seal_new_rows(db)
    remove_audit_rows(db, "id = :id", id=row_id)
    db.commit()
    assert check_those_due(db) == {"checked": 1, "not_intact": 1}
    assert not state(db, world.workspace)["last_check"]["intact"]
    assert "is not what was written" in caplog.text


def test_a_log_that_cannot_be_checked_does_not_keep_the_others_from_it(db, world, monkeypatch):
    asked = []

    def fake(_db, workspace):
        asked.append(workspace)
        if workspace is None:
            raise RuntimeError("no database")
        if len(asked) == 2:
            raise CheckRunning("busy")
        return {"intact": True}

    monkeypatch.setattr(audit_state, "chains", lambda _db: [None, world.workspace, world.workspace])
    monkeypatch.setattr(audit_state, "check", fake)
    with pytest.raises(RuntimeError, match="no database"):
        check_those_due(db)
    assert len(asked) == 3


def test_reading_the_log_leaves_a_row_that_says_what_they_looked_for(world, api):
    api.get(LOG, params={"resource_type": "agent", "resource_id": "13", "person": 7})
    (row,) = world.rows(READ)
    assert row.user_id == world.person and row.ip_address == "203.0.113.9"
    assert row.details["filters"] == {"thing": {"type": "agent", "id": "13"}, "person": 7}


def test_more_pages_of_the_same_are_one_reading_and_another_question_is_not(db, world, api):
    for params in ({}, {"offset": 25}, {"limit": 5}, {"actor_type": "user"}, {}, {"actor_type": "user", "offset": 25}):
        assert api.get(LOG, params=params).status_code == 200
    assert [row.details["filters"] for row in world.rows(READ)] == [{}, {"actor_type": "user"}]


def test_the_next_hour_is_another_reading(world, api, monkeypatch):
    api.get(LOG)
    monkeypatch.setattr(audit_state, "ONE_READING", timedelta(0))
    api.get(LOG)
    assert len(world.rows(READ)) == 2


def test_another_reader_leaves_their_own_row(db, world, api):
    _write(db, world)
    db.add(AuditLog(workspace_id=world.workspace, user_id=world.person + 1, actor_type="user", action=READ, details={"filters": {}}))
    db.commit()
    api.get(LOG)
    assert {row.user_id for row in world.rows(READ)} == {world.person, world.person + 1}


def _membership(db, world):
    return db.execute(text("SELECT id FROM workspace_members WHERE workspace_id = CAST(:w AS uuid) AND user_id = :u"),
                      {"w": world.workspace, "u": world.person}).scalar()


@pytest.mark.parametrize("looked_for", ("account", "person", "membership", "address"))
def test_an_erasure_takes_a_person_out_of_what_was_looked_for(db, world, api, looked_for):
    api.get(LOG, params={
        "account": {"resource_type": "user", "resource_id": str(world.person)}, "person": {"person": world.person},
        "membership": {"resource_type": "member", "resource_id": str(_membership(db, world))},
        "address": {"resource_id": world.email}}[looked_for])
    erase_person(db, world.person, reference="ref-state")
    db.commit()
    (row,) = world.rows(READ)
    assert row.content_erased and row.details == {}


@pytest.mark.parametrize("kind", ("end_user", None))
def test_an_erasure_takes_a_customer_out_of_what_was_looked_for(db, world, api, kind):
    api.get(LOG, params={"resource_id": "cust-77", **({"resource_type": kind} if kind else {})})
    api.get(LOG, params={"resource_id": "cust-77", "resource_type": "agent"})  # an agent's own id
    erase_subject(db, world.workspace, "cust-77", reference="ref-state")
    db.commit()
    assert [row.content_erased for row in world.rows(READ)] == [True, False]


def test_a_check_with_no_key_says_so(db, world, api, monkeypatch):
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEY", "")
    _write(db, world)
    seal_new_rows(db)
    api.post("/api/v1/governance/audit/verify")
    checked = state(db, world.workspace)["last_check"]
    assert checked["intact"] and not checked["signing"]


def test_the_log_of_a_workspace_that_is_gone_is_checked_and_no_row_is_lost(db, world):
    gone = str(uuid.uuid4())
    assert audit_state.check(db, gone)["intact"]
    assert audit_failures.held(gone) == 0
