"""PRD-313 US-303 — legal holds and a workspace's own retention window, on PostgreSQL: what a hold keeps from
retention, from an erasure and from a purge, and that each of them is done once it is lifted."""
from __future__ import annotations

import threading
import uuid
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest
from fastapi import HTTPException
from sqlalchemy import text
from sqlalchemy.orm import Session

from api.legal_holds import STEP_UP, operator_router, router
from config import config
from core.auth.dependencies import UserContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.step_up import STEP_UP_MARKER_ATTR
from core.database.database import engine
from core.workspaces.audit import AuditLog
from core.workspaces.audit_receipts import AuditReceipt
from core.workspaces.legal_holds import LegalHold, WaitingErasure
from services import gdpr_service, legal_holds, product_purge, workspace_purge
from services.audit_check import check_chain, snapshot
from services.audit_erasure import close_workspace, erase_person, erase_subject, tidy
from services.audit_retention import set_window, sweep_expired_audit_logs
from services.audit_sealing import seal_new_rows
from services.waiting_erasures import run_waiting
from tests.helpers_audit_rows import forget_every_seal, remove_workspace_audit
from tests.helpers_prd313 import as_person, committed_world, signed_in_api

# As the running app has them: tests/test_prd261_c1_wire.py holds the whole app to its list.
HOLD_STEP_UP_ROUTES = {
    ("POST", "/api/v1/governance/legal-holds"), ("POST", "/api/v1/governance/legal-holds/{hold_id}/lift"),
    ("PUT", "/api/v1/governance/retention"), ("POST", "/api/admin/workspaces/{workspace_id}/legal-holds"),
    ("POST", "/api/admin/workspaces/{workspace_id}/legal-holds/{hold_id}/lift"),
}
HOLDS, WINDOW = "/api/v1/governance/legal-holds", "/api/v1/governance/retention"
WHY = "Claim 7 of 2026"


@pytest.fixture(autouse=True)
def key(monkeypatch):
    forget_every_seal()
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEY", "holds-" + "k" * 32)
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEYS_PREVIOUS", "")
    monkeypatch.setattr(config, "AUDIT_RETENTION_DAYS", 365)
    yield
    forget_every_seal()
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM waiting_erasures"))


@pytest.fixture(autouse=True)
def no_other_store(monkeypatch):
    """The stores outside the database: none is reached, and each erase is counted."""
    erased = []
    monkeypatch.setattr(gdpr_service, "_erase_field_memory", lambda *who: erased.append(("field", *map(str, who))) or 0)
    monkeypatch.setattr(gdpr_service, "_erase_durable_memory", lambda *who: erased.append(("durable", *map(str, who))) or 0)
    monkeypatch.setattr(workspace_purge, "_purge_workspace_s3", lambda ws, _result: erased.append(("s3", str(ws))))
    monkeypatch.setattr(workspace_purge, "_erase_workspace_s3_vectors", lambda *_: True)
    monkeypatch.setattr(workspace_purge, "_erase_workspace_memories", lambda ws, _r: erased.append(("memories", str(ws))) or True)
    monkeypatch.setattr(workspace_purge, "_purge_workspace_local_files", lambda *_a, **_k: True)
    monkeypatch.setattr(workspace_purge, "_invalidate_workspace_caches", lambda *_: None)
    return erased


@pytest.fixture
def world():
    with committed_world() as made:
        yield made


@pytest.fixture
def other():
    with committed_world() as made:
        yield made


@pytest.fixture
def db(world):
    with Session(bind=engine) as session:
        yield session


def _row(db, world, *, days=0, by=None, **fields):
    row = AuditLog(**{"workspace_id": world.workspace, "user_id": by, "action": "agent:updated", **fields},
                   created_at=datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=days, minutes=1))
    db.add(row)
    db.commit()
    return row.id


def _hold(db, world, whom=None):
    return legal_holds.place(db, world.workspace, reason=WHY, whom=whom, placed_by=world.person).id


def _lift(db, world, hold_id):
    assert legal_holds.lift(db, world.workspace, hold_id, lifted_by=world.person)
    return run_waiting()


def _left(db, ids):
    db.rollback()
    return [each for (each,) in db.query(AuditLog.id).filter(AuditLog.id.in_(ids)).order_by(AuditLog.id)]


def _intact(world):
    with snapshot() as log:
        report = check_chain(log, world.workspace).as_dict()
    return report["intact"], report["problem_counts"]


def _waiting(db, **which):
    db.rollback()
    return db.query(WaitingErasure).filter_by(**which).all()


# --- retention ------------------------------------------------------------------------------------------------------


def test_retention_keeps_a_held_workspace_and_no_other(db, world, other):
    mine, theirs = _row(db, world, days=400), _row(db, other, days=400)
    seal_new_rows(db, every_row=True)
    hold = _hold(db, world)
    sweep_expired_audit_logs(db)
    assert _left(db, [mine, theirs]) == [mine]
    assert _intact(world) == (True, {})
    _lift(db, world, hold)
    sweep_expired_audit_logs(db)
    assert _left(db, [mine]) == [] and _intact(world) == (True, {})


def test_retention_keeps_what_a_held_person_did_and_what_names_them(db, world, other):
    held = [_row(db, world, days=400, by=other.person), _row(db, world, days=400, details={"email": other.email})]
    rest = [_row(db, world, days=400, by=world.person), _row(db, other, days=400, by=other.person)]
    seal_new_rows(db, every_row=True)
    hold = _hold(db, world, other.email)
    sweep_expired_audit_logs(db)
    assert _left(db, held + rest) == held
    assert db.execute(text("SELECT count(*) FROM audit_seals WHERE workspace_id = :ws"), {"ws": world.workspace}).scalar() == 1
    assert _intact(world) == (True, {})
    _lift(db, world, hold)
    sweep_expired_audit_logs(db)
    assert _left(db, held) == [] and _intact(world) == (True, {})


def test_a_hold_that_is_placed_during_the_sweep_waits_for_it(db, world):
    """Or a row could go after the answer said that it is held."""
    legal_holds.no_new_holds(db)
    placed = threading.Event()

    def place():
        with Session(bind=engine) as session:
            _hold(session, world)
        placed.set()

    thread = threading.Thread(target=place)
    thread.start()
    assert not placed.wait(0.5)
    db.commit()
    thread.join(5)
    assert placed.is_set()


def test_a_workspace_may_keep_its_log_for_longer(db, world, other):
    mine, too_old, theirs = _row(db, world, days=400), _row(db, world, days=900), _row(db, other, days=400)
    seal_new_rows(db, every_row=True)
    set_window(db, world.workspace, 730, reason="Tax law", set_by=world.person)
    sweep_expired_audit_logs(db)
    assert _left(db, [mine, too_old, theirs]) == [mine]
    (receipt,) = db.query(AuditReceipt).filter_by(workspace_id=world.workspace, kind="rows_expired").all()
    assert datetime.now(timezone.utc) - datetime.fromisoformat(receipt.body["cutoff"]) > timedelta(days=729)
    (summary,) = world.rows("audit:retention_sweep")
    assert summary.details["retention_days"] == 730 and _intact(world) == (True, {})
    (changed,) = world.rows("audit:window_changed")
    assert changed.details == {"from": None, "to": 730}
    set_window(db, world.workspace, None, reason="", set_by=world.person)
    sweep_expired_audit_logs(db)
    assert _left(db, [mine]) == []


def test_a_window_that_became_shorter_than_the_installs_does_not_count(db, world, monkeypatch):
    row = _row(db, world, days=800)
    set_window(db, world.workspace, 730, reason="Tax law", set_by=None)
    monkeypatch.setattr(config, "AUDIT_RETENTION_DAYS", 1000)
    sweep_expired_audit_logs(db)
    assert _left(db, [row]) == [row]


# --- erasing somebody -----------------------------------------------------------------------------------------------


def _erase(db, world, subject):
    return gdpr_service.erase_data_subject(db, workspace_id=world.workspace, subject_id=subject, requested_by="a-webhook")


@pytest.mark.parametrize("whole", [True, False])
def test_erasing_a_held_person_waits_and_is_done_afterwards(db, world, no_other_store, whole):
    row = _row(db, world, details={"customer_id": "customer-7"})
    hold = _hold(db, world, None if whole else "customer-7")
    answer = _erase(db, world, "customer-7")
    assert answer["held"] is True and no_other_store == []
    assert db.get(AuditLog, row).details == {"customer_id": "customer-7"}
    assert _erase(db, world, "customer-7")["reference"] == answer["reference"]
    assert len(_waiting(db)) == 1 and run_waiting() == {"done": 0, "waiting": 1, "failed": 0}
    assert _lift(db, world, hold) == {"done": 1, "waiting": 0, "failed": 0}
    db.expire_all()
    assert db.get(AuditLog, row).details == {} and len(no_other_store) == 2 and _waiting(db) == []
    last = world.rows("gdpr:erasure")[-1]
    assert last.details["reference"] == answer["reference"]


def test_somebody_else_is_erased_all_the_same(db, world):
    row = _row(db, world, details={"customer_id": "customer-8"})
    _hold(db, world, "customer-7")
    assert _erase(db, world, "customer-8")["held"] is False
    db.expire_all()
    assert db.get(AuditLog, row).details == {}


def test_a_row_that_names_a_held_person_too_waits_without_saying_for_whom(db, world):
    both = _row(db, world, details={"customers": ["customer-7", "customer-8"]})
    only = _row(db, world, details={"customer_id": "customer-8"})
    hold = _hold(db, world, "customer-7")
    answer = _erase(db, world, "customer-8")
    assert answer["audit_log"] == {"rows_they_made": 0, "rows_that_named_them": 1, "rows_held": 1}
    db.expire_all()
    assert db.get(AuditLog, both).details and db.get(AuditLog, only).details == {}
    (waits,) = _waiting(db)
    assert (waits.kind, waits.subjects, waits.reference) == ("audit_rows", {"content": [[both, both]]}, answer["reference"])
    _lift(db, world, hold)
    db.expire_all()
    assert db.get(AuditLog, both).details == {} and _waiting(db) == []
    seal_new_rows(db, every_row=True)
    assert _intact(world) == (True, {})


def test_one_of_two_holds_that_is_lifted_frees_only_its_own_rows(db, world):
    first = _row(db, world, details={"customers": ["customer-1", "customer-3"]})
    second = _row(db, world, details={"customers": ["customer-2", "customer-3"]})
    hold, still = _hold(db, world, "customer-1"), _hold(db, world, "customer-2")
    _erase(db, world, "customer-3")
    assert _lift(db, world, hold) == {"done": 0, "waiting": 1, "failed": 0}
    db.expire_all()
    assert db.get(AuditLog, first).details == {} and db.get(AuditLog, second).details
    assert _lift(db, world, still)["done"] == 1
    db.expire_all()
    assert db.get(AuditLog, second).details == {}


def test_two_erasures_that_wait_for_the_same_row_do_not_stop_each_other(db, world):
    _row(db, world, details={"customers": ["customer-1", "customer-3"]})
    _row(db, world, details={"customers": ["customer-2", "customer-3", "customer-4"]})
    last = _row(db, world, details={"customers": ["customer-1", "customer-4"]})
    hold, still = _hold(db, world, "customer-1"), _hold(db, world, "customer-2")
    references = {_erase(db, world, each)["reference"] for each in ("customer-3", "customer-4")}
    assert _lift(db, world, hold) == {"done": 0, "waiting": 2, "failed": 0}
    db.expire_all()
    assert db.get(AuditLog, last).details == {}
    assert _lift(db, world, still)["done"] == 2 and _waiting(db) == []
    db.expire_all()
    receipts = db.query(AuditReceipt).filter_by(workspace_id=world.workspace, kind="person_erased")
    assert references <= {receipt.body["reference"] for receipt in receipts}


def test_a_hold_does_not_wait_long_for_a_deletion(db, world, monkeypatch):
    monkeypatch.setattr(legal_holds, "_WAIT_SECONDS", 1)
    with Session(bind=engine) as deleting:
        legal_holds.no_new_holds(deleting)
        with pytest.raises(legal_holds.TryAgainLater):
            _hold(db, world)
    assert _hold(db, world)


def test_a_person_with_an_account_is_held_by_their_address(db, world, other):
    made = _row(db, world, by=other.person)
    _hold(db, world, other.email.upper())
    assert _erase(db, world, other.email)["held"] is True
    assert erase_person(db, other.person) == {"rows_they_made": 0, "rows_that_named_them": 0, "rows_held": 1}
    db.commit()
    db.expire_all()
    assert db.get(AuditLog, made).user_id == other.person


def test_a_store_that_fails_keeps_it_waiting(db, world, monkeypatch):
    hold = _hold(db, world)
    _erase(db, world, "customer-7")
    monkeypatch.setattr(gdpr_service, "_erase_durable_memory", lambda *_: 1 / 0)
    assert _lift(db, world, hold) == {"done": 0, "waiting": 1, "failed": 0}
    assert len(_waiting(db)) == 1


def test_a_lifted_hold_forgets_who_it_was_about_once_they_are_erased(db, world, other):
    hold = _hold(db, world, other.email)
    _lift(db, world, hold)
    assert db.get(LegalHold, hold).person == other.email
    erase_subject(db, world.workspace, other.email, reference="r")
    db.commit()
    db.expire_all()
    kept = db.get(LegalHold, hold)
    assert (kept.person, kept.account_id, kept.reason) == (None, None, "") and kept.placed_by == world.person
    erase_person(db, world.person)
    db.commit()
    db.expire_all()
    assert (db.get(LegalHold, hold).placed_by, db.get(LegalHold, hold).lifted_by) == (None, None)


# --- purging a workspace --------------------------------------------------------------------------------------------


def _close(world):
    with engine.begin() as conn:
        conn.execute(text("UPDATE workspaces SET deleted_at = now() WHERE id = :id"), {"id": world.workspace})


def _exists(world):
    with engine.connect() as conn:
        return conn.execute(text("SELECT 1 FROM workspaces WHERE id = :id"), {"id": world.workspace}).scalar() == 1


@pytest.mark.parametrize("whom", [None, "customer-7"])
def test_a_purge_waits_and_nothing_is_erased(db, world, no_other_store, whom):
    row, hold = _row(db, world), _hold(db, world, whom)
    _close(world)
    for _ in range(2):
        result = workspace_purge.purge_workspace_sync(uuid.UUID(world.workspace))
        assert result.skipped_reason == "under_legal_hold" and no_other_store == []
    assert _left(db, [row]) == [row] and len(_waiting(db, kind="workspace")) == 1
    assert _lift(db, world, hold)["done"] == 1
    assert not _exists(world) and _left(db, [row]) == [] and _waiting(db) == []
    assert db.query(LegalHold).filter_by(workspace_id=world.workspace).count() == 0


def test_a_hold_that_comes_during_a_purge_keeps_the_rows(db, world, monkeypatch):
    row = _row(db, world)
    _close(world)
    monkeypatch.setattr(workspace_purge, "_purge_external_stores", lambda *_: bool(_hold(db, world)))
    assert workspace_purge.purge_workspace_sync(uuid.UUID(world.workspace)).skipped_reason == "under_legal_hold"
    assert _exists(world) and _left(db, [row]) == [row]


def test_nothing_closes_a_held_log(db, world):
    row = _row(db, world, days=3)
    _hold(db, world, "customer-7")
    with pytest.raises(legal_holds.UnderLegalHold):
        close_workspace(db, world.workspace)
    with pytest.raises(legal_holds.UnderLegalHold):
        workspace_purge.purge_built_artifacts(db, uuid.UUID(world.workspace), wipe_s3=False)
    db.rollback()
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM workspace_members WHERE workspace_id = :id"), {"id": world.workspace})
        conn.execute(text("DELETE FROM workspaces WHERE id = :id"), {"id": world.workspace})
    tidy(db)
    assert _left(db, [row]) == [row]


def test_the_daily_check_does_not_erase_a_deleted_account_from_a_held_log(db, world):
    with engine.begin() as conn:
        gone = conn.execute(text("INSERT INTO users (email, username) VALUES ('g@example.com', 'g') RETURNING id")).scalar_one()
    row = _row(db, world, days=3, by=gone)
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM users WHERE id = :id"), {"id": gone})
    hold = _hold(db, world, "customer-7")
    tidy(db)
    db.expire_all()
    assert db.get(AuditLog, row).user_id == gone
    _lift(db, world, hold)
    tidy(db)
    db.expire_all()
    assert db.get(AuditLog, row).user_id is None


def test_a_workspace_that_was_opened_again_is_not_purged_later(db, world):
    hold = _hold(db, world)
    _close(world)
    workspace_purge.purge_workspace_sync(uuid.UUID(world.workspace))
    with engine.begin() as conn:
        conn.execute(text("UPDATE workspaces SET deleted_at = NULL WHERE id = :id"), {"id": world.workspace})
    assert _lift(db, world, hold)["done"] == 1 and _exists(world) and _waiting(db) == []


def test_erasing_a_held_workspace_closes_it_and_says_that_it_waits(db, world, no_other_store):
    from api.gdpr import erasure_answer

    hold = _hold(db, world)
    result = gdpr_service.erase_workspace(db, world.workspace, requested_by=f"user:{world.person}")
    answer = erasure_answer([result])
    assert answer.status_code == 202 and result["held"] and no_other_store == []
    with engine.connect() as conn:
        assert conn.execute(text("SELECT deleted_at FROM workspaces WHERE id = :id"), {"id": world.workspace}).scalar()
    failed = {**result, "held": False}
    with pytest.raises(HTTPException):
        erasure_answer([result, failed])
    assert _lift(db, world, hold)["done"] == 1 and not _exists(world)


def test_the_daily_purge_of_products_does_not_fail_for_a_hold(db, world, monkeypatch):
    import asyncio

    _hold(db, world)
    _close(world)
    monkeypatch.setattr(product_purge, "_due", lambda _db: [world.workspace])
    asyncio.run(product_purge.purge_closed(None))
    assert _exists(world)


def _leaves(monkeypatch, world, deleted):
    """``world``'s owner has no other workspace, and a purge deletes the person."""
    with engine.begin() as conn:
        conn.execute(text("UPDATE workspaces SET owner_id = :p WHERE id = :id"), {"p": world.person, "id": world.workspace})
    monkeypatch.setattr(workspace_purge.editions, "current",
                        lambda: type("Edition", (), {"last_workspace_purge_deletes_person": True})())
    monkeypatch.setattr(workspace_purge, "_resolve_owner_clerk_id", lambda *_: "user_1")

    async def delete(clerk_id):
        deleted.append(clerk_id)
        return True

    monkeypatch.setattr(workspace_purge, "_delete_clerk_user", delete)


def _account(world):
    with engine.connect() as conn:
        return conn.execute(text("SELECT email FROM users WHERE id = :id"), {"id": world.person}).scalar()


def test_an_account_stays_while_another_workspace_holds_them(db, world, other, monkeypatch):
    deleted = []
    _leaves(monkeypatch, world, deleted)
    row = _row(db, other, by=world.person)
    hold = _hold(db, other, world.email)
    _close(world)
    assert workspace_purge.purge_workspace_sync(uuid.UUID(world.workspace)).workspace_row_deleted
    assert _account(world) == world.email and deleted == []
    assert _lift(db, other, hold)["done"] == 1
    db.expire_all()
    assert _account(world) is None and deleted == ["user_1"] and db.get(AuditLog, row).user_id is None


def test_a_workspace_they_were_never_in_cannot_keep_their_account(db, world, other, monkeypatch):
    deleted = []
    _leaves(monkeypatch, world, deleted)
    _hold(db, other, world.email)
    _close(world)
    workspace_purge.purge_workspace_sync(uuid.UUID(world.workspace))
    assert _account(world) is None and deleted == ["user_1"] and _waiting(db) == []


def test_an_account_that_joined_again_is_not_deleted(db, world, other, monkeypatch):
    deleted = []
    _leaves(monkeypatch, world, deleted)
    _row(db, other, by=world.person)
    hold = _hold(db, other, world.email)
    _close(world)
    workspace_purge.purge_workspace_sync(uuid.UUID(world.workspace))
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO workspace_members (workspace_id, user_id, role, is_active) VALUES (:w, :u, 'viewer', true)"),
                     {"w": other.workspace, "u": world.person})
    assert _lift(db, other, hold)["done"] == 1 and _account(world) == world.email and deleted == []


# --- an end user ----------------------------------------------------------------------------------------------------


def test_an_end_users_erasure_waits(db, world, monkeypatch):
    import asyncio

    from core.models.end_users import EndUser
    from services import end_user_memory

    record = EndUser(workspace_id=uuid.UUID(world.workspace), end_user_id="site-7")
    db.add(record)
    db.commit()
    hold = _hold(db, world, "site-7")
    answer = asyncio.run(end_user_memory.erase(db, world.workspace, "site-7"))
    assert answer["held"] is True and answer["erased"] is False
    done = []

    async def erase(_db, _ws, end_user_id, reference=None):
        done.append((end_user_id, reference))
        return {"erased": True}

    monkeypatch.setattr(end_user_memory, "erase", erase)
    assert _lift(db, world, hold)["done"] == 1 and done == [("site-7", answer["reference"])]
    db.delete(record)
    db.commit()


# --- the routes -----------------------------------------------------------------------------------------------------


@pytest.fixture
def api(world):
    return signed_in_api(as_person(world), router, sign_in=get_request_context_hybrid)


@pytest.fixture
def signed_in_lately(monkeypatch):
    monkeypatch.setattr("core.auth.step_up.check_step_up", lambda *_: None)


def test_an_admin_places_and_lifts_a_hold(world, api, signed_in_lately):
    placed = api.post(HOLDS, json={"person": " customer-7 ", "reason": WHY})
    assert placed.status_code == 201, placed.text
    assert (placed.json()["covers"], placed.json()["person"]) == ("person", "customer-7")
    listed = api.get(HOLDS).json()
    assert [each["reason"] for each in listed["holds"]] == [WHY] and listed["retention"]["days"] == 365
    lift = f"{HOLDS}/{placed.json()['id']}/lift"
    assert api.post(lift).json()["lifted_at"] and api.post(lift).status_code == 404
    said = [(row.action, row.user_id, row.details) for row in world.rows() if row.action.startswith("audit:hold")]
    assert said == [("audit:hold_placed", world.person, {"covers": "person"}), ("audit:hold_lifted", world.person, {"covers": "person"})]


@pytest.mark.parametrize("body", [{}, {"reason": "  "}, {"reason": WHY, "person": " "}, {"reason": WHY, "until": "2027"}])
def test_a_hold_needs_a_reason(api, signed_in_lately, body):
    assert api.post(HOLDS, json=body).status_code == 422


def test_a_window_is_never_shorter_than_the_installs(world, api, signed_in_lately):
    assert api.put(WINDOW, json={"days": 200, "reason": WHY}).status_code == 422
    assert api.put(WINDOW, json={"days": 400}).status_code == 422
    assert api.put(WINDOW, json={"days": 36500, "reason": WHY}).status_code == 422
    assert api.put(WINDOW, json={"days": 730, "reason": WHY}).json()["days"] == 730
    assert api.put(WINDOW, json={"days": None}).json()["own_days"] is None


def test_every_change_asks_for_a_recent_sign_in():
    for each in (*router.routes, *operator_router.routes):
        asked = [d for d in each.dependant.dependencies if getattr(d.call, STEP_UP_MARKER_ATTR, None)]
        assert bool(asked) is (each.methods != {"GET"}), each.path
    assert getattr(STEP_UP, STEP_UP_MARKER_ATTR) == config.STEP_UP_MAX_AGE_MINUTES


def test_one_workspace_cannot_lift_anothers_hold(db, world, other, api, signed_in_lately):
    hold = _hold(db, other)
    assert api.post(f"{HOLDS}/{hold}/lift").status_code == 404
    assert api.get(HOLDS).json()["holds"] == []


def test_the_operator_lifts_the_hold_of_a_closed_workspace(db, world, signed_in_lately):
    hold = _hold(db, world)
    _close(world)
    workspace_purge.purge_workspace_sync(uuid.UUID(world.workspace))
    with committed_world() as elsewhere:
        operator = as_person(elsewhere)
        assert signed_in_api(operator, operator_router, sign_in=get_request_context_hybrid).get(
            f"/api/admin/workspaces/{world.workspace}/legal-holds").status_code == 403
        operator = replace(operator, user=UserContext(id=elsewhere.email, email=elsewhere.email, system_role="super_admin"))
        api = signed_in_api(operator, operator_router, sign_in=get_request_context_hybrid)
        base = f"/api/admin/workspaces/{world.workspace}/legal-holds"
        assert [each["what"] for each in api.get(base).json()["waiting"]] == ["workspace"]
        assert api.post(f"{base}/{hold}/lift").status_code == 200  # the test client waits for the background work
        assert not _exists(world)
        assert api.post(f"/api/admin/workspaces/{uuid.uuid4()}/legal-holds", json={"reason": WHY}).status_code == 404


def test_the_operators_hold_is_theirs_to_lift(db, world, api, signed_in_lately):
    hold = legal_holds.place(db, world.workspace, reason=WHY, whom=world.email, placed_by=None, by_operator=True).id
    (shown,) = api.get(HOLDS).json()["holds"]
    assert shown["by_operator"] and world.email not in str(shown) and WHY not in str(shown)
    assert api.post(f"{HOLDS}/{hold}/lift").status_code == 404
    assert legal_holds.lift(db, world.workspace, hold, lifted_by=None, by_operator=True)


def test_a_hold_on_a_workspace_that_was_deleted_some_other_way_can_be_lifted(db, world):
    row, hold = _row(db, world, days=3), _hold(db, world)
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM workspace_members WHERE workspace_id = :w"), {"w": world.workspace})
        conn.execute(text("DELETE FROM workspaces WHERE id = :w"), {"w": world.workspace})
    tidy(db)
    assert _left(db, [row]) == [row]
    _lift(db, world, hold)
    tidy(db)
    assert _left(db, [row]) == [] and world.rows() == []


def test_the_holds_go_with_the_workspace(db, world):
    _lift(db, world, _hold(db, world))
    set_window(db, world.workspace, 730, reason=WHY, set_by=None)
    close_workspace(db, world.workspace)
    db.commit()
    left = db.execute(text("SELECT (SELECT count(*) FROM legal_holds WHERE workspace_id = :ws) + "
                           "(SELECT count(*) FROM audit_windows WHERE workspace_id = :ws)"), {"ws": world.workspace}).scalar()
    assert left == 0
    with engine.begin() as conn:
        remove_workspace_audit(conn, world.workspace)


def test_the_migration_makes_what_the_models_declare():
    from tests.test_prd313_w2_migrations import _load

    def shape(conn):
        tables = "('legal_holds', 'waiting_erasures', 'audit_windows')"
        return [conn.execute(text(statement)).all() for statement in (
            f"SELECT table_name, column_name, data_type, is_nullable FROM information_schema.columns WHERE table_name IN {tables} ORDER BY 1, 2",
            f"SELECT indexdef FROM pg_indexes WHERE tablename IN {tables} ORDER BY 1",
            f"SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint WHERE conrelid::regclass::text IN {tables} "
            "AND contype <> 'n' ORDER BY 1")]

    with engine.connect() as conn:
        transaction = conn.begin()
        migration, declared = _load("prd313_w3_legal_holds_20261222", conn), shape(conn)
        migration.upgrade()
        assert shape(conn) == declared and len(declared[1]) == 6
        migration.downgrade()
        assert shape(conn) == [[], [], []]
        migration.upgrade()
        assert shape(conn) == declared
        transaction.rollback()
