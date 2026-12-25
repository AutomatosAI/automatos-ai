"""PRD-313 US-201 — erasure and deletion: a deleted workspace's rows go and a receipt stays, an erased person is
in no row and no number links theirs, a reset keeps the trail, and an export still holds it."""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from core.database.database import SessionLocal, engine
from core.workspaces.audit import AuditLog, AuditService
from core.workspaces.audit_maintenance import SETTING, maintenance
from core.workspaces.audit_receipts import AuditReceipt
from services import gdpr_service, workspace_purge
from services.audit_erasure import STILL_A_MEMBER, close_workspace, erase_person, erase_subject, tidy
from services.audit_names import Named
from tests.helpers_audit_rows import remove_audit_rows, remove_workspace_audit
from tests.helpers_prd313 import committed_world

REFERENCE = "ref-1"


@pytest.fixture
def world():
    with committed_world() as made:
        yield made


@pytest.fixture
def db(world):
    with Session(bind=engine) as session:
        yield session


@pytest.fixture
def other(world):
    """A colleague in the same workspace."""
    email = f"other-{uuid.uuid4().hex[:10]}@example.com"
    with engine.begin() as conn:
        person = conn.execute(text("INSERT INTO users (email, username, name) VALUES (:e, :e, 'Ben Okoro') RETURNING id"),
                              {"e": email}).scalar_one()
    yield person, email
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM users WHERE id = :id"), {"id": person})


def _row(db, world, action="agent:updated", by=None, **fields):
    row = AuditService(db).save(world.workspace, by, action, **{"resource_type": "agent", **fields})
    db.expire_all()
    return row.id


def _read(db, row_id):
    db.expire_all()
    return db.get(AuditLog, row_id)


def _receipts(db, workspace, kind=None):
    found = db.query(AuditReceipt).filter(AuditReceipt.workspace_id == workspace)
    return (found.filter(AuditReceipt.kind == kind) if kind else found).order_by(AuditReceipt.created_at).all()


# --- a person ---------------------------------------------------------------------------------------


def test_the_rows_they_made_say_what_happened_and_not_who(db, world, other):
    ben, _ = other
    theirs = _row(db, world, by=ben, resource_id=7, resource_name="Ada", details={"changed": ["name"]},
                  ip_address="203.0.113.9", user_agent="a browser")
    mine = _row(db, world, by=world.person, resource_id=7, resource_name="Ada", ip_address="203.0.113.8")
    assert erase_person(db, ben, reference=REFERENCE) == {"rows_they_made": 1, "rows_that_named_them": 0, "rows_held": 0}
    db.commit()
    row = _read(db, theirs)
    assert (row.user_id, row.ip_address, row.user_agent, row.actor_erased) == (None, None, None, True)
    assert (row.actor_type, row.action, row.resource_name, row.details) == ("user", "agent:updated", "Ada", {"changed": ["name"]})
    assert row.content_erased is False and row.created_at is not None
    assert (_read(db, mine).user_id, _read(db, mine).ip_address) == (world.person, "203.0.113.8")


@pytest.mark.parametrize("fields", [
    {"action": "invitation:created", "resource_type": "invitation", "details": {"email": "{EMAIL}", "role": "member"}},
    {"action": "system_role:changed", "resource_type": "user", "resource_id": "{id}"},
    {"action": "member:added_from_waiting", "resource_type": "member", "resource_id": "{id}"},
    {"action": "member:removed", "resource_type": "member", "details": {"removed_user_id": "#id"}},
    {"action": "room:member_added", "resource_type": "room", "details": {"member": {"type": "user", "id": "#id"}}},
    {"action": "room:member_left", "resource_type": "room", "details": {"newOwnerUserId": "#id"}},
    {"action": "task:updated", "resource_type": "task", "details": {"after": {"owner_user_id": "#id"}}},
    {"action": "task:updated", "resource_type": "task", "details": {"asked_by": "user:{id}"}},
    {"action": "member:updated", "resource_type": "member", "resource_name": "Ben Okoro"},
    {"action": "agent:updated", "details": {"reviewer": "#id"}},
    {"action": "agent:updated", "details": {"owner": {"from": "Ben Okoro", "to": None}}},
    {"action": "document:created", "resource_type": "document", "resource_name": "CV of {email}.pdf"},
])
def test_a_row_that_names_them_loses_what_it_says(db, world, other, fields):
    ben, email = other

    def filled(value):
        if isinstance(value, dict):
            return {k: filled(v) for k, v in value.items()}
        if value == "#id":
            return ben
        return value.format(id=ben, email=email, EMAIL=email.upper()) if isinstance(value, str) else value

    _row(db, world, by=ben)  # a name counts where they have been
    row_id = _row(db, world, by=world.person, **filled(fields))
    assert erase_person(db, ben)["rows_that_named_them"] == 1
    db.commit()
    row = _read(db, row_id)
    assert (row.resource_id, row.resource_name, row.details, row.content_erased) == (None, None, {}, True)
    assert (row.user_id, row.actor_erased, row.action) == (world.person, False, fields["action"])


@pytest.mark.parametrize("fields", [
    {"resource_id": "{id}", "resource_name": "Ada"},                                    # an agent with that number
    {"details": {"agent_id": "#id", "changed": ["name"]}},
    {"details": {"member": {"type": "agent", "id": "#id"}}},
    {"resource_name": "Ben Okoro"},                                                     # an agent called that
    {"details": {"name": "Ben Okoro"}},
    {"details": {"max_users": "#id", "retry_limit_per_user": "#id", "ruby": "#id"}},      # a limit, not an account
    {"details": {"email": "not{email}"}},                                                # someone else's address
    {"details": {"email": "{email}.au"}},
    {"details": {"note": "ben okoro"}},                                                 # a name where none is expected
    {"details": {"after": {"count": "#id"}}},
])
def test_a_row_about_something_else_is_left_alone(db, world, other, fields):
    ben, email = other
    text_of = json.dumps(fields).replace('"#id"', str(ben)).replace("{id}", str(ben)).replace("{email}", email)
    row_id = _row(db, world, by=world.person, **json.loads(text_of))
    erase_person(db, ben)
    db.commit()
    assert _read(db, row_id).content_erased is False


def test_a_name_counts_only_where_they_were(db, world, other):
    ben, _ = other
    with committed_world() as elsewhere:
        _row(db, world, by=ben)
        said = {"details": {"owner": "Ben Okoro"}}
        here, there = _row(db, world, by=world.person, **said), _row(db, elsewhere, by=elsewhere.person, **said)
        erase_person(db, ben)
        db.commit()
        assert [_read(db, row).content_erased for row in (here, there)] == [True, False]


@pytest.mark.parametrize("name", ['Dana "DJ" Lee', "A\\B_100%", "Éloïse Đặng"])
def test_a_name_is_found_however_the_database_writes_it(db, world, other, name):
    ben, _ = other
    db.execute(text("UPDATE users SET name = :name WHERE id = :id"), {"name": name, "id": ben})
    _row(db, world, by=ben)
    row = _row(db, world, by=world.person, details={"owner_name": name})
    erase_person(db, ben)
    db.commit()
    assert _read(db, row).content_erased is True


def test_a_membership_that_ended_does_not_link_their_rows(db, world, other):
    ben, _ = other
    membership = str(uuid.uuid4())
    joined = _row(db, world, "member:role_changed", world.person, resource_type="member", resource_id=membership)
    gone = _row(db, world, "member:removed", world.person, resource_type="member", resource_id=membership,
                details={"removed_user_id": ben})
    erase_person(db, ben)
    db.commit()
    assert [_read(db, row).resource_id for row in (joined, gone)] == [None, None]


def test_the_receipt_says_how_many_and_never_who(db, world, other):
    ben, email = other
    _row(db, world, by=ben)
    _row(db, world, by=ben, details={"email": email})
    erase_person(db, ben, reference=REFERENCE)
    db.commit()
    (receipt,) = _receipts(db, world.workspace)
    assert receipt.kind == "person_erased"
    assert receipt.body == {"reference": REFERENCE, "rows_they_made": 2, "rows_that_named_them": 1}


def test_a_customer_is_erased_from_this_workspace_only(db, world):
    with committed_world() as elsewhere:
        named = {"resource_type": "customer", "resource_id": "9141", "details": {"customer_id": 9141}}
        here, there = _row(db, world, "customer:updated", **named), _row(db, elsewhere, "customer:updated", **named)
        agent = _row(db, world, resource_id="9141")
        assert erase_subject(db, world.workspace, "9141", reference=REFERENCE)["rows_that_named_them"] == 1
        db.commit()
        assert [_read(db, row).content_erased for row in (here, there, agent)] == [True, False, False]


@pytest.mark.parametrize("asked", ["Ada", "agent:updated", "agent-uuid-0001", "performance"])
def test_an_admin_cannot_wipe_a_things_trail_by_calling_it_a_customer(db, world, asked):
    row = _row(db, world, by=world.person, resource_id="agent-uuid-0001", resource_name="Ada",
               details={"changed": ["performance"], "subject_type": "agent:updated", "subject_id": asked})
    assert erase_subject(db, world.workspace, asked, reference=REFERENCE)["rows_that_named_them"] == 0
    db.commit()
    assert _read(db, row).content_erased is False


@pytest.mark.parametrize("details", [
    {"end_user_id": "Player-7"}, {"member": {"type": "end_user", "id": "Player-7"}}, {"asked_by": "end_user:Player-7"},
    {"subject": "Player-7"}, {"customers": ["Player-6", "Player-7"]},
])
def test_an_end_user_is_found_by_the_sites_own_id(db, world, details):
    row = _row(db, world, details=details)
    assert erase_subject(db, world.workspace, "Player-7", reference=REFERENCE)["rows_that_named_them"] == 1
    db.commit()
    assert _read(db, row).details == {}


def test_an_admin_cannot_wipe_a_members_trail(db, world):
    mine = _row(db, world, by=world.person)
    answer = erase_subject(db, world.workspace, world.email, reference=REFERENCE)
    db.commit()
    assert answer["kept"] == STILL_A_MEMBER and _read(db, mine).user_id == world.person


def test_somebody_who_has_left_is_erased_by_their_address(db, world, other):
    ben, email = other
    row = _row(db, world, by=ben)
    assert erase_subject(db, world.workspace, email.upper(), reference=REFERENCE)["rows_they_made"] == 1
    db.commit()
    assert _read(db, row).user_id is None


def test_every_id_in_a_request_is_looked_for(db, world, other):
    ben, email = other
    rows = [_row(db, world, by=ben), _row(db, world, details={"customer_id": "customer-9"}), _row(db, world, by=world.person)]
    answer = erase_subject(db, world.workspace, email, "customer-9", world.email, reference=REFERENCE)
    db.commit()
    assert answer == {"rows_they_made": 1, "rows_that_named_them": 1, "rows_held": 0, "kept": STILL_A_MEMBER}
    assert [(row.actor_erased, row.content_erased) for row in (_read(db, each) for each in rows)] == [
        (True, False), (False, True), (False, False)]


def test_a_connectors_own_number_is_not_a_customers(db, world):
    row = _row(db, world, resource_type="connector", details={"external_id": "4242", "kind": "jira"})
    assert erase_subject(db, world.workspace, "4242", reference=REFERENCE)["rows_that_named_them"] == 0
    assert _read(db, row).content_erased is False


def test_a_row_for_a_workspace_that_does_not_exist_is_refused(db):
    assert AuditService(db).save(str(uuid.uuid4()), None, "agent:created") is None
    AuditService(db).add(str(uuid.uuid4()), None, "agent:created")
    with pytest.raises(IntegrityError):
        db.commit()
    db.rollback()


def test_the_request_is_recorded_without_the_name(db, world, monkeypatch):
    monkeypatch.setattr(gdpr_service, "_erase_field_memory", lambda *_: 0)
    monkeypatch.setattr(gdpr_service, "_erase_durable_memory", lambda *_: 0)
    _row(db, world, "customer:updated", resource_type="customer", resource_id="customer-77")
    answer = gdpr_service.erase_data_subject(db, workspace_id=world.workspace, subject_id="customer-77",
                                             requested_by=f"user:{world.person}")
    assert answer["audit_log"]["rows_that_named_them"] == 1
    (row,) = world.rows("gdpr:erasure")
    (receipt,) = _receipts(db, world.workspace)
    assert (row.resource_name, row.details["reference"], receipt.body["reference"]) == (answer["reference"],) * 3
    assert "customer-77" not in json.dumps([[r.resource_id, r.resource_name, r.details] for r in world.rows()])


def test_an_erasure_that_could_not_change_the_log_says_so(db, world, monkeypatch):
    monkeypatch.setattr(gdpr_service, "_erase_field_memory", lambda *_: 0)
    monkeypatch.setattr(gdpr_service, "_erase_durable_memory", lambda *_: 0)
    monkeypatch.setattr(gdpr_service.audit_erasure, "erase_subject", lambda *_a, **_k: 1 / 0)
    answer = gdpr_service.erase_data_subject(db, workspace_id=world.workspace, subject_id="customer-77", requested_by="a-webhook")
    assert "audit_log" in [gap["store"] for gap in answer["gaps"]]
    assert world.rows("gdpr:erasure")[0].details["gaps"] == ["sql", "audit_log"]


# --- a workspace ------------------------------------------------------------------------------------


@pytest.fixture
def purge(world, monkeypatch):
    """The purge, with nothing outside the database to delete."""
    monkeypatch.setattr(workspace_purge, "_purge_external_stores", lambda *_: True)
    monkeypatch.setattr(workspace_purge, "_invalidate_workspace_caches", lambda *_: None)

    def run():
        with engine.begin() as conn:
            conn.execute(text("UPDATE workspaces SET deleted_at = now() WHERE id = :id"), {"id": world.workspace})
        return workspace_purge.purge_workspace_sync(uuid.UUID(world.workspace))

    return run


def test_a_deleted_workspace_leaves_a_receipt_and_no_rows(db, world, purge):
    _row(db, world, by=world.person)
    erase_person(db, -1)
    _row(db, world, by=world.person)
    db.commit()
    result = purge()
    assert result.workspace_row_deleted, result.to_dict()
    assert result.rows_deleted["audit_logs"] == 2 and world.rows() == []
    (receipt,) = _receipts(db, world.workspace)
    assert receipt.kind == "workspace_closed" and receipt.body["rows"] == 2
    assert receipt.body["first_row_at"] <= receipt.body["last_row_at"]
    assert set(receipt.body) <= {"rows", "first_row_at", "last_row_at", "last_seal"}  # nothing about anybody


def test_a_purge_that_fails_keeps_the_rows(db, world, purge, monkeypatch):
    _row(db, world, by=world.person)
    monkeypatch.setattr(workspace_purge, "close_workspace", lambda *_: 1 / 0)
    assert purge().workspace_row_deleted is False
    assert len(world.rows()) == 1 and _receipts(db, world.workspace) == []


def test_the_owner_who_leaves_with_it_is_erased_from_other_logs(db, world, purge, monkeypatch):
    with committed_world() as elsewhere:
        row = _row(db, elsewhere, by=world.person, details={"email": world.email})
        with engine.begin() as conn:
            conn.execute(text("UPDATE workspaces SET owner_id = :p WHERE id = :id"), {"p": world.person, "id": world.workspace})
        monkeypatch.setattr(workspace_purge, "_owner_has_nothing_left", lambda *_: True)
        monkeypatch.setattr(workspace_purge, "_resolve_owner_clerk_id", lambda *_: None)
        assert purge().rows_deleted["users"] == 1
        found = _read(db, row)
        assert (found.user_id, found.details, found.actor_erased, found.content_erased) == (None, {}, True, True)


def test_a_reset_keeps_the_trail(db, world):
    row = _row(db, world, by=world.person)
    workspace_purge.purge_built_artifacts(db, uuid.UUID(world.workspace), wipe_s3=False)
    db.commit()
    assert _read(db, row).user_id == world.person


def test_an_export_holds_the_log_and_its_receipts(db, world):
    _row(db, world, by=world.person)
    tables, _ = gdpr_service._export_sql_tables(db, world.workspace)
    assert [row["action"] for row in tables["audit_logs"]] == ["agent:updated"] and "audit_receipts" in tables


# --- the daily check --------------------------------------------------------------------------------


def test_the_daily_check_finds_what_was_deleted_some_other_way(db, world):
    later = datetime.now(timezone.utc) + timedelta(days=2)
    gone, nobody = str(uuid.uuid4()), 2_000_000_000
    db.execute(text("INSERT INTO audit_logs (workspace_id, actor_type, action) VALUES (:ws, 'system', 'agent:created')"),
               {"ws": gone})
    db.commit()
    orphan = _row(db, world, by=nobody, details={"removed_user_id": nobody})
    kept = _row(db, world, by=world.person)
    try:
        assert tidy(db)["workspaces"] == 0  # not settled yet
        done = tidy(db, now=later)
        assert done["workspaces"] >= 1 and done["people"] >= 1
        assert db.query(AuditLog).filter(AuditLog.workspace_id == gone).count() == 0
        assert [each.kind for each in _receipts(db, gone)] == ["workspace_closed"]
        assert (_read(db, orphan).user_id, _read(db, orphan).content_erased) == (None, True)
        assert _read(db, kept).user_id == world.person
    finally:
        remove_workspace_audit(db, gone)
        db.commit()


def test_a_workspace_with_no_rows_needs_no_receipt(db, world):
    remove_audit_rows(db, "workspace_id = CAST(:ws AS uuid)", ws=world.workspace)
    assert close_workspace(db, world.workspace) == 0 and _receipts(db, world.workspace) == []


def test_the_setting_ends_with_its_block_and_its_transaction(db):
    said = text("SELECT current_setting(:name, true)")
    with maintenance(db, "erasure"):
        assert db.execute(said, {"name": SETTING}).scalar() == "erasure"
    assert not db.execute(said, {"name": SETTING}).scalar()
    with pytest.raises(ZeroDivisionError), maintenance(db, "retention"):
        raise ZeroDivisionError
    db.rollback()
    assert not db.execute(said, {"name": SETTING}).scalar()
    with pytest.raises(ValueError), maintenance(db, "tidying"):
        pass
    with SessionLocal() as another:
        assert not another.execute(said, {"name": SETTING}).scalar()


def test_nobody_is_named_by_an_empty_identity():
    row = {"workspace_id": None, "action": "a", "resource_type": "user", "resource_id": "1", "resource_name": "", "details": {"name": "", "user_id": None}}
    assert Named().is_in(row) is False
