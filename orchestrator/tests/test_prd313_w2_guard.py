"""PRD-313 US-203 — on a real PostgreSQL: an audit row cannot be changed, deleted or truncated, except by the two
jobs that say so, each for its own work. The paths that may are in ``test_prd313_w2_erasure.py`` and
``test_prd313_w2_retention.py``, which run with the guard on."""
from __future__ import annotations

import uuid

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session

from core.database.database import engine
from core.models.credentials import Credential, CredentialAuditLog, CredentialType
from core.workspaces.audit import AuditLog, AuditService
from core.workspaces.audit_guard import ERASABLE
from core.workspaces.audit_maintenance import ERASURE, RETENTION, maintenance
from core.workspaces.audit_receipts import give_receipt
from tests.helpers_audit_rows import remove_workspace_audit
from tests.helpers_prd313 import committed_world

REFUSED = "refused: an audit row is written once"
EVERY_ROW = {
    "UPDATE": "UPDATE {table} SET created_at = created_at WHERE workspace_id = CAST(:ws AS uuid)",
    "DELETE": "DELETE FROM {table} WHERE workspace_id = CAST(:ws AS uuid)",
    "TRUNCATE": "TRUNCATE {table}",
}


@pytest.fixture
def world():
    with committed_world() as made:
        yield made


@pytest.fixture
def db(world):
    with Session(bind=engine) as session:
        AuditService(session).add(world.workspace, world.person, "agent:updated", resource_type="agent",
                                  resource_id=7, resource_name="Ada", details={"changed": ["name"]})
        give_receipt(session, "rows_expired", world.workspace, rows=1)
        session.commit()
        yield session


def _refused(db, statement, **params):
    with pytest.raises(DBAPIError, match=REFUSED), db.begin_nested():
        db.execute(text(statement), params)


@pytest.mark.parametrize("table", ["audit_logs", "audit_receipts"])
@pytest.mark.parametrize("operation", EVERY_ROW)
def test_a_row_cannot_be_changed_or_removed(db, world, table, operation):
    statement = EVERY_ROW[operation].format(table=table)
    params = {} if operation == "TRUNCATE" else {"ws": world.workspace}
    _refused(db, statement, **params)
    if operation == "TRUNCATE":
        for purpose in (ERASURE, RETENTION):
            with maintenance(db, purpose):
                _refused(db, statement)


def test_the_orm_cannot_either(db, world):
    row = db.query(AuditLog).filter_by(workspace_id=world.workspace).one()
    row.details = {"changed": []}
    with pytest.raises(DBAPIError, match=REFUSED):
        db.commit()
    db.rollback()
    db.delete(row)
    with pytest.raises(DBAPIError, match=REFUSED):
        db.commit()


def test_retention_deletes_and_never_edits(db, world):
    with maintenance(db, RETENTION):
        _refused(db, "UPDATE audit_logs SET user_id = NULL WHERE workspace_id = CAST(:ws AS uuid)", ws=world.workspace)
        assert db.execute(text(EVERY_ROW["DELETE"].format(table="audit_logs")), {"ws": world.workspace}).rowcount == 1
    db.rollback()


def test_an_erasure_changes_only_what_can_point_to_a_person(db, world):
    kept = {column.name for column in AuditLog.__table__.columns} - set(ERASABLE)
    assert kept == {"id", "workspace_id", "actor_type", "action", "resource_type", "created_at",
                    "event_id", "actor_digest", "content_digest", "key_id", "signature"}
    other = {"id": "id + 1000000", "workspace_id": "gen_random_uuid()", "actor_type": "'agent'", "action": "'agent:created'",
             "resource_type": "NULL", "created_at": "now()", "event_id": "gen_random_uuid()",
             **dict.fromkeys(("actor_digest", "content_digest", "key_id", "signature"), "'0'")}
    with maintenance(db, ERASURE):
        for column, value in other.items():
            _refused(db, f"UPDATE audit_logs SET {column} = {value} WHERE workspace_id = CAST(:ws AS uuid)", ws=world.workspace)
        _refused(db, "UPDATE audit_receipts SET body = '{}' WHERE workspace_id = CAST(:ws AS uuid)", ws=world.workspace)
        emptied = db.execute(text("UPDATE audit_logs SET user_id = NULL, details = '{}', content_erased = true "
                                  "WHERE workspace_id = CAST(:ws AS uuid)"), {"ws": world.workspace})
        assert emptied.rowcount == 1
    db.rollback()


@pytest.mark.parametrize("filled", [
    "user_id = 999", "details = '{\"forged\": true}'", "resource_id = 'another'", "ip_address = '203.0.113.1'",
])
def test_an_erasure_empties_and_never_fills(db, world, filled):
    with maintenance(db, ERASURE), pytest.raises(DBAPIError, match="it may empty"), db.begin_nested():
        db.execute(text(f"UPDATE audit_logs SET {filled} WHERE workspace_id = CAST(:ws AS uuid)"), {"ws": world.workspace})
    db.rollback()


def test_an_erased_row_cannot_be_called_whole_again(db, world):
    with maintenance(db, ERASURE):
        db.execute(text("UPDATE audit_logs SET user_id = NULL, actor_erased = true WHERE workspace_id = CAST(:ws AS uuid)"),
                   {"ws": world.workspace})
        with pytest.raises(DBAPIError, match="it may empty"), db.begin_nested():
            db.execute(text("UPDATE audit_logs SET actor_erased = false WHERE workspace_id = CAST(:ws AS uuid)"),
                       {"ws": world.workspace})
    db.rollback()


def test_the_permission_ends_with_the_job(db, world):
    deleting = EVERY_ROW["DELETE"].format(table="audit_logs")
    with maintenance(db, RETENTION):
        pass
    _refused(db, deleting, ws=world.workspace)
    with pytest.raises(ZeroDivisionError), maintenance(db, RETENTION):
        raise ZeroDivisionError
    _refused(db, deleting, ws=world.workspace)  # the same transaction goes on
    with maintenance(db, ERASURE):
        with maintenance(db, RETENTION):
            pass
        assert db.execute(text("SELECT current_setting('automatos.audit_maintenance')")).scalar() == ERASURE


def test_the_permission_ends_with_the_transaction():
    """On a pooled connection the next request must not find it."""
    said = text("SELECT current_setting('automatos.audit_maintenance', true)")
    with engine.connect() as conn:
        block = maintenance(conn, RETENTION)
        block.__enter__()
        assert conn.execute(said).scalar() == RETENTION
        conn.commit()  # inside the block, which no caller does: the setting must not outlive it
        assert not conn.execute(said).scalar()
        conn.rollback()


def test_deleting_a_workspace_and_a_person_still_works(db, world):
    with committed_world() as gone:
        AuditService(db).save(gone.workspace, gone.person, "agent:updated")
        with engine.begin() as conn:
            conn.execute(text("DELETE FROM workspace_members WHERE workspace_id = :id"), {"id": gone.workspace})
            conn.execute(text("DELETE FROM workspaces WHERE id = :id"), {"id": gone.workspace})
            conn.execute(text("DELETE FROM users WHERE id = :id"), {"id": gone.person})
        assert len(gone.rows()) == 1
        with engine.begin() as conn:
            remove_workspace_audit(conn, gone.workspace)


def test_deleting_a_credential_keeps_its_own_log(db, world):
    kind = CredentialType(name=f"prd313_{uuid.uuid4().hex[:8]}", display_name="Test", category="api", schema_definition={})
    db.add(kind)
    db.flush()
    credential = Credential(name="prd313-guard", credential_type_id=kind.id, workspace_id=world.workspace, encrypted_data="x")
    db.add(credential)
    db.flush()
    logged = CredentialAuditLog(credential_id=credential.id, action="accessed", workspace_id=world.workspace)
    db.add(logged)
    db.commit()
    db.execute(text("DELETE FROM credentials WHERE id = :id"), {"id": credential.id})
    db.commit()
    db.expire_all()
    assert db.get(CredentialAuditLog, logged.id).credential_id is None
    db.delete(logged)
    db.delete(kind)
    db.commit()
