"""prd309_w1_credential_sources_20261215 on a database whose ``credential_audit_logs.credential_id`` is text.

An install from before the model's integer holds the column as text with no foreign key. The revision compares it
with ``credentials.id`` and gives it a foreign key, so it makes the column an integer first. On Postgres, inside a
transaction rolled back at the end: on such a database every row stays, a row whose credential still exists gets
its workspace, a row of a credential deleted since keeps its number, a value that is no number becomes null, and
the foreign key then refuses a new row that names no credential. On a database that has the integer already the
column stays as it is and the foreign key is checked against every row.
"""
from __future__ import annotations

import importlib.util
import uuid
from pathlib import Path

import pytest
from alembic.operations import Operations
from alembic.runtime.migration import MigrationContext
from sqlalchemy import Integer, inspect, text
from sqlalchemy.exc import IntegrityError

from core.models.credentials import Credential, CredentialType

MIGRATION = Path(__file__).resolve().parents[1] / "alembic" / "versions" / "prd309_w1_credential_sources_20261215.py"
TABLE = "credential_audit_logs"
FOREIGN_KEY = "fk_credential_audit_logs_credential_id_set_null"
DELETED_ID = 987654321
NOT_A_NUMBER = "not-a-number"


def _upgrade_audit_logs(db) -> None:
    spec = importlib.util.spec_from_file_location(f"{MIGRATION.stem}_{uuid.uuid4().hex[:8]}", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with Operations.context(MigrationContext.configure(db.connection())):
        module._upgrade_audit_logs(inspect(db.connection()))


def _as_an_old_database_has_it(db) -> None:
    for fk in inspect(db.connection()).get_foreign_keys(TABLE):
        db.execute(text(f'ALTER TABLE {TABLE} DROP CONSTRAINT "{fk["name"]}"'))
    db.execute(text(
        f"ALTER TABLE {TABLE} DROP COLUMN workspace_id, DROP COLUMN actor_hash, "
        "ALTER COLUMN credential_id TYPE VARCHAR(255)"
    ))


def _credential(db, workspace_id) -> Credential:
    kind = CredentialType(name=f"audit_{uuid.uuid4().hex[:8]}", display_name="Audit test", schema_definition=[])
    db.add(kind)
    db.flush()
    row = Credential(name="Audit test", workspace_id=workspace_id, credential_type_id=kind.id, encrypted_data="x")
    db.add(row)
    db.flush()
    return row


def _log(db, credential_id, action: str) -> None:
    db.execute(text(f"INSERT INTO {TABLE} (credential_id, action) VALUES (:id, :action)"),
               {"id": credential_id, "action": action})


def _logged(db, action: str) -> tuple:
    return tuple(db.execute(
        text(f"SELECT credential_id, CAST(workspace_id AS text) FROM {TABLE} WHERE action = :a"), {"a": action}
    ).one())


def _column_type(db):
    return next(c["type"] for c in inspect(db.connection()).get_columns(TABLE) if c["name"] == "credential_id")


def _is_checked_against_every_row(db) -> bool:
    return db.execute(text("SELECT convalidated FROM pg_constraint WHERE conname = :n"), {"n": FOREIGN_KEY}).scalar()


def test_a_text_column_becomes_an_integer_and_no_row_is_lost(db_session, seed_workspace):
    credential = _credential(db_session, uuid.UUID(seed_workspace()))
    _as_an_old_database_has_it(db_session)
    kept, deleted, unreadable = (f"t_{uuid.uuid4().hex[:8]}" for _ in range(3))
    _log(db_session, str(credential.id), kept)
    _log(db_session, str(DELETED_ID), deleted)
    _log(db_session, NOT_A_NUMBER, unreadable)

    _upgrade_audit_logs(db_session)

    assert isinstance(_column_type(db_session), Integer)
    assert _logged(db_session, kept) == (credential.id, str(credential.workspace_id))
    assert _logged(db_session, deleted) == (DELETED_ID, None)
    assert _logged(db_session, unreadable) == (None, None)
    assert _is_checked_against_every_row(db_session) is False
    with pytest.raises(IntegrityError, match=FOREIGN_KEY):
        with db_session.begin_nested():
            _log(db_session, DELETED_ID + 1, "refused")


def test_an_integer_column_is_left_alone_and_its_key_is_checked(db_session):
    _upgrade_audit_logs(db_session)

    assert isinstance(_column_type(db_session), Integer)
    assert _is_checked_against_every_row(db_session) is True
