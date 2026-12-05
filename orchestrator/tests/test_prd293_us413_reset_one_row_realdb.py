"""PRD-293 US-413 against Postgres: the per-row Reset of every Advanced setting.

For each live install-wide setting in a section's Advanced card, a row set here and off its default goes back
to its default with ``POST /api/system-settings/reset-to-defaults?category=<category>&key=<key>``: its value
becomes its default, its ``set_at`` and ``set_by`` are cleared, and no other row of the category moves.

Each test runs in a transaction rolled back at the end (``commit`` releases a savepoint).
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest
from sqlalchemy import text

from api import system_settings as settings_api
from core.models.system_settings import SystemSetting
from core.settings_register import REGISTER

ADVANCED = tuple(entry for entry in REGISTER if entry.advanced and not entry.secret)
CHANGED = "changed-for-the-test"
# A row an Alembic revision seeds names no default in the register; the test gives it one of its type.
REVISION_ROW_DEFAULT = "[]"
NEIGHBOUR_KEY = "prd293-us413-neighbour"


@pytest.fixture
def db_session(test_engine):
    """A session whose commit releases a savepoint and whose rollback returns to one."""
    from sqlalchemy.orm import Session

    connection = test_engine.connect()
    transaction = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint")
    yield session
    session.close()
    transaction.rollback()
    connection.close()


@pytest.fixture
def admin(db_session, seed_workspace):
    """A system admin, as the route's caller."""
    tag = uuid.uuid4().hex[:8]
    pk = db_session.execute(text(
        "INSERT INTO users (username, email, name, is_active) VALUES (:u, :e, :n, true) RETURNING id"),
        {"u": f"admin-{tag}", "e": f"admin-{tag}@example.com", "n": "Settings Operator"}).scalar_one()
    user = SimpleNamespace(id=pk, system_role="admin", email=None)
    return SimpleNamespace(auth_type="clerk", user=user, workspace_id=uuid.UUID(seed_workspace()), pk=pk)


def _set_here(db, category: str, key: str, default: str, user_pk: int) -> int:
    """The setting's one row, set here by ``user_pk`` to a value off ``default``; its id."""
    db.execute(text("DELETE FROM system_settings WHERE category = :c AND key = :k"), {"c": category, "k": key})
    row = SystemSetting(category=category, key=key, value=CHANGED, default_value=default, value_type="string",
                        is_sensitive=False, is_required=False, created_by="system")
    db.add(row)
    db.flush()
    db.execute(text("UPDATE system_settings SET set_at = now(), set_by = :p WHERE id = :id"),
               {"p": user_pk, "id": row.id})
    return row.id


@pytest.mark.parametrize("entry", ADVANCED, ids=lambda e: f"{e.category}.{e.key}")
def test_the_reset_of_one_row_returns_it_to_its_default(db_session, admin, entry):
    default = entry.default if entry.default is not None else REVISION_ROW_DEFAULT
    row_id = _set_here(db_session, entry.category, entry.key, default, admin.pk)
    neighbour = _set_here(db_session, entry.category, NEIGHBOUR_KEY, "a", admin.pk)
    db_session.commit()

    answer = settings_api.reset_settings_to_defaults(
        category=entry.category, key=entry.key, db=db_session, ctx=admin)

    assert [view.id for view in answer["settings"]] == [row_id]
    db_session.expire_all()
    reset, untouched = db_session.get(SystemSetting, row_id), db_session.get(SystemSetting, neighbour)
    assert (reset.value, reset.set_at, reset.set_by) == (default, None, None)
    assert untouched.value == CHANGED and untouched.set_at is not None
