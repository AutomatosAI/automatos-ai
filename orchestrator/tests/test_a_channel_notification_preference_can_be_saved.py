"""A notification preference that names a connected channel is saved, and a bad id is refused as one."""
from __future__ import annotations

import importlib.util
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from sqlalchemy import text

from api import notifications
from core.models.channels import ChannelConnection
from tests import helpers_prd288_w1_modules as h

EVENT = "mission_complete"
PREFERENCES_REVISION = Path(__file__).resolve().parents[1] / "alembic" / "versions" / "prd128_notifications.py"


def _preferences_table(session) -> None:
    """``notification_preferences`` as production has it (prd128's DDL): no model makes it in the test database."""
    spec = importlib.util.spec_from_file_location("prd128_notifications", PREFERENCES_REVISION)
    revision = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(revision)
    revision.op = SimpleNamespace(execute=lambda statement: session.execute(text(statement)))
    revision.upgrade()


@pytest.fixture
def db(test_engine):
    session, finish = h.savepoint_session(test_engine)
    _preferences_table(session)
    yield session
    finish()


def _connection(db, ws) -> str:
    row = ChannelConnection(workspace_id=ws, platform="telegram", status="active", config={})
    db.add(row)
    db.commit()
    return str(row.id)


def _save(db, ctx, connection_id):
    row = notifications.PreferenceRow(
        event_type=EVENT, destination="channel", enabled=True, channel_connection_id=connection_id)
    return notifications.bulk_update_preferences(
        payload=notifications.PreferenceBulkUpdateRequest(preferences=[row]), ctx=ctx, db=db)


@pytest.mark.parametrize("written", [str.lower, str.upper])
def test_a_preference_for_the_workspaces_own_channel_is_saved(db, written):
    ws = h.workspace(db)
    ctx, pk = h.member(db, ws, "editor")
    connection_id = _connection(db, ws)

    assert _save(db, ctx, written(connection_id)).updated_count == 1

    stored = db.execute(text("SELECT channel_connection_id FROM notification_preferences "
                             "WHERE workspace_id = :ws AND user_id = :pk AND event_type = :event"),
                        {"ws": str(ws), "pk": pk, "event": EVENT}).scalar_one()
    assert str(stored) == connection_id


def test_another_workspaces_channel_and_a_value_that_is_no_id_are_refused(db):
    ws = h.workspace(db)
    ctx, _ = h.member(db, ws, "editor")
    elsewhere = _connection(db, h.workspace(db))

    for value in (elsewhere, str(uuid.uuid4()), "telegram"):
        with pytest.raises(HTTPException) as refused:
            _save(db, ctx, value)
        assert refused.value.status_code == 400
