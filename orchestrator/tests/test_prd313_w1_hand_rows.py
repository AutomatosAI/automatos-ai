"""PRD-313 US-106: rows written by hand, where the change is in a table too busy to watch or belongs to the
whole install. Each is saved with its change, or not at all."""
from __future__ import annotations

import json
import uuid
from types import SimpleNamespace

import pytest
from sqlalchemy.orm import Session

from api import system_settings
from config import config
from core.database.database import engine
from core.models.system_settings import SystemSetting
from core.models import LLMModel
from core.workspaces.audit import AuditLog
from services.model_rows_audit import ADDED, CHANGED, REMOVED, record_model
from tests.helpers_prd313 import committed_world

PLANTED = "sk-prd313-never-in-a-row"


@pytest.fixture
def world():
    with committed_world() as made:
        yield made


@pytest.fixture
def db(world):
    """A session whose commits are undone at the end: the install's own rows are shared with every test."""
    with engine.connect() as connection:
        undone = connection.begin()
        with Session(bind=connection, join_transaction_mode="create_savepoint") as session:
            yield session
        undone.rollback()


def _rows(db, world, action):
    return db.query(AuditLog).filter(AuditLog.workspace_id == world.workspace, AuditLog.action == action).all()


def _setting(db, **fields):
    row = SystemSetting(category="prd313", key=f"key-{uuid.uuid4().hex[:8]}", value_type="string", is_required=False,
                        created_by="system", **{"is_sensitive": False, **fields})
    db.add(row)
    db.commit()
    return row


@pytest.mark.parametrize("secret", [False, True])
def test_a_system_setting_changed(world, db, monkeypatch, secret):
    monkeypatch.setattr(config, "SETTINGS_ENVIRONMENT_LOCK", False)
    row = _setting(db, value="before", is_sensitive=secret)
    admin = SimpleNamespace(auth_type="clerk", workspace_id=uuid.UUID(world.workspace),
                            user=SimpleNamespace(id=world.person, system_role="admin", email=world.email))

    system_settings.bulk_update_settings(
        request=None, db=db, ctx=admin, updates=[system_settings.BulkUpdateItem(id=row.id, value=PLANTED)])

    (left,) = _rows(db, world, "system_setting.changed")
    assert (left.user_id, left.details["key"]) == (world.person, row.key)
    if secret:
        assert left.details["secret"] is True and PLANTED not in json.dumps(left.details)
    else:
        assert (left.details["old_value"], left.details["new_value"]) == ("before", PLANTED)


def test_a_model_named_changed_and_removed(world, db):
    model = LLMModel(model_id=f"prd313/{uuid.uuid4().hex[:8]}", display_name="Ours", provider="openai",
                     serving_provider="azure", context_window=8000, max_output_tokens=1000)
    db.add(model)
    record_model(db, world.workspace, ADDED, model)
    db.commit()
    model.display_name = "Ours, renamed"
    record_model(db, world.workspace, CHANGED, model)
    db.commit()
    record_model(db, world.workspace, REMOVED, model)
    db.delete(model)
    db.commit()

    for action in (ADDED, CHANGED, REMOVED):
        (left,) = _rows(db, world, action)
        assert (left.resource_name, left.details["provider"]) == (model.model_id, "azure")
    assert _rows(db, world, CHANGED)[0].details["changed"] == ["display_name"]
