"""PRD-313 US-304 — the tool, database and credential logs expire, and what people wrote in them sooner."""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

from config import config
from core.database.database import engine
from core.models.composio_cache import ToolExecutionLog
from core.models.credentials import Credential, CredentialAuditLog, CredentialType
from core.models.database_knowledge import DatabaseKnowledgeSource, DatabaseQueryAudit
from core.workspaces.audit import AuditLog
from services import legal_holds, other_logs_retention
from services.other_logs_retention import OTHER_LOGS, sweep_other_logs
from tests.helpers_prd313 import committed_world

NOW = datetime.now(timezone.utc)
SAID = "What does Dana Smith earn?"
MODELS = (ToolExecutionLog, DatabaseQueryAudit, CredentialAuditLog)


@pytest.fixture
def world():
    with committed_world() as made:
        yield made


@pytest.fixture
def db(world):
    with Session(bind=engine) as session:
        sweep_other_logs(session, now=NOW)  # what other tests left behind
        made = session.info["made"] = [[], [], []]  # the ids of this test's rows, for each log
        yield session
        session.rollback()
        for model, ids in zip(MODELS, made, strict=True):
            session.query(model).filter(model.id.in_(ids)).delete()
        session.execute(text("DELETE FROM database_knowledge_sources WHERE workspace_id = CAST(:w AS uuid)"), {"w": world.workspace})
        session.execute(text("DELETE FROM legal_holds WHERE workspace_id = CAST(:w AS uuid)"), {"w": world.workspace})
        session.commit()


@pytest.fixture
def shop(db, world):
    kind = CredentialType(name=f"prd313_{uuid.uuid4().hex[:8]}", display_name="Test", category="database", schema_definition={})
    db.add(kind)
    db.flush()
    login = Credential(name="Shop login", credential_type_id=kind.id, workspace_id=world.workspace, encrypted_data="x")
    db.add(login)
    db.flush()
    source = DatabaseKnowledgeSource(name="Shop", credential_id=login.id, dialect="postgresql", workspace_id=world.workspace,
                                     tenant_id=1, is_active=True, schema_metadata={})
    db.add(source)
    db.commit()
    return source


def _one_of_each(db, world, shop, days):
    at = (NOW - timedelta(days=days)).replace(tzinfo=None)
    rows = (
        ToolExecutionLog(app_name="PLATFORM", action_name="platform_x", workspace_id=world.workspace, status="error", user_query=SAID,
                         error_message=SAID, input_parameters={"keys": ["name"]}, output_result={"said": SAID}, executed_at=at),
        DatabaseQueryAudit(tenant_id=1, source_id=shop.id, natural_language_query=SAID, generated_sql="SELECT 1", validated_sql="SELECT 1",
                           success=False, error_message=SAID, validation_errors=[SAID], row_count=3, created_at=at),
        CredentialAuditLog(workspace_id=world.workspace, action="accessed", success=False, error_message=SAID, created_at=at),
    )
    db.add_all(rows)
    db.commit()
    for ids, row in zip(db.info["made"], rows, strict=True):
        ids.append(row.id)
    return [row.id for row in rows]


def _left(db):
    db.expire_all()
    return [[row.id for row in db.query(model).filter(model.id.in_(ids)).order_by(model.id)]
            for model, ids in zip(MODELS, db.info["made"], strict=True)]


def _said(db, log, row_id):
    row = db.execute(text(f"SELECT * FROM {log.table} WHERE id = :id"), {"id": row_id}).mappings().one()  # noqa: S608 — a fixed list
    return [row[column] for column in log.free_text]


def test_rows_go_with_the_audit_logs_and_their_text_goes_sooner(db, world, shop):
    ages = {days: _one_of_each(db, world, shop, days) for days in (400, 366, 364, 91, 89)}
    done = sweep_other_logs(db, now=NOW, batch_size=1)
    assert _left(db) == [list(each) for each in zip(ages[364], ages[91], ages[89], strict=True)]
    for log, old, young in zip(OTHER_LOGS, ages[91], ages[89], strict=True):
        assert not any(_said(db, log, old)) and all(_said(db, log, young))
        assert done[log.table] == {"deleted": 2, "cleared": 2}
    kept = db.get(DatabaseQueryAudit, ages[91][1])
    assert (kept.row_count, kept.success) == (3, False)
    assert all(counts == {"deleted": 0, "cleared": 0} for counts in sweep_other_logs(db, now=NOW).values())


def test_the_sweep_is_in_the_installs_own_log_once_and_says_nothing_of_the_text(db, world, shop):
    before = db.query(AuditLog).filter_by(resource_type="other_logs").count()
    _one_of_each(db, world, shop, 91)
    sweep_other_logs(db, now=NOW)
    sweep_other_logs(db, now=NOW)
    rows = db.query(AuditLog).filter_by(resource_type="other_logs").order_by(AuditLog.id).all()
    assert len(rows) == before + 1 and rows[-1].workspace_id is None
    assert rows[-1].details["logs"]["credential_audit_logs"] == {"deleted": 0, "cleared": 1}


@pytest.mark.parametrize("whom", [None, "dana@example.com"])
def test_a_hold_keeps_everything_of_its_workspace_until_it_is_lifted(db, world, shop, whom):
    ids = _one_of_each(db, world, shop, 400)
    hold = legal_holds.place(db, world.workspace, reason="Claim 7", whom=whom, placed_by=None)
    sweep_other_logs(db, now=NOW)
    assert _left(db) == [[each] for each in ids]
    assert all(all(_said(db, log, row_id)) for log, row_id in zip(OTHER_LOGS, ids, strict=True))
    legal_holds.lift(db, world.workspace, hold.id, lifted_by=None)
    sweep_other_logs(db, now=NOW)
    assert _left(db) == [[], [], []]


def test_rows_of_a_workspace_that_is_gone_expire_too(db, world, shop):
    row_id = _one_of_each(db, world, shop, 400)[2]
    db.execute(text("UPDATE credential_audit_logs SET workspace_id = NULL WHERE id = :id"), {"id": row_id})
    db.commit()
    sweep_other_logs(db, now=NOW)
    assert _left(db)[2] == []


@pytest.mark.parametrize("setting, days", [(1, 35), (60, 60), (9999, 365)])
def test_the_shorter_window_has_limits(monkeypatch, setting, days):
    monkeypatch.setattr(config, "LOG_TEXT_RETENTION_DAYS", setting)
    assert other_logs_retention.text_days(365) == days


def test_one_log_that_fails_is_raised_after_the_others_were_swept(db, world, shop, monkeypatch):
    _one_of_each(db, world, shop, 400)
    broken = other_logs_retention.OtherLog("no_such_log", "created_at", "l.workspace_id", {"said": "NULL"})
    monkeypatch.setattr(other_logs_retention, "OTHER_LOGS", (broken, *OTHER_LOGS))
    with pytest.raises(Exception, match="no_such_log"):
        sweep_other_logs(db, now=NOW)
    assert _left(db) == [[], [], []]
