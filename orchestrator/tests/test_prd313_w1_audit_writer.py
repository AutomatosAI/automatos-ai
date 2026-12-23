"""PRD-313 US-101 — the audit writer: ``add`` and ``save`` go with the change, ``log`` stands alone."""
from __future__ import annotations

import math
import uuid
from datetime import datetime, timezone
from decimal import Decimal

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

from core.database.database import engine as app_engine
from core.workspaces import audit_failures
from core.workspaces.audit import AuditLog, AuditService
from core.workspaces.audit_clean import MAX_DETAILS_BYTES, clean_details, json_safe
from tests.helpers_audit_rows import remove_workspace_audit

ACTION = "prd313:test"


@pytest.fixture(scope="module")
def engine():
    return app_engine


@pytest.fixture
def workspace(engine):
    """A committed workspace of its own, removed with its rows afterwards."""
    workspace_id = str(uuid.uuid4())
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO workspaces (id, name, slug) VALUES (:id, 'Before', :slug)"),
                     {"id": workspace_id, "slug": f"prd313-{workspace_id[:8]}"})
    yield workspace_id
    audit_failures.take(workspace_id)
    with engine.begin() as conn:
        remove_workspace_audit(conn, workspace_id)
        conn.execute(text("DELETE FROM workspaces WHERE id = :id"), {"id": workspace_id})


@pytest.fixture
def db(engine, workspace):  # after ``workspace``, so that its locks are gone when the workspace is removed
    with Session(bind=engine) as session:
        yield session


def _rename(db, workspace_id, name="After"):
    db.execute(text("UPDATE workspaces SET name = :name WHERE id = :id"), {"name": name, "id": workspace_id})


def _name(engine, workspace_id):
    with engine.connect() as conn:
        return conn.execute(text("SELECT name FROM workspaces WHERE id = :id"), {"id": workspace_id}).scalar_one()


def _rows(engine, workspace_id, action=ACTION):
    with Session(bind=engine) as session:
        return session.query(AuditLog).filter(
            AuditLog.workspace_id == workspace_id, AuditLog.action == action).order_by(AuditLog.id).all()


NOBODY = 3_000_000_000  # larger than the column holds, so a row naming it cannot be written


def test_add_is_written_with_the_change_and_not_before(engine, db, workspace):
    _rename(db, workspace)
    AuditService(db).add(workspace, None, ACTION, actor_type="system")
    assert _rows(engine, workspace) == []
    db.commit()
    assert len(_rows(engine, workspace)) == 1 and _name(engine, workspace) == "After"


def test_a_row_that_fails_takes_a_change_made_with_add_with_it(engine, db, workspace):
    _rename(db, workspace)
    AuditService(db).add(workspace, NOBODY, ACTION)
    with pytest.raises(Exception):
        db.commit()
    db.rollback()
    assert _name(engine, workspace) == "Before" and _rows(engine, workspace) == []


def test_save_commits_both_or_neither(engine, db, workspace):
    _rename(db, workspace)
    assert AuditService(db).save(workspace, NOBODY, ACTION) is None
    assert _name(engine, workspace) == "Before"
    _rename(db, workspace)
    assert AuditService(db).save(workspace, None, ACTION) is not None
    assert _name(engine, workspace) == "After"


def test_log_neither_commits_nor_rolls_back_its_callers_work(engine, db, workspace):
    db.execute(text("CREATE TEMP TABLE held (n int) ON COMMIT DROP"))
    db.execute(text("INSERT INTO held VALUES (1)"))
    assert AuditService(db).log(workspace, None, ACTION) is not None
    assert AuditService(db).log(workspace, NOBODY, ACTION) is None
    # A commit would have dropped the table and a rollback removed it: it is still here, uncommitted.
    assert db.execute(text("SELECT n FROM held")).scalar_one() == 1
    assert len(_rows(engine, workspace)) == 1


def test_a_failed_log_undoes_nothing_when_the_callers_session_has_one_connection(engine, workspace):
    with engine.connect() as conn, conn.begin(), Session(bind=conn) as db:
        _rename(db, workspace)
        assert AuditService(db).log(workspace, NOBODY, ACTION) is None
        assert db.execute(text("SELECT name FROM workspaces WHERE id = :id"), {"id": workspace}).scalar_one() == "After"


def test_log_gives_up_on_a_lock_its_caller_holds(engine, db, workspace, monkeypatch):
    monkeypatch.setattr("core.workspaces.audit.LOCK_TIMEOUT_MS", 200)
    db.execute(text("LOCK TABLE audit_logs IN SHARE MODE"))
    assert AuditService(db).log(workspace, None, ACTION) is None
    assert audit_failures.held(workspace) == 1


def test_lost_rows_are_counted_and_recorded_with_the_next_row(engine, db, workspace):
    service = AuditService(db)
    service.log(workspace, NOBODY, ACTION)
    service.log(workspace, NOBODY, "prd313:other")
    assert audit_failures.held(workspace) == 2
    assert service.log(workspace, None, ACTION) is not None
    assert audit_failures.held(workspace) == 0
    (gap,) = _rows(engine, workspace, audit_failures.WRITE_FAILED)
    assert gap.details["rows_lost"] == 2 and gap.details["actions"] == ["prd313:other", ACTION]
    assert gap.actor_type == "system"


def test_governance_counts_lost_rows(db, workspace):
    from services.audit_state import rows_lost

    service = AuditService(db)
    service.log(workspace, NOBODY, ACTION)
    service.log(workspace, None, ACTION)
    service.log(workspace, NOBODY, ACTION)
    assert rows_lost(db, workspace, datetime(2020, 1, 1)) == 2


def test_a_long_name_or_an_odd_value_does_not_stop_a_change(engine, db, workspace):
    _rename(db, workspace)
    AuditService(db).add(
        workspace, None, ACTION, resource_name="n" * 900 + "\x00", resource_type="t" * 80, user_agent="u" * 900,
        ip_address="1" * 90,
        details={"nul": "a\x00b", "half": "\ud800", "nan": math.nan, "at": datetime(2026, 12, 22, tzinfo=timezone.utc),
                 "price": Decimal("2.50"), "id": uuid.UUID(int=1), "set": {"b", "a"}, "huge": 10**5000, 7: object(), "raw": b"secret"},
    )
    db.commit()
    (row,) = _rows(engine, workspace)
    assert (len(row.resource_name), len(row.resource_type), len(row.user_agent), len(row.ip_address)) == (255, 50, 500, 45)
    assert row.details["nul"] == "ab" and row.details["nan"] == "nan" and row.details["price"] == "2.50"
    assert row.details["set"] == ["a", "b"] and row.details["7"] == "<object>" and row.details["raw"] == "<bytes>"
    assert row.details["huge"] == "<int>"
    assert _name(engine, workspace) == "After"


def test_details_too_large_keep_their_field_names():
    kept = clean_details({"body": "x" * (MAX_DETAILS_BYTES + 1), "a": 1})
    assert kept["truncated"] is True and kept["fields"] == ["a", "body"]


def test_a_value_that_contains_itself_ends():
    loop: dict = {}
    loop["me"] = loop
    assert json_safe(loop)


def test_only_one_class_is_called_audit_service():
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    skipped = {"tests", "node_modules", ".venv"}
    found = [p for p in root.rglob("*.py")
             if not skipped & set(p.relative_to(root).parts) and "\nclass AuditService" in p.read_text(encoding="utf-8")]
    assert [p.relative_to(root).as_posix() for p in found] == ["core/workspaces/audit.py"]
