"""PRD-313 US-202 — retention says which rows it removed, so a check can tell an expired row from a stolen one."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy.orm import Session

from core.database.database import engine
from core.workspaces.audit import AuditLog
from core.workspaces.audit_receipts import AuditReceipt
from services.audit_retention import as_ranges, sweep_expired_audit_logs
from tests.helpers_prd313 import committed_world

NOW = datetime.now(timezone.utc)


@pytest.fixture
def world():
    with committed_world() as made:
        yield made


@pytest.fixture
def db(world):
    with Session(bind=engine) as session:
        yield session


def _aged(db, world, days):
    row = AuditLog(workspace_id=world.workspace, actor_type="system", action="agent:updated",
                   created_at=(NOW - timedelta(days=days)).replace(tzinfo=None))
    db.add(row)
    db.commit()
    return row.id


def _said_gone(db, world):
    receipts = db.query(AuditReceipt).filter_by(workspace_id=world.workspace, kind="rows_expired").all()
    ids = [n for receipt in receipts for first, last in receipt.body["ids"] for n in range(first, last + 1)]
    return sorted(ids), sum(receipt.body["rows"] for receipt in receipts), len(receipts)


def test_the_receipts_list_every_row_that_went(db, world):
    old = [_aged(db, world, days) for days in (400, 500, 600)]
    young = _aged(db, world, 5)
    sweep_expired_audit_logs(db, now=NOW, batch_size=2)
    ids, count, receipts = _said_gone(db, world)
    assert (ids, count) == (old, 3) and receipts >= 1
    assert [row.id for row in world.rows("agent:updated")] == [young]
    (summary,) = world.rows("audit:retention_sweep")
    assert summary.details["rows_deleted"] == 3


def test_a_shorter_setting_still_keeps_180_days(db, world, monkeypatch):
    from config import config

    monkeypatch.setattr(config, "AUDIT_RETENTION_DAYS", 30)
    old, kept = _aged(db, world, 181), _aged(db, world, 179)
    sweep_expired_audit_logs(db, now=NOW)
    assert _said_gone(db, world)[0] == [old] and [row.id for row in world.rows("agent:updated")] == [kept]


def test_nothing_expired_leaves_no_receipt(db, world):
    _aged(db, world, 5)
    sweep_expired_audit_logs(db, now=NOW)
    assert _said_gone(db, world) == ([], 0, 0)


def test_ranges():
    assert as_ranges([7, 2, 1, 3]) == [[1, 3], [7, 7]] and as_ranges([]) == []
