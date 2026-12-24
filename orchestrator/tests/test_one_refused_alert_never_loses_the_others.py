"""An alert Postgres refuses is counted as an error; the other alerts of its delivery are stored.

Real Postgres, in a transaction rolled back at the end.
"""
from __future__ import annotations

import uuid

import pytest
from sqlalchemy import text

from core.monitoring import automatos_alerts
from tests import helpers_prd288_w1_modules as h

TOKEN = "test-ingest-token"
STARTS_AT = "2026-12-22T09:00:00Z"
LONGER_THAN_ITS_COLUMN = "s" * 40  # severity is VARCHAR(32)


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(automatos_alerts.config, "ALERT_INGEST_TOKEN", TOKEN)
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


def _alert(fingerprint: str, severity: str) -> dict:
    return {
        "status": "firing", "fingerprint": fingerprint, "startsAt": STARTS_AT,
        "labels": {"alertname": "HighErrorRate", "severity": severity},
    }


def test_the_alerts_before_and_after_a_refused_one_are_stored(db):
    tag = uuid.uuid4().hex[:12]
    first, refused, last = (f"{tag}-{n}" for n in range(3))
    payload = automatos_alerts.AlertManagerPayload(status="firing", alerts=[
        _alert(first, "critical"), _alert(refused, LONGER_THAN_ITS_COLUMN), _alert(last, "warning"),
    ])

    answer = automatos_alerts._ingest_alerts(payload, db, f"Bearer {TOKEN}", None, None)

    assert answer == {"status": "ok", "processed": 2, "errors": 1}
    stored = db.execute(
        text("SELECT fingerprint FROM infrastructure_alerts WHERE fingerprint LIKE :tag ORDER BY fingerprint"),
        {"tag": f"{tag}-%"},
    ).scalars().all()
    assert stored == [first, last]
