"""What each run of a live feed costs beside its query.

* The CA certificates are read once for the process, never again for each query's client.
* The frame pushed after one feed's run reads that feed's row, never its siblings' stored figures.

No network: httpx's clients are the fakes of ``test_prd300_telemetry_outbound``. The push runs on real Postgres.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import httpx
import pytest
from sqlalchemy import event

from core.models.dashboards import DashboardFeedValue
from services.dashboards.shown import feeds_by_key, shown_document
from services.dashboards.telemetry import http_client, ticker
from tests.test_prd300_live_push_at_scale import FAST, SLOW, db, live_dashboard  # noqa: F401
from tests.test_prd300_telemetry_outbound import LOCAL_URL, _Answer, _Client, local  # noqa: F401


@pytest.fixture
def contexts(monkeypatch):
    """The TLS contexts made in this test, none kept from before it or after it."""
    made = []

    def make():
        made.append(object())
        return made[-1]

    http_client._tls_context.cache_clear()
    monkeypatch.setattr(httpx, "create_ssl_context", make)
    yield made
    http_client._tls_context.cache_clear()


def test_every_query_uses_one_tls_context(local, monkeypatch, contexts):  # noqa: F811
    given = []

    def client(**kwargs):
        given.append(kwargs["verify"])
        return _Client(_Answer({}))

    monkeypatch.setattr(httpx, "Client", client)
    monkeypatch.setattr(httpx, "AsyncClient", client)

    for _ in range(2):
        http_client.telemetry_get_json_sync(LOCAL_URL, "/api/v1/query", [])
        asyncio.run(http_client.telemetry_get_json_async(LOCAL_URL, "/api/v1/query", []))

    assert len(contexts) == 1 and given == contexts * 4


def test_a_push_of_one_feed_reads_no_other_feeds_row(db):  # noqa: F811
    ws, dash, _caller, _ds = live_dashboard(db)
    dashboard_id = dash.id
    feed = feeds_by_key(shown_document(db, ws, dashboard_id))[FAST]
    db.expunge_all()
    loaded = []

    def note(row, _context):
        loaded.append(row.feed_key)

    event.listen(DashboardFeedValue, "load", note)
    try:
        messages = ticker.build_feed_updates(db, ws, dashboard_id, [feed], datetime.now(timezone.utc))
    finally:
        event.remove(DashboardFeedValue, "load", note)

    assert [message["updateDataModel"]["path"] for message in messages] == [f"/feeds/{FAST}"]
    assert loaded == [FAST] and SLOW not in loaded
