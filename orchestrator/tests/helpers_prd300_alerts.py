"""Helpers for the alert tests of the dashboards review's package 5 (alerts that fire, clear and reach people).

A dashboard with one live (datasource) feed, ``err_rate``, watched by an alert rule, made the way a save makes it
(``checked_version`` and ``store_version``), and the alert rows of a workspace read back from
``infrastructure_alerts``. The fixtures follow ``test_prd308_w3_threshold_alerts.py`` and
``test_prd308_w4_closed_loop_handoff.py``.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

from sqlalchemy import text

from core.models.dashboards import Dashboard, DashboardFeedValue
from services.a2ui_pages.catalogue import A2UI_VERSION, CATALOG_ID, FEEDS_EXTENSION
from services.a2ui_pages.document import dashboard_surface_id
from services.dashboards.checks import checked_version
from services.dashboards.feeds.definition import Feed
from services.dashboards.telemetry.datasources import NewDatasource, create_datasource
from services.dashboards.versions import store_version
from services.module_host.module_pages import PageCaller
from tests import helpers_prd288_w1_modules as h

FEED_KEY = "err_rate"
EVERY = 10
THRESHOLD = 0.1


def caller(db, ws, role: str = "owner") -> PageCaller:
    """A member of ``ws`` with ``role``, as a page caller."""
    _, user_id = h.member(db, ws, role)
    return PageCaller(workspace_id=ws, user_id=user_id, role=role)


def alert_doc(dash_id: Any, conn_id: Any, *, for_seconds: int = 0, resolve_ticks: int = 2,
              cooldown_seconds: int = 300, on_fire: str = "notify", op: str = "gt") -> Dict[str, Any]:
    """A dashboard document with one Stat on the ``err_rate`` feed, every ``EVERY`` seconds, alert ``op THRESHOLD``."""
    feed_def = {
        "source": {"kind": "datasource", "connection_id": str(conn_id), "engine": "prometheus",
                   "query": 'rate(http_requests_total{status=~"5.."}[5m])'},
        "shape": {"kind": "value"},
        "every": EVERY,
        "alert": {"op": op, "value": THRESHOLD, "for_seconds": for_seconds, "cooldown_seconds": cooldown_seconds,
                  "resolve_ticks": resolve_ticks, "severity": "critical", "on_fire": on_fire},
    }
    return {
        "version": A2UI_VERSION,
        "createSurface": {
            "surfaceId": dashboard_surface_id(dash_id),
            "catalogId": CATALOG_ID,
            "components": [
                {"id": "root", "component": "Stack", "children": ["err_stat"]},
                {"id": "err_stat", "component": "Stat", "label": "5xx Error Rate",
                 "value": {"@path": f"/feeds/{FEED_KEY}/data/value"}, "feed": FEED_KEY},
            ],
            "metadata": {"extensions": {FEEDS_EXTENSION: {FEED_KEY: feed_def}}},
        },
    }


def seed(db, ws, owner: PageCaller, **alert) -> Tuple[Dashboard, Feed, DashboardFeedValue]:
    """A datasource and a dashboard watched by an alert rule (``alert_doc``'s options); its feed and feed row."""
    ds = create_datasource(db, owner, NewDatasource(
        name=f"Prom-{uuid4().hex[:6]}", engine="prometheus", base_url="http://127.0.0.1:9090",
        tenant_label="workspace", tenant_values=["ws-alpha"]))
    dash = Dashboard(workspace_id=ws, title="SLO Watch", audience="managers", created_by=owner.user_id,
                     updated_by=owner.user_id)
    db.add(dash)
    db.flush()
    checked = checked_version(db, ws, dash.id, alert_doc(dash.id, ds["id"], **alert))
    store_version(db, owner, dash, checked, None)
    row = db.query(DashboardFeedValue).filter_by(dashboard_id=dash.id, feed_key=FEED_KEY).one()
    return dash, checked.feeds[0], row


def alert_rows(db, ws, *, alertname: Optional[str] = None) -> List[Any]:
    """The workspace's ``infrastructure_alerts`` rows, oldest first, of one alert name when given."""
    rows = db.execute(text(
        "SELECT id, fingerprint, alertname, status, starts_at, resolved_at, labels, annotations "
        "FROM infrastructure_alerts WHERE workspace_id = CAST(:ws AS uuid) ORDER BY id"), {"ws": str(ws)}).fetchall()
    return [row for row in rows if alertname is None or row.alertname == alertname]


def inline_work(db):
    """A ``db_work`` that runs each step on the test's own session."""
    async def work(fn, *args):
        return fn(db, *args)
    return work
