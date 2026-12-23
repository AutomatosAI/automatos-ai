"""``GET /api/kpi/playbook-metrics`` answers a failure as one, never as "no Playbook runs".

The route caught every error and answered 200 with an empty list, so the Command Center's Playbook Metrics widget
said "No playbook runs yet" and a dashboard feed read zero runs while the read had failed. It now logs the error
and answers 500 with one fixed sentence: the widget shows the read as not loaded, and the feed as failed.
"""
from __future__ import annotations

from types import SimpleNamespace as NS
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from fastapi import HTTPException


def _refused(*args, **kwargs):
    raise RuntimeError("connection reset by 10.0.0.9")


def test_a_failed_read_answers_a_failure_and_not_an_empty_list(monkeypatch):
    from api.kpi_api import PLAYBOOK_METRICS_NOT_LOADED, get_playbook_metrics

    monkeypatch.setattr("services.playbook_stats.runs_by_playbook", _refused)

    with pytest.raises(HTTPException) as failed:                 # before: {"playbooks": [], "total": 0}
        get_playbook_metrics(period="30d", ctx=NS(workspace_id=uuid4()), db=MagicMock())

    assert (failed.value.status_code, failed.value.detail) == (500, PLAYBOOK_METRICS_NOT_LOADED)
    assert "10.0.0.9" not in failed.value.detail


def test_a_read_that_works_answers_as_before(monkeypatch):
    from api.kpi_api import get_playbook_metrics

    rows = [{"recipe_id": 7, "name": "Weekly menu", "runs": 3, "success_pct": 100.0, "avg_duration_seconds": 12}]
    monkeypatch.setattr("services.playbook_stats.runs_by_playbook", lambda db, workspace_id, since: rows)

    answer = get_playbook_metrics(period="7d", ctx=NS(workspace_id=uuid4()), db=MagicMock())

    assert answer == {"playbooks": rows, "total": 1, "period": "7d"}
