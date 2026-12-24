"""The connected-apps catalogue is classified by patterns alone, and the check that reads it before an action
runs is there: ``tool_router`` turns that check off when the filter module cannot be imported as it asks."""
from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

from modules.tools import tool_router
from modules.tools.capabilities.classifier import ActionClassifier
from modules.tools.sync.composio_action_sync import SyncResult

UNSURE = "ACME_CREATE_WIDGET"  # only the broad "create" pattern matches it


def test_an_unsure_action_is_read_by_the_patterns(caplog):
    result = ActionClassifier().classify(UNSURE, "Create a widget")
    assert result.confidence < 0.85 and result.method == "heuristic" and result.model is None
    assert result.capabilities[0] == "data.create"
    assert "classification failed" not in caplog.text


def test_the_sync_builds_no_model_client(monkeypatch):
    from core import llm
    from core.database import database
    from jobs import sync_composio_actions as job
    from modules.tools import sync

    built = []

    class _Service:
        def __init__(self, **given):
            built.append(sorted(given))

        async def sync_app(self, app_id, force=False):
            return SyncResult(app_id, total_actions=1, classified=1, skipped=0, errors=0, duration_ms=1.0)

    def _no_model(**_asked):
        raise AssertionError("the sync built a model client")

    monkeypatch.setattr(llm, "create_llm_manager", _no_model)
    monkeypatch.setattr(database, "SessionLocal", MagicMock)
    monkeypatch.setattr(sync, "ComposioActionSyncService", _Service)
    monkeypatch.setattr(job, "_get_composio_client", lambda: None)

    result = asyncio.run(job.sync_single_app("GITHUB"))
    assert (result["status"], result["classified"]) == ("completed", 1)
    assert built == [["composio_client", "db"]]


def test_the_check_before_an_action_runs_is_in_place():
    assert tool_router.CAPABILITY_FILTER_AVAILABLE is True
