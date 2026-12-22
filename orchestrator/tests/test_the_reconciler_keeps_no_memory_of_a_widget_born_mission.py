"""The reconciler stores no memory of a Mission a website visitor's turn started.

A widget-born Mission leaves nothing in the workspace's memory (F155): the
coordinator skips a failed step's memory for it (``_remember_task_failure``).
The reconciler's own captures, a step failed for good after stalling and a step
that passed after a retry, now apply the same test (``widget_born(run.config)``).
A Mission the owner started is remembered as before.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from unittest.mock import MagicMock
from uuid import uuid4

WIDGET_ORIGIN = {"origin_surface": "widget", "origin_scopes": ["chat"], "origin_team": None}


class _MissionMemory:
    stored: list = []

    def __init__(self, db=None):
        pass

    async def store_task_failure(self, task):
        _MissionMemory.stored.append(("failure", task.id))

    async def store_retry_recovery(self, task):
        _MissionMemory.stored.append(("recovery", task.id))


def _captured(monkeypatch, capture_name: str) -> list:
    """What ``capture_name`` stores for a step of a widget-born Mission and of the owner's."""
    from modules.coordination import reconciler

    monkeypatch.setattr("core.services.mission_memory_service.MissionMemoryService", _MissionMemory)
    _MissionMemory.stored = []
    capture = getattr(reconciler, capture_name)
    for started_by, config in (("widget", dict(WIDGET_ORIGIN)), ("owner", {})):
        db = MagicMock()
        db.get.return_value = NS(config=config)
        asyncio.run(capture(db, NS(id=started_by, run_id=uuid4(), attempt_number=2)))
    return _MissionMemory.stored


def test_a_widget_born_missions_stalled_step_is_not_remembered(monkeypatch):
    assert _captured(monkeypatch, "_store_task_failure_safe") == [("failure", "owner")]


def test_a_widget_born_missions_recovered_step_is_not_remembered(monkeypatch):
    assert _captured(monkeypatch, "_store_retry_recovery_safe") == [("recovery", "owner")]
