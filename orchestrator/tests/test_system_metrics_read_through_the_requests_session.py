"""The system metrics' analytics sections are read through the request's own session: none is opened beside it."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS

import pytest

from api import system_metrics_report as smr


def test_the_analytics_sections_open_no_session_of_their_own(monkeypatch):
    read = []
    db = NS(execute=lambda statement: read.append(str(statement)) or NS(scalar=lambda: 0), rollback=lambda: None)
    monkeypatch.setattr("core.database.database.SessionLocal", lambda: pytest.fail("a second session was opened"))
    monkeypatch.setattr("core.redis.client.get_redis_client", lambda: None)

    context, learning = asyncio.run(smr.analytics_sections(db))

    assert len(read) == 1 and "context_optimization_metrics" in read[0]
    assert (context, learning) == (smr.EMPTY_CONTEXT, smr.EMPTY_LEARNING)
