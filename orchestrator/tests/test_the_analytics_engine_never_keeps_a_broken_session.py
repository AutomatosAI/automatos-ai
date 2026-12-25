"""The analytics engine serves a whole process, so no read of it may leave the next one a broken session.

* Without a session of its caller's, each read opens one and closes it, whether it answered or failed.
* With one, it reads through that one: rolled back when a read fails, never closed, and no second one is opened.
* The learning figures ask nothing of the database: no table stores them.
* Redis is healthy when the client says it is.
"""
from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

import pytest

import core.database.database as database
import core.redis.client as redis_client
from core.services.analytics_engine import AnalyticsEngine


@pytest.fixture
def opened(monkeypatch):
    """The sessions the engine opened."""
    sessions: list = []

    def open_one():
        sessions.append(MagicMock())
        return sessions[-1]

    monkeypatch.setattr(database, "SessionLocal", open_one)
    monkeypatch.setattr(redis_client, "get_redis_client", lambda: None)
    return sessions


def test_each_read_opens_a_session_and_closes_it(opened):
    engine = AnalyticsEngine()
    assert opened == []
    for read in (engine._get_agent_metrics, engine._get_context_metrics, engine._check_database_health):
        asyncio.run(read())
    assert len(opened) == 3
    for session in opened:
        session.close.assert_called_once_with()


def test_a_failed_read_closes_its_session_and_the_next_one_answers(opened, monkeypatch):
    engine = AnalyticsEngine()
    broken = MagicMock()
    broken.execute.side_effect = RuntimeError("the connection is gone")
    with monkeypatch.context() as patched:
        patched.setattr(database, "SessionLocal", lambda: broken)
        assert asyncio.run(engine._check_database_health()) is False
    broken.close.assert_called_once_with()
    assert asyncio.run(engine._check_database_health()) is True


def test_a_callers_session_is_rolled_back_and_left_open(opened):
    theirs = MagicMock()
    theirs.execute.side_effect = RuntimeError("no such table")
    engine = AnalyticsEngine(theirs)
    figures = asyncio.run(engine._get_context_metrics())
    assert figures == {"tokensSaved": 0, "avgCompressionRatio": 1.0, "totalOptimizations": 0, "efficiency": 0.0}
    theirs.rollback.assert_called_once_with()
    theirs.close.assert_not_called()
    assert opened == []


def test_the_learning_figures_ask_nothing_of_the_database(opened):
    theirs = MagicMock()
    figures = asyncio.run(AnalyticsEngine(theirs)._get_learning_metrics())
    assert set(figures.values()) == {0}
    assert theirs.mock_calls == [] and opened == []


@pytest.mark.parametrize("answers", [True, False])
def test_redis_is_healthy_when_its_client_says_so(opened, monkeypatch, answers):
    client = MagicMock(spec=redis_client.RedisClient)
    client.test_connection.return_value = answers
    monkeypatch.setattr(redis_client, "get_redis_client", lambda: client)
    assert asyncio.run(AnalyticsEngine()._check_redis_health()) is answers
