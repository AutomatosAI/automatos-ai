"""An agent's usage counters (``model_usage_stats``) count every call, on the real database.

They were read and written back with no lock, so two calls of one agent that ended together counted
as one. Each update also read the whole agent row, its embedding included, and moved ``updated_at``,
though a model call edits nothing about the agent.
"""
from __future__ import annotations

import threading
import time
from datetime import datetime

import pytest
from sqlalchemy import event, text

from core.llm.usage_tracker import bump_agent_usage_stats
from tests import helpers_prd307 as h

EDITED_AT = datetime(2026, 1, 2, 3, 4, 5)
WAIT_SECONDS = 10.0
OVERLAP_SECONDS = 0.5


@pytest.fixture(scope="module")
def engine():
    eng = h.database_engine()
    yield eng
    eng.dispose()


@pytest.fixture
def agent_id(new_session):
    ws = h.make_workspace(new_session, "usage-counters")
    s = new_session()
    made = s.execute(text(
        "INSERT INTO agents (name, agent_type, workspace_id, status, updated_at) "
        "VALUES ('Scout', 'custom', CAST(:ws AS uuid), 'active', :at) RETURNING id"),
        {"ws": str(ws), "at": EDITED_AT}).scalar()
    s.commit()
    yield made
    h.drop_workspace(new_session, ws, tables=("agents",))


def _row(new_session, agent_id):
    s = new_session()
    row = s.execute(text("SELECT model_usage_stats, updated_at FROM agents WHERE id = :id"), {"id": agent_id}).one()
    s.rollback()
    return row


def test_two_calls_that_end_together_both_count(new_session, agent_id):
    first, second = new_session(), new_session()

    def the_second_call():
        bump_agent_usage_stats(second, agent_id, total_tokens=20, total_cost=0.2)
        second.commit()

    bump_agent_usage_stats(first, agent_id, total_tokens=10, total_cost=0.1)
    other = threading.Thread(target=the_second_call)
    other.start()
    time.sleep(OVERLAP_SECONDS)          # the second is under way before the first is saved
    first.commit()
    other.join(WAIT_SECONDS)

    stats, _updated_at = _row(new_session, agent_id)
    assert not other.is_alive()
    assert (stats["total_requests"], stats["total_tokens"], stats["avg_tokens_per_request"]) == (2, 30, 15)
    assert stats["total_cost"] == pytest.approx(0.3)


def test_a_call_leaves_updated_at_and_reads_only_what_it_needs(new_session, engine, agent_id):
    sent = []

    def heard(_conn, _cursor, statement, *_rest):
        sent.append(statement)

    event.listen(engine, "before_cursor_execute", heard)
    try:
        s = new_session()
        bump_agent_usage_stats(s, agent_id, total_tokens=10, total_cost=0.1)
        s.commit()
    finally:
        event.remove(engine, "before_cursor_execute", heard)

    stats, updated_at = _row(new_session, agent_id)
    assert stats["total_requests"] == 1 and updated_at == EDITED_AT
    assert any("model_usage_stats" in statement for statement in sent)
    assert not any("semantic_embedding" in statement for statement in sent)


def test_the_lock_does_not_hold_up_a_row_that_points_at_the_agent(new_session, agent_id):
    """Another call's usage row takes a key-share lock on the agent when it is written."""
    counting, writing = new_session(), new_session()
    bump_agent_usage_stats(counting, agent_id, total_tokens=10, total_cost=0.1)

    found = writing.execute(text("SELECT id FROM agents WHERE id = :id FOR KEY SHARE NOWAIT"), {"id": agent_id}).scalar()

    writing.rollback()
    counting.rollback()
    assert found == agent_id
