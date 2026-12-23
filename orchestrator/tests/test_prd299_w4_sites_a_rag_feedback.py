"""PRD-299 wave 4 (sites-a): a server key holding analytics:read reads the knowledge base's rating counts.

Through POST /api/v1/mcp with real keys, over one workspace's ratings (two thumbs up, a thumbs down, a correction,
and one rating from 40 days ago) beside another workspace's:

- platform_get_rag_feedback_stats answers what GET /api/rag/feedback/stats answers for the same rows, for 7 days
  and for all time (both call services.rag_feedback_stats);
- the answer is counts: no rating's query, answer, correction text or person, and nothing of another workspace;
- a time range outside the four is refused in the handler's sentence;
- a key without analytics:read is refused.

``rag_feedback`` is raw DDL (alembic 20260218_rag_v3) that the test schema's ``create_all`` never builds: the
table is made for the module when the database has none, and only a table made here is taken away.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.handlers_rag_feedback import TIME_RANGE_REFUSAL
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, \
    tool_json, tool_text

ANALYTICS = ("mcp:connect", "analytics:read")
AGENTS_ONLY = ("mcp:connect", "agents:read")
TABLES = ("tool_execution_logs", "rag_feedback", "sdk_api_keys")
ACTION = "platform_get_rag_feedback_stats"
PRIVATE_QUERY, PRIVATE_ANSWER, PRIVATE_CORRECTION = "what is our £42k plan", "the plan is X", "it is really Y"
RAG_FEEDBACK_DDL = """
    CREATE TABLE rag_feedback (
        id SERIAL PRIMARY KEY, query TEXT NOT NULL, response_text TEXT, chunk_ids INTEGER[],
        document_ids INTEGER[], rating INTEGER, feedback_type VARCHAR(50), correction_text TEXT,
        rag_config_id INTEGER, execution_time_ms FLOAT, workspace_id UUID NOT NULL, user_id INTEGER,
        created_at TIMESTAMP DEFAULT NOW())
"""


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    made = False
    with eng.begin() as conn:
        if conn.execute(text("SELECT to_regclass('rag_feedback')")).scalar() is None:
            conn.execute(text(RAG_FEEDBACK_DDL))
            made = True
    yield eng
    if made:
        with eng.begin() as conn:
            conn.execute(text("DROP TABLE IF EXISTS rag_feedback"))
    eng.dispose()


def _rating(s, ws, feedback_type, rating=None, correction=None, days_ago=0):
    from modules.rag.feedback_writer import write_rag_feedback

    row_id = write_rag_feedback(s, query=PRIVATE_QUERY, workspace_id=ws, response_text=PRIVATE_ANSWER,
                                document_ids=[11, 12], rating=rating, feedback_type=feedback_type,
                                correction_text=correction, commit=False)
    if days_ago:
        when = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=days_ago)
        s.execute(text("UPDATE rag_feedback SET created_at = :at WHERE id = :id"), {"at": when, "id": row_id})


def _seed(new_session, ws, other):
    s = new_session()
    _rating(s, ws, "thumbs_up", rating=5)
    _rating(s, ws, "thumbs_up", rating=4)
    _rating(s, ws, "thumbs_down", rating=1)
    _rating(s, ws, "correction", correction=PRIVATE_CORRECTION)
    _rating(s, ws, "thumbs_down", rating=2, days_ago=40)
    for _ in range(3):
        _rating(s, other, "thumbs_down", rating=1)
    s.commit()
    s.close()


@pytest.fixture
def ratings(new_session, monkeypatch):
    ws, other = make_workspace(new_session, "prd299-w4-rag"), make_workspace(new_session, "prd299-w4-rag-other")
    _seed(new_session, ws, other)
    key = mint_server_key(new_session, ws, ANALYTICS)["key"]
    yield NS(ws=ws, key=key, client=route_client(monkeypatch), new_session=new_session)
    drop_workspace(new_session, ws, TABLES)
    drop_workspace(new_session, other, TABLES)


def _route(ratings, time_range):
    from api.rag_feedback import get_feedback_stats

    s = ratings.new_session()
    try:
        return get_feedback_stats(time_range=time_range, ctx=NS(workspace_id=UUID(ratings.ws)), db=s)
    finally:
        s.close()


def _read(ratings, params, key=None):
    reply = call_tool(ratings.client, key or ratings.key, ACTION, params)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def test_a_key_reads_the_routes_counts_for_a_week(ratings):
    week = _read(ratings, {"time_range": "7d"})
    assert week == _route(ratings, "7d")
    assert (week["total_feedback"], week["thumbs_up_pct"], week["thumbs_down_pct"]) == (4, 50.0, 25.0)
    assert (week["avg_rating"], week["correction_count"], week["time_range"]) == (3.33, 1, "7d")


def test_all_time_counts_the_older_rating_and_the_default_is_a_week(ratings):
    ever = _read(ratings, {"time_range": "all"})
    assert ever == _route(ratings, "all") and ever["total_feedback"] == 5
    assert _read(ratings, {})["time_range"] == "7d"


def test_the_answer_is_counts_and_nothing_of_a_rating_or_another_workspace(ratings):
    said = str(_read(ratings, {"time_range": "all"}))
    for words in (PRIVATE_QUERY, PRIVATE_ANSWER, PRIVATE_CORRECTION, "document_ids", "user_id", "[11, 12]"):
        assert words not in said


def test_an_unknown_time_range_is_refused(ratings):
    reply = call_tool(ratings.client, ratings.key, ACTION, {"time_range": "1y"})
    assert reply["isError"] is True and TIME_RANGE_REFUSAL in tool_text(reply)


def test_a_key_without_analytics_read_is_refused(ratings):
    key = mint_server_key(ratings.new_session, ratings.ws, AGENTS_ONLY)["key"]
    reply = call_tool(ratings.client, key, ACTION, {"time_range": "7d"})
    assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL)
