"""The newest memories are the newest of all of them.

Points are scrolled in the order of their random ids, so "the first 100, sorted" was a random 100: recent
activity showed old entries, and where someone left off missed this week's decisions. The real store and
service run over an in-memory Qdrant; nothing real is dialled.
"""
from __future__ import annotations

import asyncio
import contextlib
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import text

from api import memory_stats
from core.security.memory_audience import memory_reader
from evals.memory_pipeline import offline_service
from modules.memory.context_router import ContextRouter
from modules.memory.failed_read import read_failed
from modules.memory.resume_context import RESUMED
from modules.memory.retired import retired_metadata

WS = str(uuid.uuid4())
SPACE, DAILY = f"mem:{WS}", f"mem:{WS}:daily"
START = datetime(2030, 1, 1, tzinfo=timezone.utc)
MANY = 700  # more than two pages


@pytest.fixture
def service():
    return offline_service()


def _seed(service, namespace, day, content=None, workspace=WS, **metadata) -> str:
    """One memory made ``day`` days after ``START``, as the store keeps it."""
    point_id = str(uuid.uuid4())
    service._durable._client.points[point_id] = ([0.0], {
        "namespace": namespace, "workspace_id": workspace, "content": content or f"day {day}",
        "metadata": metadata, "created_at": (START + timedelta(days=day)).isoformat()})
    return point_id


def _texts(rows) -> list:
    return [row["memory"] for row in rows]


def _newest(service, *args, **kwargs) -> list:
    return _texts(asyncio.run(service._durable.get_newest(*args, **kwargs)))


def test_the_newest_are_found_however_many_there_are_and_wherever_they_are_scrolled(service):
    for n in range(MANY):
        _seed(service, SPACE, day=(n * 37) % MANY)  # 37 and 700 share no factor: each day once, out of order
    assert _newest(service, SPACE, 3) == [f"day {MANY - 1}", f"day {MANY - 2}", f"day {MANY - 3}"]


def test_a_replaced_or_limited_memory_does_not_use_up_the_limit(service):
    _seed(service, SPACE, 1, "still true")
    _seed(service, SPACE, 2, "replaced", **retired_metadata({}, "the-new-one", START.isoformat()))
    _seed(service, SPACE, 3, "for finance", audience=["finance"])
    with memory_reader(frozenset({"sales"})):
        assert _newest(service, SPACE, 1) == ["still true"]
    assert _newest(service, SPACE, 1) == ["for finance"]  # a person reads everything


def test_other_namespaces_and_workspaces_are_read_only_when_asked_for(service):
    _seed(service, SPACE, 1, "the workspace's")
    _seed(service, f"{SPACE}:agent:7", 2, "an agent's")
    _seed(service, f"mem:{uuid.uuid4()}", 3, "another workspace's")
    assert _newest(service, SPACE, 9) == ["the workspace's"]
    assert _newest(service, SPACE, 9, also_namespaces=(f"{SPACE}:agent:7",)) == ["an agent's", "the workspace's"]


def test_where_someone_left_off_is_the_newest_decisions_and_open_loops(service):
    _seed(service, SPACE, 1, "a decision", type="decision")
    _seed(service, SPACE, 2, "an open loop", category="open_loop")
    for day in range(3, 303):
        _seed(service, SPACE, day, type="user_fact")
    assert _texts(asyncio.run(service.get_newest_memories(WS, limit=5, any_of=RESUMED))) == [
        "an open loop", "a decision"]


def test_recent_activity_is_the_latest_days_entries(service):
    # The offline service answers no daily log; here the real method reads the store.
    del service.get_all_daily_logs
    today = datetime.now(timezone.utc).date()
    for ago in range(400):
        day = today - timedelta(days=ago)
        _seed(service, DAILY, (day - START.date()).days, f"entry of {ago} days ago", date=day.isoformat())
    assert _texts(asyncio.run(service.get_all_daily_logs(WS, limit=10, days=3))) == [
        "entry of 0 days ago", "entry of 1 days ago", "entry of 2 days ago"]
    assert _texts(asyncio.run(service.get_all_daily_logs(WS, limit=2))) == [
        "entry of 0 days ago", "entry of 1 days ago"]


def _broken(service, monkeypatch) -> None:
    async def scroll(**_kwargs):
        raise ConnectionError("the store did not answer")

    monkeypatch.setattr(service._durable._client, "scroll", scroll)


def test_a_store_that_does_not_answer_is_never_read_as_no_memories(service, monkeypatch):
    _broken(service, monkeypatch)
    assert read_failed(asyncio.run(service.get_newest_memories(WS)))
    assert read_failed(asyncio.run(service.read_every_scope(WS, [7], limit=5)))


# ── the Memory page's read ──────────────────────────────────────────────────

@pytest.mark.parametrize("query", ["tea", None], ids=["a search", "the newest"])
def test_the_memory_page_reads_every_scope_at_once_and_says_which(service, monkeypatch, query):
    for words, agent_id in (("tea for all", None), ("tea for seven", 7), ("tea for nine", 9)):
        asyncio.run(service.store_long_term(WS, words, agent_id=agent_id))
    asyncio.run(service.store_daily_log(WS, "tea today"))
    asyncio.run(service.store_long_term(WS, "tea for a deleted agent", agent_id=11))
    embeddings, embed = [], service._durable._embedder.generate_embedding

    async def counted(words):
        embeddings.append(words)
        return await embed(words)

    monkeypatch.setattr(service._durable._embedder, "generate_embedding", counted)
    rows = asyncio.run(memory_stats._fetch_all_scoped_memories(service, WS, [7, 9], limit=10, query=query))

    assert sorted((label, row["memory"]) for label, row in rows) == [
        ("agent", "tea for nine"), ("agent", "tea for seven"), ("daily", "system: tea today"), ("global", "tea for all")]
    assert embeddings == ([query] if query else [])


def test_a_busy_daily_log_never_crowds_the_memories_off_the_page(service):
    _seed(service, SPACE, 1, "the workspace's")
    _seed(service, f"{SPACE}:agent:7", 2, "an agent's")
    for day in range(3, 103):
        _seed(service, DAILY, day)
    rows = asyncio.run(memory_stats._fetch_all_scoped_memories(service, WS, [7], limit=5))
    assert [(label, row["memory"]) for label, row in rows if label != "daily"] == [
        ("agent", "an agent's"), ("global", "the workspace's")]
    assert [row["memory"] for label, row in rows if label == "daily"] == [f"day {n}" for n in range(102, 97, -1)]


# ── the documents Auto is told it can search ────────────────────────────────

def test_documents_are_counted_when_they_can_be_searched(db_session, seed_workspace, monkeypatch):
    @contextlib.contextmanager
    def session():
        yield db_session

    monkeypatch.setattr("core.database.database.get_db_session", session)
    ws, other = seed_workspace(), seed_workspace()
    for workspace, status in ((ws, "completed"), (ws, "processed"), (ws, "failed"), (ws, "processing"),
                              (other, "completed")):
        db_session.execute(text(
            "INSERT INTO documents (filename, workspace_id, team_access, status, upload_date) "
            "VALUES ('a.txt', CAST(:w AS uuid), '{}', :s, NOW())"), {"w": workspace, "s": status})
    assert ContextRouter._query_workspace_capabilities(ws)["doc_count"] == 2
