"""Short-term memory rows on Postgres: a recall counts all its rows in one statement, the decay scores every
live row by the documented formula, and a question about a time lists that time's rows.
"""
from __future__ import annotations

import contextlib
import math
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import event

from modules.memory import short_term_upkeep
from modules.memory.models import MemoryShortTerm
from modules.memory.unified_memory_service import UnifiedMemoryService

NOW = datetime(2030, 6, 15, 12, 0, tzinfo=timezone.utc)
RATE, THRESHOLD = 0.004, 0.3


@pytest.fixture
def row(db_session):
    """Adds a short-term row made ``hours`` before ``NOW``; returns its id."""
    def _add(workspace_id, hours=1.0, content="a note", **fields):
        made = MemoryShortTerm(id=uuid.uuid4(), workspace_id=workspace_id, content=content,
                               created_at=NOW - timedelta(hours=hours), last_accessed_at=NOW - timedelta(hours=hours),
                               **{"content_type": "transcript", **fields})
        db_session.add(made)
        db_session.flush()
        return str(made.id)
    return _add


@pytest.fixture
def statements(db_session):
    """The UPDATE and SELECT statements sent for the short-term table."""
    sent, connection = [], db_session.get_bind()

    def _note(conn, cursor, statement, *_):
        if "memory_short_term" in statement and not statement.lstrip().upper().startswith("INSERT"):
            sent.append(statement)

    event.listen(connection, "before_cursor_execute", _note)
    yield sent
    event.remove(connection, "before_cursor_execute", _note)


def _read(db_session, row_id):
    db_session.expire_all()
    return db_session.get(MemoryShortTerm, uuid.UUID(row_id))


def _expected(hours, importance, recalls):
    return math.exp(-RATE * hours) * (1.0 + 0.5 * importance + 0.1 * min(recalls, 10))


def test_a_recall_counts_all_its_rows_in_one_statement(db_session, seed_workspace, row, statements):
    ws, other = seed_workspace(), seed_workspace()
    recalled = [row(ws, access_count=n) for n in (0, 3)]
    not_recalled, not_theirs = row(ws), row(other)
    statements.clear()

    short_term_upkeep.mark_recalled(db_session, ws, [*recalled, not_theirs], NOW)

    assert len(statements) == 1
    assert [_read(db_session, r).access_count for r in recalled] == [1, 4]
    assert all(_read(db_session, r).last_accessed_at == NOW for r in recalled)
    assert _read(db_session, not_recalled).access_count == _read(db_session, not_theirs).access_count == 0


def test_the_decay_scores_every_live_row_by_the_formula_without_reading_one(
        db_session, seed_workspace, row, statements):
    ws = seed_workspace()
    cases = [(0.0, 0.5, 0), (24.0, 0.9, 4), (200.0, 0.6, 25), (2_000.0, 0.5, 0)]
    ids = [row(ws, hours, importance=importance, access_count=recalls) for hours, importance, recalls in cases]
    statements.clear()

    counts = short_term_upkeep.decay(db_session, ws, rate=RATE, archive_threshold=THRESHOLD, now=NOW)

    assert len(statements) == 2 and all(s.lstrip().upper().startswith("UPDATE") for s in statements)
    scores = [_read(db_session, r).decay_score for r in ids]
    assert scores == pytest.approx([_expected(*case) for case in cases], rel=1e-6)
    archived = [_read(db_session, r).archived_at for r in ids]
    assert archived == [NOW if _expected(*case) < THRESHOLD else None for case in cases]
    assert counts == {"decayed": 4, "archived": 1}


def test_a_row_too_old_for_a_double_is_archived_not_an_error(db_session, seed_workspace, row):
    ws = seed_workspace()
    ancient = row(ws, hours=24 * 365 * 25)
    assert short_term_upkeep.decay(db_session, ws, rate=10.0, archive_threshold=THRESHOLD, now=NOW) == {
        "decayed": 1, "archived": 1}
    assert _read(db_session, ancient).archived_at == NOW


def test_the_decay_leaves_archived_rows_and_other_workspaces(db_session, seed_workspace, row):
    ws, other = seed_workspace(), seed_workspace()
    earlier = NOW - timedelta(days=3)
    archived = row(ws, hours=5_000, archived_at=earlier, decay_score=0.1)
    theirs = row(other, hours=5_000)
    assert short_term_upkeep.decay(db_session, ws, rate=RATE, archive_threshold=THRESHOLD, now=NOW) == {
        "decayed": 0, "archived": 0}
    assert _read(db_session, archived).archived_at == earlier
    assert _read(db_session, theirs).archived_at is None and _read(db_session, theirs).decay_score == 1.0


def test_a_time_window_lists_its_conversations_whatever_the_noise(db_session, seed_workspace, row, monkeypatch):
    @contextlib.contextmanager
    def session():
        yield db_session

    monkeypatch.setattr("core.database.database.get_db_session", session)
    ws, other = seed_workspace(), seed_workspace()
    said = row(ws, hours=20, content="User: can the launch move?")
    row(ws, hours=60, content="User: before the window")
    row(other, hours=20, content="User: another workspace")
    for n in range(6):  # newer than the conversation, and never put in a prompt
        row(ws, hours=10 + n, content="[09:00] heartbeat", content_type="heartbeat_log")

    rows = UnifiedMemoryService._get_short_term_by_time_sync(ws, NOW - timedelta(hours=36), NOW, 5)

    assert [r["id"] for r in rows] == [said]


def test_the_conversation_that_asks_is_left_out_of_its_own_time_window(
        db_session, seed_workspace, row, monkeypatch):
    @contextlib.contextmanager
    def session():
        yield db_session

    monkeypatch.setattr("core.database.database.get_db_session", session)
    ws = seed_workspace()
    said = row(ws, hours=20, content="User: can the launch move?", metadata_={"conversation_id": "earlier"})
    of_none = row(ws, hours=21, content="Mission done", content_type="mission_summary")
    for n in range(6):  # newer than the others, and more than the limit
        row(ws, hours=1 + n, content="User: and today?", metadata_={"conversation_id": "this-one"})
    window = (ws, NOW - timedelta(hours=36), NOW, 5)

    rows = UnifiedMemoryService._get_short_term_by_time_sync(*window, "this-one")

    assert [r["id"] for r in rows] == [said, of_none]
    assert said not in [r["id"] for r in UnifiedMemoryService._get_short_term_by_time_sync(*window)]
