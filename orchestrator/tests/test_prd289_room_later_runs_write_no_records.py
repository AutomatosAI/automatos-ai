"""PRD-289 §5.11: a room's later run writes no side records of what it read.

A few reads keep a record of their own as they read: the code graph's query log (with the query's words) and a
document's ``last_accessed`` among them. A check-in skips them (``core.read_only_call.reading_only``), and a room's
later run is marked the same way, for the whole run and nothing outside it: a scheduled task's run
(``services.rooms.schedules.runs_in_its_room``) and a Watch's check (``services.rooms.watch_runs.checked_in_its_room``).

* Under a later run a code graph search logs no row and a document search stamps no document;
* the same reads in the room's live turn still keep their records;
* the run's post is still saved, and the task's run is still counted.

The agent's run and the decision step are recorded fakes that read as a search does (the code graph's own
``_log_query``, the documents' own ``_schedule_access_tracking``, off the event loop); the record sinks are
recorded instead of written. Real Postgres for the room, its task and its post. Not run locally: CI is the first
run.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import text

from core.read_only_call import only_reading
from core.security.room_turn import room_turn
from services.scheduled_task_service import ScheduledTaskService
from tests.helpers_prd289_rooms import db_session, rooms_on, settle, world  # noqa: F401
from tests.helpers_prd289_schedules import a_row, live, quiet, tasks, the_row  # noqa: F401
from tests.helpers_prd289_watches import a_rooms_watch, heard, room_lines, ticket  # noqa: F401

FIXTURES = (db_session, rooms_on, world, tasks, quiet, heard)
SAID = "Checklist: 3 of 5 done."
QUERY = "launch plan"
DOCUMENT_ID = 716


class _LogSession:
    """The session the code graph's query log writes on: each row's query text, recorded."""

    def __init__(self, kept: NS) -> None:
        self.kept = kept

    def execute(self, statement, params):
        self.kept.logs.append(params["query_text"])

    def commit(self) -> None:
        return None

    def rollback(self) -> None:
        return None


@pytest.fixture
def kept(monkeypatch):
    """What the reads keep of their own: the query log's rows and the documents stamped, recorded."""
    from modules.rag import access_tracking

    records = NS(logs=[], stamps=[], reading_only=[])
    monkeypatch.setattr(access_tracking, "_stamp", lambda ids, workspace_id: records.stamps.append(sorted(ids)))
    return records


async def _read_as_a_search_does(kept: NS) -> None:
    """A code graph search's log and a document search's stamp, through their own seams."""
    from modules.codegraph.codegraph_service import CodeGraphService
    from modules.rag.service import RAGService

    kept.reading_only.append(only_reading())
    graph = CodeGraphService.__new__(CodeGraphService)
    graph.db = _LogSession(kept)
    graph._log_query(1, "semantic", QUERY, 3, 2.0, "ws-1")
    rag = RAGService.__new__(RAGService)
    rag._schedule_access_tracking([{"metadata": {"document_id": DOCUMENT_ID}}], "ws-1")
    await asyncio.gather(*list(getattr(rag, "_pending_tracking", set())))


@pytest.fixture
def agent_reads(monkeypatch, kept):
    """The agent's run reads as a search does, then answers; chat and room events and the owner's notice are
    recorded instead of sent."""
    import modules.agents.factory.agent_factory as factory_mod
    import services.board_events as board_events
    import services.notification_events.auto_message as auto_message

    class _Factory:
        def __init__(self, db_session=None):
            pass

        async def execute_with_prompt(self, **kwargs):
            await _read_as_a_search_does(kept)
            return {"response": SAID}

    monkeypatch.setattr(factory_mod, "AgentFactory", _Factory)
    monkeypatch.setattr(board_events, "notify_chat_event", lambda db, **kw: None)
    monkeypatch.setattr(board_events, "notify_room_event", lambda db, **kw: None)
    monkeypatch.setattr(auto_message, "announce", lambda message, source: None)
    return kept


def _room_posts(world):
    world.db.expire_all()
    rows = world.db.execute(text("SELECT author_agent_id, parts FROM messages WHERE chat_id = :c ORDER BY id"),
                            {"c": world.room.id}).fetchall()
    return [(row.author_agent_id, row.parts[0]["text"]) for row in rows]


def test_a_rooms_scheduled_run_keeps_no_record_of_what_it_read_and_still_posts(tasks, quiet, agent_reads):
    world = tasks
    task_id = a_row(world, origin=world.room.id, payload={"origin_room": {"asker_id": world.ed.pk}})
    settle(world.db)

    asyncio.run(ScheduledTaskService._deliver(world.db, the_row(world, task_id), task_id))

    assert agent_reads.reading_only == [True]
    assert (agent_reads.logs, agent_reads.stamps) == ([], [])
    assert _room_posts(world) == [(world.scout, SAID)]
    assert the_row(world, task_id).run_count == 1
    assert only_reading() is False


def test_the_same_reads_in_the_rooms_live_turn_keep_their_records(world, kept):
    with room_turn(live(world)):
        asyncio.run(_read_as_a_search_does(kept))

    assert kept.reading_only == [False]
    assert (kept.logs, kept.stamps) == ([QUERY], [[str(DOCUMENT_ID)]])


@pytest.fixture
def decided_after_reading(monkeypatch, kept):
    """The decision step reads as a search does and gives no score (a Watch closes on its ticket's outcome)."""
    from services.watch_decider import WatchDecider

    async def _reads_then_no_judge(self, db, watch):
        await _read_as_a_search_does(kept)
        return None

    monkeypatch.setattr(WatchDecider, "_score", _reads_then_no_judge)
    monkeypatch.setattr(WatchDecider, "_placeholders", lambda self, db, watch: [])
    return kept


def test_a_rooms_watch_check_keeps_no_record_of_what_it_read_and_still_posts(world, heard, decided_after_reading):
    from datetime import datetime, timezone

    from core.models.watches import Watch
    from services.watch_ticker import WatchTicker

    ticket_id = ticket(world)
    watch = a_rooms_watch(world, ticket_id)
    world.db.execute(text("UPDATE board_tasks SET status = 'done' WHERE id = :id"), {"id": ticket_id})
    settle(world.db)

    world.db.expire_all()
    asyncio.run(WatchTicker()._check_watch(world.db, world.db.get(Watch, watch.id),
                                           datetime(2030, 1, 1, tzinfo=timezone.utc)))
    world.db.expire_all()

    kept = decided_after_reading
    assert kept.reading_only == [True]
    assert (kept.logs, kept.stamps) == ([], [])
    assert world.db.get(Watch, watch.id).status == "passed"
    (author, said), = room_lines(world)
    assert author == world.scout and said.startswith("Watch verdict (passed)")
    assert only_reading() is False
