"""PRD-291 Wave 1 (US-104, D13): the run feed takes ``agent_id`` (``GET /api/activity/feed?agent_id=``).

* With it, only that agent's items come back: its routines (``heartbeat_results`` of ``source_type`` 'agent'),
  the Playbook runs it ran a step of (``recipe_executions.step_results[].agent_id``, as a number or as text,
  a run of several agents is each one's), the tickets assigned to it and (Wave 3, US-306) the chats it answered
  in (``chats.last_context['answered_by']``; a chat of several agents is each one's, and names the agent that
  answered last). A chat with no record (every chat from before it) and a room are no agent's.
* Without it, the feed is what it was: every type, every agent, the workspace watch and chats.
* Another workspace's agent, or an unknown id, gives an empty feed of the same shape, even where a row of the
  caller's workspace names that agent. Another workspace's rows never show, even where they name the
  caller's agent, and a system agent's feed (it has no workspace) is the caller's workspace's rows only.
* It combines with the type, status and period filters, and paging neither repeats nor skips.

The feed's chats are its reader's own and the workspace's visitor conversations (PRD-291 D27,
``services.activity_chat_reader``): here the reader is one person, and every chat is theirs, so the agent filter is
seen on its own. ``test_prd291_c_feed_lists_the_readers_chats`` covers which chats a reader gets.

Real Postgres (the schema ``create_all`` built), inside the suite's rolled-back transaction (``db_session``).
``heartbeat_results`` and ``agent_reports`` are made by migrations only: where the test database lacks one, it
is made here as a temporary table with the columns the feed reads, and rolled back with the rest.
Not run locally: CI is the first run.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import func, text

from api.activity import get_activity_feed
from core.models.core import Agent, BoardTask, Chat, Message, RecipeExecution, WorkflowTemplate
from core.models.rooms import CHAT_KIND_ROOM, ROOM_KIND_CHANNEL
from services.activity_service import ActivityService
from services.chat_answered_by import ANSWERED_BY_FIELD, LAST_AGENT_FIELD, LAST_AGENT_NAME_FIELD

MIGRATION_ONLY = {
    "heartbeat_results": """
        CREATE TEMP TABLE heartbeat_results (
            id SERIAL PRIMARY KEY, source_type VARCHAR(20) NOT NULL, source_id VARCHAR(255) NOT NULL,
            workspace_id UUID NOT NULL, status VARCHAR(20) NOT NULL DEFAULT 'success', findings JSONB DEFAULT '[]',
            tokens_used INTEGER DEFAULT 0, created_at TIMESTAMP DEFAULT NOW())
    """,
    "agent_reports": """
        CREATE TEMP TABLE agent_reports (
            id SERIAL PRIMARY KEY, heartbeat_result_id INTEGER, file_path VARCHAR(1024) NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW())
    """,
}
FEED_KEYS = {"items", "total", "limit", "offset"}
WIDE_PAGE = 50
NOW = datetime.utcnow().replace(microsecond=0)


def _hours_ago(hours: float) -> datetime:
    return NOW - timedelta(hours=hours)


def _agent(db, ws, name):
    agent = Agent(name=name, agent_type="custom", workspace_id=ws, status="active")
    db.add(agent)
    db.flush()
    return agent


def _system_agent(db):
    """A platform system agent: no workspace, ``is_system_agent``, so every workspace's feed may name it."""
    agent = Agent(name=f"Platform helper {uuid.uuid4().hex[:8]}", agent_type="custom", workspace_id=None,
                  status="active", is_system_agent=True)
    db.add(agent)
    db.flush()
    return agent


def _one_of_each(db, ws, agent_id, hours, owner) -> NS:
    """A routine, a done ticket, a Playbook run and a chat of ``owner``'s it answered in, for the agent, in
    workspace ``ws``."""
    return NS(routine=_routine(db, ws, "agent", agent_id, hours), task=_ticket(db, ws, agent_id, hours),
              recipe=_playbook_run(db, ws, [agent_id], hours),
              chat=_chat(db, ws, hours, _answered(agent_id), owner=owner))


def _answered(*agent_ids) -> dict:
    """The record a chat holds once ``agent_ids`` answered in it, in that order (``services.chat_answered_by``)."""
    return {LAST_AGENT_FIELD: agent_ids[-1], LAST_AGENT_NAME_FIELD: f"Agent {agent_ids[-1]}",
            ANSWERED_BY_FIELD: list(agent_ids)}


def _routine(db, ws, source_type, source_id, hours, status="success") -> str:
    row_id = db.execute(text(
        "INSERT INTO heartbeat_results (source_type, source_id, workspace_id, status, created_at) "
        "VALUES (:st, :sid, CAST(:ws AS uuid), :status, :at) RETURNING id"),
        {"st": source_type, "sid": str(source_id), "ws": str(ws), "status": status, "at": _hours_ago(hours)},
    ).scalar_one()
    return f"routine-{row_id}"


def _ticket(db, ws, agent_id, hours, status="done") -> str:
    at = _hours_ago(hours).replace(tzinfo=timezone.utc)
    task = BoardTask(workspace_id=ws, title=f"A {status} ticket", status=status, priority="medium",
                     assigned_agent_id=agent_id, started_at=at, updated_at=at)
    db.add(task)
    db.flush()
    return f"task-{task.id}"


def _playbook_run(db, ws, step_agent_ids, hours, status="completed") -> str:
    playbook = WorkflowTemplate(template_id=f"prd291-{uuid.uuid4().hex[:12]}", name="Weekly report",
                                description="Writes the weekly report", workspace_id=ws,
                                template_definition={"steps": []}, created_by="prd291-test")
    db.add(playbook)
    db.flush()
    execution_id = f"prd291-run-{uuid.uuid4().hex[:12]}"
    steps = [{"order": i + 1, "agent_id": agent_id, "status": "completed"} for i, agent_id in enumerate(step_agent_ids)]
    db.add(RecipeExecution(execution_id=execution_id, recipe_id=playbook.id, workspace_id=ws, status=status,
                           step_results=steps, started_at=_hours_ago(hours)))
    db.flush()
    return f"recipe-{execution_id}"


def _person(db) -> int:
    tag = uuid.uuid4().hex[:10]
    return db.execute(text("INSERT INTO users (username, email, is_active) VALUES (:u, :e, true) RETURNING id"),
                      {"u": f"prd291-{tag}", "e": f"prd291-{tag}@example.invalid"}).scalar_one()


def _chat(db, ws, hours, last_context, *, owner, room=False) -> str:
    """A chat of ``owner``'s in workspace ``ws`` (its message is there), started and last touched ``hours`` ago,
    holding ``last_context``; a room (``kind`` 'room', a ``room_kind``) with ``room``."""
    tag = uuid.uuid4().hex[:10]
    kind = {"kind": CHAT_KIND_ROOM, "room_kind": ROOM_KIND_CHANNEL} if room else {}
    chat = Chat(user_id=owner, workspace_id=ws, title=f"Plans {tag}", last_context=last_context,
                created_at=_hours_ago(hours), updated_at=_hours_ago(hours), **kind)
    db.add(chat)
    db.flush()
    db.add(Message(chat_id=chat.id, workspace_id=ws, role="user", parts=[{"type": "text", "text": "plans"}]))
    db.flush()
    return str(chat.id)


@pytest.fixture
def world(db_session, seed_workspace):
    """Workspace W with agents A and B, and workspace V with agent C.

    A: routines at 1h, 3h (error) and 30h; tickets at 2h (done) and 5h (in progress); Playbook runs at 4h
    (A's step, a number) and 6h (failed; B's step, then A's as text); a chat at 4.5h that A, then B,
    answered in (B answered last). B: a chat at 0.4h only B answered in, a routine at 1.5h, a blocked ticket
    at 2.5h, a run at 3.5h, its step in the 6h run and its answer in the 4.5h chat. W also holds the
    workspace watch's routine, a chat with no record (as every chat from before the record has), a chat
    C's id is recorded in, and a ticket assigned to C; and, apart, a room A answered in. V holds C's own
    routine and ticket, and, naming W's agent A, a routine, a ticket, a Playbook run and a chat. A system
    agent S (no workspace) has a routine, a ticket, a run and a chat in each of W and V.

    Every chat, in W and in V, is the reader's (``me``), the person the route's caller is.
    """
    db = db_session
    for table, ddl in MIGRATION_ONLY.items():
        if not db.execute(text("SELECT to_regclass(:t) IS NOT NULL"), {"t": table}).scalar():
            db.execute(text(ddl))
    w, v = uuid.UUID(seed_workspace()), uuid.UUID(seed_workspace())
    me = _person(db)
    a, b, c = _agent(db, w, "Analyst"), _agent(db, w, "Builder"), _agent(db, v, "Elsewhere")
    mine = NS(
        r1=_routine(db, w, "agent", a.id, 1), t1=_ticket(db, w, a.id, 2), r2=_routine(db, w, "agent", a.id, 3, "error"),
        x1=_playbook_run(db, w, [a.id], 4), t2=_ticket(db, w, a.id, 5, "in_progress"),
        x2=_playbook_run(db, w, [b.id, str(a.id)], 6, "failed"), r_old=_routine(db, w, "agent", a.id, 30),
        c1=_chat(db, w, 4.5, {**_answered(a.id, b.id), LAST_AGENT_NAME_FIELD: "Builder", "topic": "launch"}, owner=me),
    )
    theirs = NS(c=_chat(db, w, 0.4, _answered(b.id), owner=me), r=_routine(db, w, "agent", b.id, 1.5),
                t=_ticket(db, w, b.id, 2.5, "blocked"), x=_playbook_run(db, w, [b.id], 3.5))
    others = NS(watch=_routine(db, w, "orchestrator", w, 0.5), chat=_chat(db, w, 0.6, {}, owner=me),
                c_chat_here=_chat(db, w, 0.7, _answered(c.id), owner=me), c_ticket_here=_ticket(db, w, c.id, 0.25))
    room = _chat(db, w, 0.8, _answered(a.id), owner=me, room=True)
    _routine(db, v, "agent", c.id, 1)
    _ticket(db, v, c.id, 1)
    a_in_v = _one_of_each(db, v, a.id, 0.75, me)
    s = _system_agent(db)
    system_here, system_in_v = _one_of_each(db, w, s.id, 7, me), _one_of_each(db, v, s.id, 7.5, me)
    return NS(db=db, w=w, me=me, a=a, b=b, c=c, s=s, mine=mine, theirs=theirs, others=others, room=room,
              a_in_v=a_in_v, system_here=system_here, system_in_v=system_in_v, svc=ActivityService(db, w),
              ctx=NS(workspace_id=w, user=NS(id=me)))


def _ids(feed) -> list:
    return [item["id"] for item in feed["items"]]


def _route(world, agent_id=None, **asked):
    return get_activity_feed(type=asked.get("type"), status=asked.get("status"), period=asked.get("period", "7d"),
                             limit=asked.get("limit", WIDE_PAGE), offset=asked.get("offset", 0),
                             agent_id=agent_id, db=world.db, ctx=world.ctx)


# --------------------------------------------------------------------------- one agent's items


def test_with_agent_id_only_that_agents_items_of_each_linked_type_come_back(world):
    m = world.mine
    feed = _route(world, agent_id=world.a.id)

    assert set(feed) == FEED_KEYS
    assert _ids(feed) == [m.r1, m.t1, m.r2, m.x1, m.c1, m.t2, m.x2, m.r_old]
    assert feed["total"] == 8
    assert {item["type"] for item in feed["items"]} == {"routine", "task", "recipe", "chat"}


def test_a_playbook_run_or_a_chat_of_several_agents_is_each_ones(world):
    feed = _route(world, agent_id=world.b.id)

    assert _ids(feed) == [world.theirs.c, world.theirs.r, world.theirs.t, world.theirs.x, world.mine.c1,
                          world.mine.x2]


def test_a_chat_comes_back_for_an_agent_that_answered_in_it_naming_the_one_that_answered_last(world):
    """A answered in the 4.5h chat before B: it is A's item, and its agent is B, the last to answer."""
    (chat,) = _route(world, agent_id=world.a.id, type="chat")["items"]

    assert chat["id"] == world.mine.c1 and chat["type"] == "chat"
    assert chat["agent"] == {"id": world.b.id, "name": "Builder", "avatar_url": None}
    assert chat["source_url"] == f"/chat/{world.mine.c1}"


def test_a_chat_the_agent_did_not_answer_in_stays_out(world):
    """The 0.4h chat only B answered in is B's, never A's."""
    assert world.theirs.c not in _ids(_route(world, agent_id=world.a.id))
    assert world.theirs.c in _ids(_route(world, agent_id=world.b.id, type="chat"))


def test_a_chat_with_no_record_is_no_agents_item(world):
    """A chat from before the record (``last_context`` empty) is in the whole feed and in no agent's."""
    assert world.others.chat in _ids(_route(world))
    for agent in (world.a, world.b, world.s):
        assert world.others.chat not in _ids(_route(world, agent_id=agent.id))


def test_a_room_is_never_an_agents_item_even_when_its_record_names_the_agent(world):
    assert world.room not in _ids(_route(world, agent_id=world.a.id))
    assert world.room not in _ids(_route(world, agent_id=world.a.id, type="chat"))
    assert world.room not in _ids(_route(world))


# --------------------------------------------------------------------------- without the filter


def test_without_agent_id_the_feed_is_unchanged(world):
    everything = {*vars(world.mine).values(), *vars(world.theirs).values(), *vars(world.others).values(),
                  *vars(world.system_here).values()}

    unfiltered = _route(world)

    assert set(unfiltered) == FEED_KEYS
    assert set(_ids(unfiltered)) == everything
    assert unfiltered["total"] == len(everything)
    assert unfiltered == world.svc.get_feed(limit=WIDE_PAGE, reader_id=world.me)


# --------------------------------------------------------------------------- scoping


def test_another_workspaces_agent_gives_an_empty_feed(world):
    """W holds a ticket assigned to C and a chat recording C: neither shows, and the answer is the one an idle
    agent gets."""
    feed = _route(world, agent_id=world.c.id)

    assert feed == {"items": [], "total": 0, "limit": WIDE_PAGE, "offset": 0}
    assert _route(world, agent_id=world.c.id, type="chat") == feed


@pytest.mark.parametrize("kind", ["routine", "task", "recipe", "chat"])
def test_another_workspaces_rows_naming_this_workspaces_agent_stay_out(world, kind):
    """V holds a routine, a ticket, a Playbook run and a chat naming W's agent A: W's feed for A shows none of
    them, each type on its own, so each of the four item queries must keep its workspace condition."""
    elsewhere = getattr(world.a_in_v, kind)
    feed = _ids(_route(world, agent_id=world.a.id, type=kind))

    assert feed, "W's own rows of this type must show, or the test proves nothing"
    assert elsewhere not in feed


def test_a_system_agents_feed_holds_only_the_callers_workspace_rows(world):
    """A system agent (no workspace) passes the workspace check from any workspace; its feed from W is W's
    rows only, never V's."""
    feed = _route(world, agent_id=world.s.id)

    assert set(_ids(feed)) == set(vars(world.system_here).values())
    assert not set(_ids(feed)) & set(vars(world.system_in_v).values())
    assert feed["total"] == 4
    assert [item["id"] for item in feed["items"] if item["type"] == "chat"] == [world.system_here.chat]


def test_an_unknown_agent_id_gives_an_empty_feed(world):
    unknown = (world.db.query(func.max(Agent.id)).scalar() or 0) + 1000

    assert _route(world, agent_id=unknown) == {"items": [], "total": 0, "limit": WIDE_PAGE, "offset": 0}


# --------------------------------------------------------------------------- with the other filters


@pytest.mark.parametrize("asked, expected", [
    ("task", ["t1", "t2"]),
    ("chat", ["c1"]),
    ("routine,chat", ["r1", "r2", "c1", "r_old"]),
    ("recipe,task", ["t1", "x1", "t2", "x2"]),
])
def test_the_agent_filter_combines_with_the_type_filter(world, asked, expected):
    assert _ids(_route(world, agent_id=world.a.id, type=asked)) == [getattr(world.mine, k) for k in expected]


@pytest.mark.parametrize("status, expected", [
    ("attention", ["r2", "x2"]),
    ("done", ["r1", "t1", "x1", "c1", "r_old"]),
    ("working", ["t2"]),
])
def test_the_agent_filter_combines_with_the_status_filter(world, status, expected):
    """B's blocked ticket is in attention too, and stays out."""
    assert _ids(_route(world, agent_id=world.a.id, status=status)) == [getattr(world.mine, k) for k in expected]


def test_the_agent_filter_combines_with_the_period_filter(world):
    m = world.mine
    assert _ids(_route(world, agent_id=world.a.id, period="1d")) == [m.r1, m.t1, m.r2, m.x1, m.c1, m.t2, m.x2]


# --------------------------------------------------------------------------- paging


def test_paging_one_agents_feed_neither_repeats_nor_skips(world):
    whole = _ids(_route(world, agent_id=world.a.id))
    pages = [_route(world, agent_id=world.a.id, limit=2, offset=offset) for offset in (0, 2, 4, 6)]

    assert [len(page["items"]) for page in pages] == [2, 2, 2, 2]
    assert [item_id for page in pages for item_id in _ids(page)] == whole
    assert [(page["limit"], page["offset"]) for page in pages] == [(2, 0), (2, 2), (2, 4), (2, 6)]
    assert pages[-1]["total"] == len(whole)


def test_a_page_of_one_kind_says_when_there_are_more(world):
    """PRD-315 4.1: with one kind asked for, a full page's total used to be the page itself, so it read as the whole."""
    routines = _ids(_route(world, agent_id=world.a.id, type="routine"))
    assert len(routines) == 3

    first, last = (_route(world, agent_id=world.a.id, type="routine", limit=limit, offset=offset) for limit, offset in ((2, 0), (1, 2)))
    assert _ids(first) == routines[:2] and first["total"] > 2
    assert _ids(last) == routines[2:] and last["total"] == 3
