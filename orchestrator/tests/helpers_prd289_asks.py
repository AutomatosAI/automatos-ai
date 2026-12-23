"""Shared stand-ins for the PRD-289 Wave 2 tests (``test_prd289_w2_*``): agents ask agents, in a room.

They run on the room ``world`` (``tests/helpers_prd289_rooms.py``: Ed, an editor, owns the room ``Launch``; Vic
is a member; the agent Scout is a member) with the agent stand-in of ``tests/helpers_prd289_turns.py``
(``turns``). ``asks`` adds two agents to the room, Ada and Bo, and hands every session the ask modules open to
the test's own (``Kept``), as ``turns`` does for the room's turns: the jobs, the claim, the state changes and the
asker's wait all write in the test's transaction. Their reads off the event loop (``asyncio.to_thread``) run inline
(``inline``): one session is never used by two threads at once. The tables the asks write (``agent_asks``,
``jobs.jobs``) are made when the test database predates them.

Not run locally: CI is the first run.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS
from typing import Any, Dict, List, Optional

import pytest
from sqlalchemy import text

from core.models.agent_asks import ASK_WAITING, AgentAsk
from core.security.room_turn import RoomTurn, room_turn
from modules.tools.discovery import handlers_room_asks
from services.rooms.ask_jobs import ASK_KIND, EXPIRE_KIND
from services.rooms.messages import save_room_message
from tests.helpers_prd289_rooms import settle
from tests.helpers_prd289_turns import Kept, more_agents

ASK_MODULES = ("services.rooms.ask_jobs", "services.rooms.ask_delivery", "services.rooms.ask_states",
               "services.rooms.ask_wait")
BODY = "What did the launch survey say about pricing?"
QUICK_POLL = 0.01


@pytest.fixture(scope="module")
def ask_tables(test_engine):
    """``agent_asks`` and ``jobs.jobs`` in the test database (made when it predates them)."""
    from core.models.jobs import Job

    Job.__table__.create(test_engine, checkfirst=True)
    AgentAsk.__table__.create(test_engine, checkfirst=True)


async def inline(fn, /, *args, **kwargs):
    """``asyncio.to_thread``, run in the caller's thread: the test has one session."""
    return fn(*args, **kwargs)


@pytest.fixture
def asks(world, turns, monkeypatch, ask_tables) -> NS:
    """Ada and Bo in the room; every session the ask modules open is the test's, and their reads off the loop run
    inline; the asker's wait polls fast."""
    for where in ASK_MODULES:
        monkeypatch.setattr(f"{where}.SessionLocal", lambda: Kept(world.db))
    monkeypatch.setattr(asyncio, "to_thread", inline)
    monkeypatch.setattr("services.rooms.ask_wait.POLL_SECONDS", QUICK_POLL)
    ada, bo = more_agents(world, "Ada", "Bo")
    return NS(turns=turns, ada=ada, bo=bo, calls=turns.calls, script=turns.script)


def posted(world, words: str = "Scout, find out about pricing", who=None) -> str:
    """A person's message in the room (Ed's), committed; its id."""
    saved = save_room_message(world.db, world.room, [{"type": "text", "text": words}],
                              author_user_id=(who or world.ed).pk)
    settle(world.db)
    return str(saved.id)


def mark(world, agent_id: int, message_id: str, *, asker=None, later: bool = False, room=None) -> RoomTurn:
    """The mark of ``agent_id``'s turn answering ``message_id`` in the room, for Ed."""
    return RoomTurn(room_id=str((room or world.room).id), workspace_id=str(world.home),
                    asker_id=(asker or world.ed).pk, agent_id=agent_id, later=later, message_id=message_id)


def call(world, action: str, turn: Optional[RoomTurn], **params) -> Dict[str, Any]:
    """A room ask action as the executor hands it on (``_agent_id`` the mark's agent unless given)."""
    handler = getattr(handlers_room_asks, action)
    sent = {"_agent_id": turn.agent_id if turn is not None else None, **params}
    if turn is None:
        return asyncio.run(handler(world.db, world.home, sent))
    with room_turn(turn):
        return asyncio.run(handler(world.db, world.home, sent))


def the_ask(world, ask_id: Any) -> AgentAsk:
    world.db.expire_all()
    return world.db.get(AgentAsk, uuid.UUID(str(ask_id)))


def ask_rows(world) -> List[AgentAsk]:
    world.db.expire_all()
    return world.db.query(AgentAsk).filter(AgentAsk.chat_id == world.room.id).order_by(AgentAsk.created_at).all()


def messages(world) -> List[Any]:
    """The room's messages, oldest first."""
    return world.db.execute(text(
        "SELECT id, author_agent_id, author_user_id, reply_to_message_id, parts, source FROM messages "
        "WHERE chat_id = :c ORDER BY created_at, id"), {"c": world.room.id}).all()


def queued(world) -> List[Any]:
    """The ask jobs (both kinds) queued for the home workspace: key, payload, run_at, kind."""
    return world.db.execute(text(
        "SELECT idempotency_key, payload, run_at, kind FROM jobs.jobs WHERE kind IN (:k, :e) "
        "AND workspace_id = CAST(:w AS uuid) ORDER BY created_at, idempotency_key"),
        {"k": ASK_KIND, "e": EXPIRE_KIND, "w": str(world.home)}).all()


def audit_rows(world, action: str) -> List[Any]:
    return world.db.execute(text(
        "SELECT user_id, actor_type, resource_id, resource_name, details FROM audit_logs "
        "WHERE workspace_id = CAST(:w AS uuid) AND action = :a ORDER BY id"),
        {"w": str(world.home), "a": action}).fetchall()


def an_ask(world, *, from_agent: int, to_agent: int, root: str, hops: int = 1, state: str = ASK_WAITING,
           reason: Optional[str] = None, reply_to: Optional[str] = None, waits: bool = False,
           delivered: bool = False, followed_up: bool = False) -> AgentAsk:
    """An ask written straight into the room: its message (the asking agent's) and its row; committed."""
    ask_id = uuid.uuid4()
    message = save_room_message(world.db, world.room, [{"type": "text", "text": f"ask {hops}"}],
                                author_agent_id=from_agent, reply_to_message_id=reply_to or root,
                                source={"origin": "agent_ask", "ask_id": str(ask_id), "to_agent_id": to_agent})
    row = AgentAsk(id=ask_id, workspace_id=world.home, chat_id=world.room.id, from_agent_id=from_agent,
                   to_agent_id=to_agent, message_id=message.id, root_message_id=uuid.UUID(root),
                   root_user_id=world.ed.pk, hops=hops, waits=waits, state=state, reason=reason)
    world.db.add(row)
    world.db.flush()
    if delivered or followed_up:
        world.db.execute(text(
            "UPDATE agent_asks SET delivered_at = CASE WHEN :d THEN clock_timestamp() END, "
            "followed_up_at = CASE WHEN :f THEN clock_timestamp() END WHERE id = :id"),
            {"d": delivered, "f": followed_up, "id": ask_id})
    settle(world.db)
    return row


def nothing_saved(world, before: int) -> bool:
    """No message, no ask and no job since the room held ``before`` messages."""
    return len(messages(world)) == before and not ask_rows(world) and not queued(world)


__all__ = ["ASK_MODULES", "BODY", "QUICK_POLL", "an_ask", "ask_rows", "ask_tables", "asks", "audit_rows", "call",
           "inline", "mark", "messages", "nothing_saved", "posted", "queued", "the_ask"]
