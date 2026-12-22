"""PRD-289 Wave 2 (§5.5, US-203): two asks racing for the last turn of a chain: one passes, one is refused.

The chain limit is counted under a row lock on the person's message that started the chain
(``services.rooms.ask_checks.lock_the_chain``), so two asks made at once cannot both pass. This needs two real
transactions, each on its own connection, so the rows are committed (not the suite's rolled-back transaction)
and removed at the end.

Real Postgres. Not run locally: CI is the first run.
"""
from __future__ import annotations

import threading
import uuid
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

from config import config
from core.models.agent_asks import ASK_ANSWERED, ASK_REFUSED, ASK_WAITING, REASON_CHAIN_LIMIT, AgentAsk
from core.models.core import Chat
from core.security.room_turn import RoomTurn
from services.rooms import members
from services.rooms.ask_store import record_ask
from services.rooms.messages import save_room_message
from tests.helpers_prd289_asks import BODY, ask_tables  # noqa: F401
from tests.helpers_prd289_rooms import agent, make_room, person
from tests.helpers_audit_rows import remove_audit_rows

JOIN_S = 30
_CLEANUP = (
    "DELETE FROM jobs.jobs WHERE workspace_id = CAST(:w AS uuid)",
    "DELETE FROM agent_asks WHERE workspace_id = CAST(:w AS uuid)",
    "DELETE FROM messages WHERE chat_id = CAST(:c AS uuid)",
    "DELETE FROM chat_members WHERE chat_id = CAST(:c AS uuid)",
    "DELETE FROM chats WHERE id = CAST(:c AS uuid)",
    "DELETE FROM agents WHERE workspace_id = CAST(:w AS uuid)",
    "DELETE FROM workspace_members WHERE workspace_id = CAST(:w AS uuid)",
    "DELETE FROM workspaces WHERE id = CAST(:w AS uuid)",
    "DELETE FROM users WHERE id = :u",
)


def _seed(db: Session) -> NS:
    home = uuid.uuid4()
    db.execute(text("INSERT INTO workspaces (id, name) VALUES (CAST(:id AS uuid), 'prd289-w2-race')"),
               {"id": str(home)})
    ed = person(db, home, "editor", name="Ed")
    scout, ada, bo = (agent(db, home, name) for name in ("Scout", "Ada", "Bo"))
    room = make_room(db, home, ed.pk, title="Race")
    for agent_id in (scout, ada, bo):
        members.add_member(db, room, agent_id=agent_id, added_by_user_id=ed.pk)
    root = save_room_message(db, room, [{"type": "text", "text": "go"}], author_user_id=ed.pk)
    db.commit()
    return NS(home=home, ed=ed, scout=scout, ada=ada, bo=bo, room_id=room.id, root=root.id)


def _fill_the_chain_but_one(db: Session, w: NS) -> None:
    room = db.get(Chat, w.room_id)
    for _ in range(config.AGENT_ASK_MAX_TURNS - 1):
        ask_id = uuid.uuid4()
        said = save_room_message(db, room, [{"type": "text", "text": "earlier"}], author_agent_id=w.bo,
                                 reply_to_message_id=w.root, source={"origin": "agent_ask", "ask_id": str(ask_id),
                                                                     "to_agent_id": w.ada})
        db.add(AgentAsk(id=ask_id, workspace_id=w.home, chat_id=w.room_id, from_agent_id=w.bo, to_agent_id=w.ada,
                        message_id=said.id, root_message_id=w.root, root_user_id=w.ed.pk, hops=1, waits=False,
                        state=ASK_ANSWERED))
    db.commit()


@pytest.fixture
def chain(test_engine, ask_tables, monkeypatch):  # noqa: F811
    """A room with a person's message whose chain has one turn left, committed; removed afterwards."""
    monkeypatch.setattr(config, "ROOMS_ENABLED", True)
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    db = Session(bind=test_engine)
    try:
        w = _seed(db)
        _fill_the_chain_but_one(db, w)
    finally:
        db.close()
    yield w
    with test_engine.begin() as conn:
        remove_audit_rows(conn, "workspace_id = CAST(:w AS uuid)", w=str(w.home))
        for statement in _CLEANUP:
            conn.execute(text(statement), {"w": str(w.home), "c": str(w.room_id), "u": w.ed.pk})


def _ask_at_once(test_engine, w: NS, to_agent: int, barrier: threading.Barrier, answers: list) -> None:
    db = Session(bind=test_engine)
    try:
        turn = RoomTurn(room_id=str(w.room_id), workspace_id=str(w.home), asker_id=w.ed.pk, agent_id=w.scout,
                        message_id=str(w.root))
        barrier.wait(timeout=JOIN_S)
        made = record_ask(db, db.get(Chat, w.room_id), turn, to_agent_id=to_agent, body=BODY, waits=False)
        answers.append((made.state, made.reason))
    except Exception as failed:  # noqa: BLE001 — the test reports it
        answers.append(("failed", repr(failed)))
    finally:
        db.close()


def test_two_asks_racing_for_the_last_turn_of_a_chain_cannot_both_pass(test_engine, chain):
    barrier, answers = threading.Barrier(2), []
    racers = [threading.Thread(target=_ask_at_once, args=(test_engine, chain, to, barrier, answers), daemon=True)
              for to in (chain.ada, chain.bo)]

    for racer in racers:
        racer.start()
    for racer in racers:
        racer.join(JOIN_S)

    assert sorted(answers) == sorted([(ASK_WAITING, None), (ASK_REFUSED, REASON_CHAIN_LIMIT)]), answers
