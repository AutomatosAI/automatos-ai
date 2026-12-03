"""PRD-289 Wave 2 (§5.5, D7, US-202, US-203): the three ask actions, called as the executor hands them on.

* Each works only in a room's live turn: outside a room, in a later run, for a mark of another workspace, or with
  an ``_agent_id`` that is not the mark's agent, each refuses in one sentence and nothing is saved.
* ``platform_find_agent``: the other active agents of THIS room, ranked against the query; nothing about any
  other agent.
* ``platform_ask_agent``: an ask is one transaction: the asking agent's message in the room, a ``waiting`` row,
  an ids-only audit row, the delivery job and the expiry job. Refused with a sentence and nothing saved: an
  agent asking itself, an empty or over-long body, a name the room does not hold (one of another workspace, one
  of this workspace not in the room, one two agents share). Refused OUT LOUD (a message, a ``refused`` row, the
  asker told why): an asked agent that cannot answer, an asker no longer in the room, the person gone, the hop
  limit, the chain limit. Once a chain holds ``AGENT_ASK_MAX_TURNS`` refused asks, a further refusal is told to
  the asker and written nowhere (no line, no row, no audit row, no event).
* ``platform_reply_to_ask``: answers an ask addressed to the caller from another turn of the same person's chain;
  refused inside the ask's own turn, for an ask to another agent, for an ask of another person's chain, and for
  one already settled.

Real Postgres, the room ``world``. Not run locally: CI is the first run.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import text

from config import config
from core.models.agent_asks import (ASK_ANSWERED, ASK_REFUSED, ASK_TIMED_OUT, ASK_WAITING, REASON_AGENT_UNAVAILABLE,
                                    REASON_CHAIN_LIMIT, REASON_HOP_LIMIT, REASON_NOT_IN_ROOM, REASON_PERSON_LEFT)
from modules.tools.discovery import room_ask_parts as parts
from services.rooms import members
from services.rooms.ask_jobs import ANSWER_KEY, EXPIRE_KEY
from services.rooms.ask_replies import ALREADY_SETTLED, NO_SUCH_ASK, YOUR_REPLY_IS_THE_ANSWER
from services.rooms.audit import ROOM_AGENT_ASKED, ROOM_AGENT_REPLIED, ROOM_ASK_REFUSED
from tests.helpers_prd289_asks import (BODY, an_ask, ask_rows, ask_tables, asks, audit_rows, call, mark,  # noqa: F401
                                       messages, nothing_saved, posted, queued, the_ask)
from tests.helpers_prd289_rooms import agent, db_session, rooms_on, settle, world  # noqa: F401
from tests.helpers_prd289_turns import turns  # noqa: F401

FIXTURES = (db_session, rooms_on, world, turns, asks, ask_tables)
TOOLS = ("find_agent", "ask_agent", "reply_to_ask")


def _ask(world, asks, to="Ada", body=BODY, **params):
    root = posted(world)
    return root, call(world, "ask_agent", mark(world, world.scout, root), to=to, body=body, **params)


# ── only in a room's live turn ────────────────────────────────────────────────

@pytest.mark.parametrize("tool", TOOLS)
def test_each_tool_outside_a_room_refuses_and_saves_nothing(world, asks, tool):
    before = len(messages(world))

    answer = call(world, tool, None, to="Ada", body=BODY, ask_id="x", query="pricing")

    assert answer["success"] is False and answer["error"] == parts.NOT_IN_A_ROOM
    assert nothing_saved(world, before)


@pytest.mark.parametrize("tool", TOOLS)
def test_each_tool_in_a_later_run_refuses_and_saves_nothing(world, asks, tool):
    root = posted(world)
    before = len(messages(world))

    answer = call(world, tool, mark(world, world.scout, root, later=True), to="Ada", body=BODY, ask_id="x")

    assert answer["success"] is False and answer["error"] == parts.NOT_IN_A_ROOM
    assert nothing_saved(world, before)


@pytest.mark.parametrize("tool", TOOLS)
def test_each_tool_for_an_agent_that_is_not_the_marks_refuses(world, asks, tool):
    root = posted(world)
    before = len(messages(world))

    answer = call(world, tool, mark(world, world.scout, root), _agent_id=asks.ada, to="Bo", body=BODY, ask_id="x")

    assert answer["success"] is False and answer["error"] == parts.NOT_IN_A_ROOM
    assert nothing_saved(world, before)


def test_a_mark_of_another_workspace_refuses(world, asks):
    root = posted(world)
    before = len(messages(world))

    answer = call(world, "ask_agent", replace(mark(world, world.scout, root), workspace_id=str(world.away)),
                  to="Ada", body=BODY)

    assert answer["success"] is False and nothing_saved(world, before)


# ── platform_find_agent ───────────────────────────────────────────────────────

@pytest.fixture
def ranked(monkeypatch):
    """The two scorers, fixed: the matcher prefers whoever is named in ``prefer``."""
    prefer = {}

    async def _semantic(db, workspace_id, query, ids):
        return {}

    def _matcher(db, query, agents):
        return {a.id: prefer.get(a.id, 0.1) for a in agents}

    monkeypatch.setattr(parts, "_semantic", _semantic)
    monkeypatch.setattr(parts, "_matcher", _matcher)
    return prefer


def test_find_agent_shows_only_the_other_agents_of_this_room_that_can_answer(world, asks, ranked):
    loner = agent(world.db, world.home, "Loner")  # of the workspace, not of the room
    sleepy = agent(world.db, world.home, "Sleepy")
    members.add_member(world.db, world.room, agent_id=sleepy, added_by_user_id=world.ed.pk)
    world.db.execute(text("UPDATE agents SET status = 'paused' WHERE id = :id"), {"id": sleepy})
    world.db.execute(text("UPDATE agents SET description = :d WHERE id = :id"), {"d": "x" * 500, "id": asks.ada})
    settle(world.db)

    found = call(world, "find_agent", mark(world, world.scout, posted(world)), query="pricing")

    assert found["success"] is True
    assert sorted(card["name"] for card in found["agents"]) == ["Ada", "Bo"]
    assert {card["agent_id"] for card in found["agents"]}.isdisjoint({world.scout, loner, sleepy, world.elsewhere})
    ada = next(card for card in found["agents"] if card["name"] == "Ada")
    assert set(ada) == {"agent_id", "name", "job_title", "description", "skills", "score"}
    assert len(ada["description"]) == parts.DESCRIPTION_CHARS


def test_find_agent_ranks_against_the_query(world, asks, ranked):
    ranked[asks.bo] = 0.9

    found = call(world, "find_agent", mark(world, world.scout, posted(world)), query="pricing")

    assert [card["name"] for card in found["agents"]] == ["Bo", "Ada"]


# ── platform_ask_agent: an accepted ask ───────────────────────────────────────

def test_an_ask_is_a_message_a_waiting_row_an_audit_row_and_its_two_jobs(world, asks):
    root, answer = _ask(world, asks)

    assert answer["success"] is True and answer["state"] == ASK_WAITING and answer["reason"] is None
    ask = the_ask(world, answer["ask_id"])
    assert (ask.from_agent_id, ask.to_agent_id, ask.hops, ask.waits) == (world.scout, asks.ada, 1, False)
    assert (str(ask.root_message_id), ask.root_user_id, ask.delivered_at) == (root, world.ed.pk, None)
    said = next(m for m in messages(world) if m.id == ask.message_id)
    assert (said.author_agent_id, str(said.reply_to_message_id)) == (world.scout, root)
    assert said.parts == [{"type": "text", "text": BODY}]
    assert said.source == {"origin": "agent_ask", "ask_id": str(ask.id), "to_agent_id": asks.ada}
    [row] = audit_rows(world, ROOM_AGENT_ASKED)
    assert (row.user_id, row.actor_type, row.details["actorAgentId"]) == (None, "agent", world.scout)
    keys = {job.idempotency_key: job for job in queued(world)}
    assert set(keys) == {str(ask.id), EXPIRE_KEY.format(ask_id=ask.id)}
    expires = keys[EXPIRE_KEY.format(ask_id=ask.id)].run_at
    assert expires > datetime.now(timezone.utc) + timedelta(seconds=config.AGENT_ASK_EXPIRES_SECONDS - 60)


def test_the_agent_is_named_by_its_id_too(world, asks):
    _, answer = _ask(world, asks, to=str(asks.bo))

    assert answer["success"] is True and the_ask(world, answer["ask_id"]).to_agent_id == asks.bo


# ── platform_ask_agent: refused with a sentence, nothing saved ────────────────

@pytest.mark.parametrize("body", ["", "   ", "x" * (config.AGENT_ASK_BODY_MAX_CHARS + 1)])
def test_an_empty_or_over_long_ask_is_refused_and_nothing_is_saved(world, asks, body):
    root = posted(world)
    before = len(messages(world))

    answer = call(world, "ask_agent", mark(world, world.scout, root), to="Ada", body=body)

    assert answer["success"] is False and nothing_saved(world, before)


def test_an_agent_cannot_ask_itself(world, asks):
    root = posted(world)
    before = len(messages(world))

    answer = call(world, "ask_agent", mark(world, world.scout, root), to="Scout", body=BODY)

    assert (answer["success"], answer["error"]) == (False, parts.NOT_YOURSELF)
    assert nothing_saved(world, before)


@pytest.mark.parametrize("named", ["Nobody", "Loner", "Elsewhere", "loner-by-id", "elsewhere-by-id"])
def test_an_agent_the_room_does_not_hold_is_refused_and_nothing_is_saved(world, asks, named):
    loner = agent(world.db, world.home, "Loner")
    settle(world.db)
    to = {"loner-by-id": str(loner), "elsewhere-by-id": str(world.elsewhere)}.get(named, named)
    root = posted(world)
    before = len(messages(world))

    answer = call(world, "ask_agent", mark(world, world.scout, root), to=to, body=BODY)

    assert answer["success"] is False and answer["error"].startswith("No agent of this room is")
    assert nothing_saved(world, before)


@pytest.mark.parametrize("to", ["²", "٢", "２"], ids=["superscript two", "arabic-indic two",
                                                                  "fullwidth two"])
def test_an_id_is_ascii_digits_only(world, asks, to):
    entries = [NS(id=2, name="Ada")]

    assert parts.resolved(entries, to)["success"] is False
    root = posted(world)
    before = len(messages(world))

    answer = call(world, "ask_agent", mark(world, world.scout, root), to=to, body=BODY)

    assert answer["success"] is False and answer["error"].startswith("No agent of this room is")
    assert nothing_saved(world, before)


def test_a_name_two_agents_of_the_room_share_is_refused(world, asks):
    world.db.execute(text("UPDATE agents SET name = 'Twin' WHERE id IN (:a, :b)"), {"a": asks.ada, "b": asks.bo})
    settle(world.db)
    root = posted(world)
    before = len(messages(world))

    answer = call(world, "ask_agent", mark(world, world.scout, root), to="Twin", body=BODY)

    assert answer["success"] is False and answer["error"].startswith("More than one agent")
    assert nothing_saved(world, before)


# ── platform_ask_agent: refused out loud ──────────────────────────────────────

def _refused_out_loud(world, answer, reason):
    assert answer["success"] is False and (answer["state"], answer["reason"]) == (ASK_REFUSED, reason)
    ask = the_ask(world, answer["ask_id"])
    assert (ask.state, ask.reason, ask.waits) == (ASK_REFUSED, reason, False)
    assert any(m.id == ask.message_id for m in messages(world)), "a refused ask is still a line in the room"
    assert queued(world) == [] and len(audit_rows(world, ROOM_ASK_REFUSED)) == 1
    assert parts.REFUSED_WHY[reason] in answer["error"]


def test_an_asked_agent_that_cannot_answer_is_refused_out_loud(world, asks):
    world.db.execute(text("UPDATE agents SET status = 'paused' WHERE id = :id"), {"id": asks.ada})
    settle(world.db)

    _, answer = _ask(world, asks, wait_seconds=5)

    _refused_out_loud(world, answer, REASON_AGENT_UNAVAILABLE)


def test_an_asker_that_left_the_room_is_refused_out_loud(world, asks):
    root = posted(world)
    members.mark_left(world.db, world.room.id, agent_id=world.scout)
    settle(world.db)

    answer = call(world, "ask_agent", mark(world, world.scout, root), to="Ada", body=BODY)

    _refused_out_loud(world, answer, REASON_NOT_IN_ROOM)


def test_a_person_gone_from_the_room_is_refused_out_loud(world, asks):
    root = posted(world)
    members.mark_left(world.db, world.room.id, user_id=world.ed.pk)
    settle(world.db)

    answer = call(world, "ask_agent", mark(world, world.scout, root), to="Ada", body=BODY)

    _refused_out_loud(world, answer, REASON_PERSON_LEFT)


def test_the_hop_limit_is_refused_out_loud(world, asks):
    root = posted(world)
    deepest = an_ask(world, from_agent=asks.bo, to_agent=world.scout, root=root, hops=config.AGENT_ASK_MAX_HOPS,
                     delivered=True)

    answer = call(world, "ask_agent", mark(world, world.scout, str(deepest.message_id)), to="Ada", body=BODY)

    _refused_out_loud(world, answer, REASON_HOP_LIMIT)
    assert the_ask(world, answer["ask_id"]).hops == config.AGENT_ASK_MAX_HOPS + 1


def test_the_chain_limit_is_refused_out_loud(world, asks):
    root = posted(world)
    for _ in range(config.AGENT_ASK_MAX_TURNS):
        an_ask(world, from_agent=asks.bo, to_agent=asks.ada, root=root, state=ASK_ANSWERED, delivered=True)
    before = len(ask_rows(world))

    answer = call(world, "ask_agent", mark(world, world.scout, root), to="Ada", body=BODY)

    assert len(ask_rows(world)) == before + 1
    assert (answer["state"], answer["reason"]) == (ASK_REFUSED, REASON_CHAIN_LIMIT)


def test_one_turn_short_of_the_chain_limit_is_still_asked(world, asks):
    root = posted(world)
    for _ in range(config.AGENT_ASK_MAX_TURNS - 1):
        an_ask(world, from_agent=asks.bo, to_agent=asks.ada, root=root, state=ASK_ANSWERED, delivered=True)

    answer = call(world, "ask_agent", mark(world, world.scout, root), to="Ada", body=BODY)

    assert answer["state"] == ASK_WAITING


@pytest.mark.parametrize("refused_before, written", [(config.AGENT_ASK_MAX_TURNS - 1, True),
                                                     (config.AGENT_ASK_MAX_TURNS, False)],
                         ids=["one refusal left", "refusals spent"])
def test_past_the_chains_refused_asks_a_refusal_is_told_and_written_nowhere(world, asks, monkeypatch,
                                                                           refused_before, written):
    import services.rooms.ask_store as ask_store

    root = posted(world)
    for _ in range(refused_before):
        an_ask(world, from_agent=world.scout, to_agent=asks.bo, root=root, state=ASK_REFUSED, reason=REASON_NOT_IN_ROOM)
    world.db.execute(text("UPDATE agents SET status = 'paused' WHERE id = :id"), {"id": asks.ada})
    settle(world.db)
    events = []
    monkeypatch.setattr(ask_store, "notify_room_event", lambda db, **ids: events.append(ids))
    before = (len(messages(world)), len(ask_rows(world)))

    answer = call(world, "ask_agent", mark(world, world.scout, root), to="Ada", body=BODY)

    assert answer["success"] is False and (answer["state"], answer["reason"]) == (ASK_REFUSED, REASON_AGENT_UNAVAILABLE)
    assert parts.REFUSED_WHY[REASON_AGENT_UNAVAILABLE] in answer["error"]
    written_now = (len(messages(world)) - before[0], len(ask_rows(world)) - before[1],
                   len(audit_rows(world, ROOM_ASK_REFUSED)), len(events))
    assert written_now == ((1, 1, 1, 1) if written else (0, 0, 0, 0))
    assert (answer["ask_id"] is not None) == written


def test_a_turn_of_another_persons_chain_asks_nothing(world, asks):
    root = posted(world, who=world.vic)
    before = len(messages(world))

    answer = call(world, "ask_agent", mark(world, world.scout, root), to="Ada", body=BODY)

    assert answer["success"] is False and nothing_saved(world, before)


# ── platform_reply_to_ask ─────────────────────────────────────────────────────

def test_an_ask_is_answered_from_another_turn_and_its_asker_is_woken_once(world, asks):
    _, asked = _ask(world, asks)
    later_post = posted(world, "Ada, answer Scout's question")

    answer = call(world, "reply_to_ask", mark(world, asks.ada, later_post), ask_id=asked["ask_id"], body="Ten euros.")

    assert answer["success"] is True and answer["state"] == ASK_ANSWERED
    ask = the_ask(world, asked["ask_id"])
    reply = next(m for m in messages(world) if str(m.id) == answer["message_id"])
    assert (ask.state, ask.reply_message_id, ask.answered_at is not None) == (ASK_ANSWERED, reply.id, True)
    assert (reply.author_agent_id, reply.reply_to_message_id, reply.source) == (asks.ada, ask.message_id, None)
    [row] = audit_rows(world, ROOM_AGENT_REPLIED)
    assert (row.user_id, row.actor_type, row.details["actorAgentId"]) == (None, "agent", asks.ada)
    keys = [job.idempotency_key for job in queued(world)]
    assert keys.count(ANSWER_KEY.format(ask_id=ask.id)) == 1


def test_only_a_turn_of_the_asks_own_person_answers_it(world, asks):
    """Ed's chain asked Ada. Vic mentions Ada and her turn tries to answer Ed's ask by its id: refused as unknown,
    nothing saved. Ed's own later turn of Ada answers it."""
    _, asked = _ask(world, asks)
    before = len(messages(world))
    vics_post = posted(world, "Ada, answer that ask", who=world.vic)

    by_vic = call(world, "reply_to_ask", mark(world, asks.ada, vics_post, asker=world.vic), ask_id=asked["ask_id"],
                  body="Vic's words as the answer.")

    assert (by_vic["success"], by_vic["error"]) == (False, NO_SUCH_ASK)
    ask = the_ask(world, asked["ask_id"])
    assert (ask.state, ask.reply_message_id) == (ASK_WAITING, None)
    assert len(messages(world)) == before + 1 and audit_rows(world, ROOM_AGENT_REPLIED) == []

    by_ed = call(world, "reply_to_ask", mark(world, asks.ada, posted(world, "Ada, answer Scout")),
                 ask_id=asked["ask_id"], body="Ten euros.")

    assert by_ed["success"] is True and the_ask(world, asked["ask_id"]).state == ASK_ANSWERED


def test_inside_the_asks_own_turn_the_reply_is_the_answer(world, asks):
    _, asked = _ask(world, asks)
    ask = the_ask(world, asked["ask_id"])

    answer = call(world, "reply_to_ask", mark(world, asks.ada, str(ask.message_id)), ask_id=str(ask.id), body="Ten.")

    assert (answer["success"], answer["error"]) == (False, YOUR_REPLY_IS_THE_ANSWER)
    assert the_ask(world, ask.id).state == ASK_WAITING


@pytest.mark.parametrize("ask_id", ["to-bo", "not-an-id", "unknown"])
def test_an_ask_that_is_not_the_callers_in_this_room_is_unknown(world, asks, ask_id):
    _, asked = _ask(world, asks)
    named = {"to-bo": asked["ask_id"], "not-an-id": "x", "unknown": "6f1c7a52-6b8e-4d39-9a4b-0d2a3c1e9f00"}[ask_id]

    answer = call(world, "reply_to_ask", mark(world, asks.bo, posted(world)), ask_id=named, body="Ten.")

    assert (answer["success"], answer["error"]) == (False, NO_SUCH_ASK)
    assert the_ask(world, asked["ask_id"]).state == ASK_WAITING


def test_a_refused_ask_cannot_be_answered(world, asks):
    root = posted(world)
    refused = an_ask(world, from_agent=world.scout, to_agent=asks.ada, root=root, state=ASK_REFUSED)

    answer = call(world, "reply_to_ask", mark(world, asks.ada, posted(world)), ask_id=str(refused.id), body="Ten.")

    assert (answer["success"], answer["error"]) == (False, ALREADY_SETTLED)


def test_a_timed_out_ask_answered_late_wakes_nobody(world, asks):
    root = posted(world)
    late = an_ask(world, from_agent=world.scout, to_agent=asks.ada, root=root, state=ASK_TIMED_OUT)

    answer = call(world, "reply_to_ask", mark(world, asks.ada, posted(world)), ask_id=str(late.id), body="Ten.")

    assert answer["success"] is True and the_ask(world, late.id).state == ASK_ANSWERED
    assert queued(world) == []
