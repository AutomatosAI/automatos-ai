"""PRD-289 Wave 2 (§5.5, US-201): the job that delivers an ask, wakes its asker, and ends it when nobody answered.

* **Deliver** (step ``ask``): the asked agent's turn runs once, through the room's own turn path, for the person
  whose message started the chain, never as a super admin, under the mark with the ask's message as the
  message it answers; its reply answers the ask's message and settles the ask. A second delivery, at once or
  later, runs nothing (the claim). A failed re-check refuses the ask with its reason and leaves the asking
  agent's note. A turn that ends in a failure note refuses the ask (``could_not_answer``).
* **The room's lock**: an ask whose asker does not wait takes the lock; when it cannot, the job raises for its
  retry, and the ask is left unclaimed. An ask whose asker waits runs inside the asker's turn: no lock.
* **Follow-up** (step ``answer``): a late reply wakes the asker once, answering the reply, counted against the
  chain limit; past it, no turn and the ask's line says ``chain_limit``.
* **Expiry** (step ``expire``): a still-waiting ask times out (``no_reply``).

Real Postgres, the room ``world``, the agent stand-in. Not run locally: CI is the first run.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import text

from config import config
from core.jobs import worker
from core.jobs.registry import kind_of
from core.models.agent_asks import (ASK_ANSWERED, ASK_REFUSED, ASK_TIMED_OUT, ASK_WAITING, REASON_AGENT_UNAVAILABLE,
                                    REASON_CHAIN_LIMIT, REASON_COULD_NOT_ANSWER, REASON_NOT_IN_ROOM, REASON_NO_REPLY,
                                    REASON_PERSON_LEFT)
from core.session_queue import SessionQueue
from services.chat_turns import TurnRegistry
from services.rooms import ask_jobs, members
from services.rooms import turns as room_turns
from services.rooms.ask_delivery import NOTE_ORIGIN
from services.rooms.ask_jobs import ANSWER_KEY, ASK_KIND, SLOTS
from services.rooms.audit import ROOM_AGENT_REPLIED, ROOM_ASK_REFUSED, ROOM_ASK_TIMED_OUT
from tests.helpers_prd289_asks import (BODY, an_ask, ask_tables, asks, audit_rows, call, mark,  # noqa: F401
                                       messages, posted, queued, the_ask)
from tests.helpers_prd289_rooms import db_session, rooms_on, settle, world  # noqa: F401
from tests.helpers_prd289_turns import NOTE, turns  # noqa: F401

FIXTURES = (db_session, rooms_on, world, turns, asks, ask_tables)


class _LocalOnly(TurnRegistry):
    """The turn registry, process-local: no Redis marker is read or written."""

    def _client(self):
        return None


class _NeverFree:
    """A session queue whose lock is never had in time."""

    @asynccontextmanager
    async def acquire(self, key):
        raise asyncio.TimeoutError
        yield  # pragma: no cover


@pytest.fixture(autouse=True)
def local_room(monkeypatch):
    local = _LocalOnly()
    for where in ("services.chat_turns", "services.rooms.turns", "services.rooms.ask_turns"):
        monkeypatch.setattr(f"{where}.get_turn_registry", lambda: local)
    monkeypatch.setattr(room_turns, "get_session_queue", lambda queue=SessionQueue(): queue)


def _accepted(world, asks):
    """Scout's ask of Ada, without a wait, made through the tool; the row."""
    root = posted(world)
    answer = call(world, "ask_agent", mark(world, world.scout, root), to="Ada", body=BODY)
    return the_ask(world, answer["ask_id"])


def _deliver(ask) -> None:
    asyncio.run(ask_jobs.deliver(str(ask.id)))


def _notes(world):
    return [m for m in messages(world) if (m.source or {}).get("origin") == NOTE_ORIGIN]


# ── the asked agent's turn ────────────────────────────────────────────────────

def test_the_asked_agent_answers_once_for_the_person_and_never_as_a_super_admin(world, asks):
    ask = _accepted(world, asks)

    _deliver(ask)

    [turn] = asks.calls
    assert (turn["agent_id"], turn["user_id"], turn["is_super_admin"]) == (asks.ada, world.ed.pk, False)
    assert (turn["mark"].message_id, turn["mark"].later, turn["mark"].asker_id) == (str(ask.message_id), False,
                                                                                    world.ed.pk)
    ask = the_ask(world, ask.id)
    reply = next(m for m in messages(world) if m.id == ask.reply_message_id)
    assert (ask.state, reply.author_agent_id, reply.reply_to_message_id) == (ASK_ANSWERED, asks.ada, ask.message_id)
    assert ask.delivered_at is not None and ask.answered_at is not None
    [row] = audit_rows(world, ROOM_AGENT_REPLIED)
    assert (row.actor_type, row.details["actorAgentId"]) == ("agent", asks.ada)
    assert [job.idempotency_key for job in queued(world)].count(ANSWER_KEY.format(ask_id=ask.id)) == 1


def test_a_delivery_made_twice_runs_the_agent_once(world, asks):
    ask = _accepted(world, asks)

    _deliver(ask)
    _deliver(ask)

    assert [turn["agent_id"] for turn in asks.calls] == [asks.ada]


def test_two_deliveries_at_once_run_the_agent_once(world, asks):
    ask = _accepted(world, asks)

    async def _both():
        await asyncio.gather(ask_jobs.deliver(str(ask.id)), ask_jobs.deliver(str(ask.id)))

    asyncio.run(_both())

    assert [turn["agent_id"] for turn in asks.calls] == [asks.ada]


def _ada_left(world, asks):
    members.mark_left(world.db, world.room.id, agent_id=asks.ada)


def _ada_paused(world, asks):
    world.db.execute(text("UPDATE agents SET status = 'paused' WHERE id = :id"), {"id": asks.ada})


def _scout_left(world, asks):
    members.mark_left(world.db, world.room.id, agent_id=world.scout)


def _ed_left(world, asks):
    members.mark_left(world.db, world.room.id, user_id=world.ed.pk)


def _ed_now_a_viewer(world, asks):
    world.db.execute(text("UPDATE workspace_members SET role = 'viewer' WHERE user_id = :u"), {"u": world.ed.pk})


@pytest.mark.parametrize("change, reason, noted", [
    (_ada_left, REASON_NOT_IN_ROOM, True),
    (_ada_paused, REASON_AGENT_UNAVAILABLE, True),
    (_scout_left, REASON_NOT_IN_ROOM, False),
    (_ed_left, REASON_PERSON_LEFT, True),
    (_ed_now_a_viewer, REASON_PERSON_LEFT, True),
], ids=["asked agent left", "asked agent cannot answer", "asking agent left", "person left the room",
        "person may no longer run agents"])
def test_a_failed_recheck_refuses_the_ask_and_runs_nothing(world, asks, change, reason, noted):
    ask = _accepted(world, asks)
    change(world, asks)
    settle(world.db)

    _deliver(ask)

    assert asks.calls == []
    ask = the_ask(world, ask.id)
    assert (ask.state, ask.reason, ask.delivered_at is not None) == (ASK_REFUSED, reason, True)
    assert len(audit_rows(world, ROOM_ASK_REFUSED)) == 1
    notes = _notes(world)
    assert [(n.author_agent_id, n.reply_to_message_id) for n in notes] == (
        [(world.scout, ask.message_id)] if noted else [])


def test_a_turn_that_ends_in_a_note_could_not_answer(world, asks):
    ask = _accepted(world, asks)
    asks.script[asks.ada] = NOTE

    _deliver(ask)

    ask = the_ask(world, ask.id)
    assert (ask.state, ask.reason, ask.reply_message_id) == (ASK_REFUSED, REASON_COULD_NOT_ANSWER, None)


def test_an_ask_that_no_longer_waits_is_not_delivered(world, asks):
    ask = _accepted(world, asks)
    world.db.execute(text("UPDATE agent_asks SET state = 'timed_out', reason = 'no_reply' WHERE id = :id"),
                     {"id": ask.id})
    settle(world.db)

    _deliver(ask)

    assert asks.calls == [] and the_ask(world, ask.id).delivered_at is None


# ── the room's lock ───────────────────────────────────────────────────────────

def test_an_ask_whose_asker_does_not_wait_waits_for_the_room_and_is_retried(world, asks, monkeypatch):
    ask = _accepted(world, asks)
    monkeypatch.setattr(room_turns, "get_session_queue", lambda: _NeverFree())

    with pytest.raises(ask_jobs.RoomStillBusy):
        _deliver(ask)

    assert asks.calls == []
    ask = the_ask(world, ask.id)
    assert (ask.state, ask.delivered_at) == (ASK_WAITING, None), "claimed only once the room is had"
    assert not [m for m in messages(world) if m.author_agent_id == asks.ada], "never a 'room busy' note"


def test_an_ask_whose_asker_waits_runs_without_the_rooms_lock(world, asks, monkeypatch):
    root = posted(world)
    ask = an_ask(world, from_agent=world.scout, to_agent=asks.ada, root=root, waits=True)
    monkeypatch.setattr(room_turns, "get_session_queue", lambda: _NeverFree())

    _deliver(ask)

    assert [turn["agent_id"] for turn in asks.calls] == [asks.ada]
    assert the_ask(world, ask.id).state == ASK_ANSWERED


# ── the follow-up ─────────────────────────────────────────────────────────────

def test_a_late_reply_wakes_the_asker_once_answering_the_reply(world, asks):
    ask = _accepted(world, asks)
    _deliver(ask)
    reply_id = the_ask(world, ask.id).reply_message_id

    asyncio.run(ask_jobs.follow_up(str(ask.id)))
    asyncio.run(ask_jobs.follow_up(str(ask.id)))

    assert [turn["agent_id"] for turn in asks.calls] == [asks.ada, world.scout]
    woken = asks.calls[-1]
    assert (woken["mark"].message_id, woken["user_id"], woken["is_super_admin"]) == (str(reply_id), world.ed.pk,
                                                                                     False)
    assert "has answered" in woken["messages"][-1]["parts"][0]["text"]
    assert the_ask(world, ask.id).followed_up_at is not None
    scouts = [m for m in messages(world) if m.author_agent_id == world.scout and m.reply_to_message_id == reply_id]
    assert len(scouts) == 1, "the asker's reply answers the reply"


def test_no_follow_up_past_the_chain_limit(world, asks):
    ask = _accepted(world, asks)
    for _ in range(config.AGENT_ASK_MAX_TURNS - 1):
        an_ask(world, from_agent=asks.bo, to_agent=asks.ada, root=str(ask.root_message_id), state=ASK_ANSWERED,
               delivered=True)
    _deliver(ask)

    asyncio.run(ask_jobs.follow_up(str(ask.id)))

    assert [turn["agent_id"] for turn in asks.calls] == [asks.ada]
    ask = the_ask(world, ask.id)
    assert (ask.state, ask.reason, ask.followed_up_at) == (ASK_ANSWERED, REASON_CHAIN_LIMIT, None)


def test_an_ask_whose_asker_waited_starts_no_follow_up(world, asks):
    root = posted(world)
    ask = an_ask(world, from_agent=world.scout, to_agent=asks.ada, root=root, waits=True)
    _deliver(ask)

    asyncio.run(ask_jobs.follow_up(str(ask.id)))

    assert [turn["agent_id"] for turn in asks.calls] == [asks.ada]
    assert queued(world) == []


# ── the expiry ────────────────────────────────────────────────────────────────

def test_the_expiry_times_out_a_still_waiting_ask(world, asks):
    ask = _accepted(world, asks)

    asyncio.run(ask_jobs.expire(str(ask.id)))

    ask = the_ask(world, ask.id)
    assert (ask.state, ask.reason) == (ASK_TIMED_OUT, REASON_NO_REPLY)
    [row] = audit_rows(world, ROOM_ASK_TIMED_OUT)
    assert (row.user_id, row.actor_type) == (None, "system")


def test_the_expiry_leaves_an_answered_ask_as_it_is(world, asks):
    ask = _accepted(world, asks)
    _deliver(ask)

    asyncio.run(ask_jobs.expire(str(ask.id)))

    assert the_ask(world, ask.id).state == ASK_ANSWERED and audit_rows(world, ROOM_ASK_TIMED_OUT) == []


# ── the job kind ──────────────────────────────────────────────────────────────

def test_the_job_runs_the_step_its_payload_names(world, asks):
    ask = _accepted(world, asks)

    asyncio.run(ask_jobs.run_ask_job(NS(id="j1", payload={"ask_id": str(ask.id), "step": "nothing"})))
    assert asks.calls == []
    asyncio.run(ask_jobs.run_ask_job(NS(id="j2", payload={"ask_id": str(ask.id), "step": "ask"})))
    assert [turn["agent_id"] for turn in asks.calls] == [asks.ada]


def test_the_kind_is_registered_with_room_for_a_whole_chain_of_waits():
    spec = kind_of(ASK_KIND)

    assert "services.rooms.ask_jobs" in worker.HANDLER_MODULES
    assert spec.concurrency == spec.workspace_concurrency == SLOTS >= config.AGENT_ASK_MAX_HOPS + 1
