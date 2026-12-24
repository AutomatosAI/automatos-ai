"""PRD-289 Wave 2 (§5.5, US-201): the job that delivers an ask, wakes its asker, and ends it when nobody answered.

* **Deliver** (step ``ask``): the asked agent's turn runs once, through the room's own turn path, for the person
  whose message started the chain, never as a super admin, under the mark with the ask's message as the
  message it answers; its reply answers the ask's message and settles the ask. A second delivery, at once or
  later, runs nothing (the claim). A failed re-check refuses the ask with its reason and leaves the asking
  agent's note. A turn that ends in a failure note refuses the ask (``could_not_answer``).
* **The room's lock**: an ask whose asker does not wait takes the lock; when it cannot, the job raises for its
  retry, and the ask is left unclaimed. An ask whose asker waits runs inside the asker's turn with no lock only
  while a turn has the room, in this process or another worker, and the ask is younger than the longest wait and
  its grace; otherwise it takes the lock. Inside the wait it sets and clears no marker of the room's, is stopped when the
  asker's wait and the grace are up, and its reply is not saved once the ask no longer waits.
* **Rooms off**: the delivery and the follow-up run nothing; the expiry still ends the ask.
* **Off the loop**: the reads and the claims run through ``asyncio.to_thread``.
* **Follow-up** (step ``answer``): a late reply wakes the asker once, answering the reply, counted against the
  chain limit; past it, no turn and the ask's line says ``chain_limit``.
* **Expiry** (its own kind, ``room_ask.expire``, with its own slots): a still-waiting ask times out
  (``no_reply``), and the room is told (``room_changed`` for the ask's message). One that fails is raised, so the
  queue runs it again.

Real Postgres, the room ``world``, the agent stand-in. Not run locally: CI is the first run.
"""
from __future__ import annotations

import asyncio
import time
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
from services.rooms import ask_jobs, ask_states, members
from services.rooms import turns as room_turns
from services.rooms.ask_delivery import NOTE_ORIGIN
from services.rooms.ask_jobs import ANSWER_KEY, ASK_KIND, EXPIRE_KEY, EXPIRE_KIND, EXPIRE_SLOTS, SLOTS
from services.rooms.audit import ROOM_AGENT_REPLIED, ROOM_ASK_REFUSED, ROOM_ASK_TIMED_OUT
from services.rooms.in_flight import clear_answering, mark_answering, room_in_flight
from tests.helpers_prd289_asks import (BODY, an_ask, ask_tables, asks, audit_rows, call, inline,  # noqa: F401
                                       mark, messages, posted, queued, the_ask)
from tests.helpers_prd289_rooms import db_session, rooms_on, settle, world  # noqa: F401
from tests.helpers_prd289_turns import NOTE, FakeAgent, turns  # noqa: F401
from tests.helpers_room_lock import SharedRedis, lock_of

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
    for where in ("services.chat_turns", "services.rooms.turns"):
        monkeypatch.setattr(f"{where}.get_turn_registry", lambda: local)
    monkeypatch.setattr(room_turns, "get_session_queue", lambda queue=SessionQueue(): queue)
    return local


@pytest.fixture
def askers_turn(world):
    """The room answering in this process, as a waiting asker's turn marks it; cleared afterwards."""
    mark_answering(str(world.room.id))
    yield
    clear_answering(str(world.room.id))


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


def _waiting_ask(world, asks):
    return an_ask(world, from_agent=world.scout, to_agent=asks.ada, root=posted(world), waits=True)


def test_an_ask_whose_asker_waits_in_this_process_runs_without_the_rooms_lock(world, asks, monkeypatch,
                                                                              askers_turn):
    ask = _waiting_ask(world, asks)
    monkeypatch.setattr(room_turns, "get_session_queue", lambda: _NeverFree())

    _deliver(ask)

    assert [turn["agent_id"] for turn in asks.calls] == [asks.ada]
    assert the_ask(world, ask.id).state == ASK_ANSWERED


def test_an_ask_whose_asker_waits_in_another_worker_runs_without_the_rooms_lock(world, asks, local_room,
                                                                                monkeypatch):
    ask, shared, lock = _waiting_ask(world, asks), SharedRedis(), lock_of(world.room.id)
    shared.values[lock] = "the asker's turn"
    monkeypatch.setattr(local_room, "_client", lambda: shared)
    monkeypatch.setattr(room_turns, "get_session_queue", lambda: _NeverFree())

    _deliver(ask)

    assert [turn["agent_id"] for turn in asks.calls] == [asks.ada]
    assert the_ask(world, ask.id).state == ASK_ANSWERED
    assert shared.values[lock] == "the asker's turn", "the lock is the asker's to let go"


def test_a_waiting_ask_takes_the_rooms_lock_when_no_turn_has_the_room(world, asks, monkeypatch):
    ask = _waiting_ask(world, asks)
    monkeypatch.setattr(room_turns, "get_session_queue", lambda: _NeverFree())

    with pytest.raises(ask_jobs.RoomStillBusy):
        _deliver(ask)

    assert asks.calls == [] and the_ask(world, ask.id).delivered_at is None


def test_a_waiting_ask_older_than_the_wait_and_its_grace_takes_the_rooms_lock(world, asks, monkeypatch,
                                                                              askers_turn):
    ask = _waiting_ask(world, asks)
    world.db.execute(text("UPDATE agent_asks SET created_at = clock_timestamp() - make_interval(secs => :s) "
                          "WHERE id = :id"),
                     {"s": config.AGENT_ASK_MAX_WAIT_SECONDS + ask_jobs.WAIT_GRACE_SECONDS + 1, "id": ask.id})
    settle(world.db)
    monkeypatch.setattr(room_turns, "get_session_queue", lambda: _NeverFree())

    with pytest.raises(ask_jobs.RoomStillBusy):
        _deliver(ask)

    assert asks.calls == [] and the_ask(world, ask.id).delivered_at is None


def test_inside_the_wait_the_turn_sets_and_clears_no_marker_of_the_rooms(world, asks, local_room, monkeypatch,
                                                                       askers_turn):
    ask = _waiting_ask(world, asks)
    touched = []

    async def _mark(key):
        touched.append(("mark", key))

    async def _clear(key):
        touched.append(("clear", key))

    monkeypatch.setattr(local_room, "mark_inflight", _mark)
    monkeypatch.setattr(local_room, "clear_inflight", _clear)
    seen = []
    asks.script[asks.ada] = lambda db: seen.append(room_in_flight(str(world.room.id)))

    _deliver(ask)

    assert seen == [True] and touched == []
    assert room_in_flight(str(world.room.id)), "the asker's mark is the asker's to clear"


class _Slow(FakeAgent):
    """Ada's turn runs far longer than any wait; every other agent as ``FakeAgent``."""

    finished = []

    async def stream_response_with_agent(self, *, agent_id, **kwargs):
        if agent_id == self.slow:
            await asyncio.sleep(SLOW_S)
            self.finished.append(agent_id)
        async for chunk in super().stream_response_with_agent(agent_id=agent_id, **kwargs):
            yield chunk


SLOW_S = 60
QUICK_WAIT_S = 1
GRACE_S = 0.2
STOPPED_WITHIN_S = 15


def test_inside_the_wait_the_turn_is_stopped_when_the_wait_and_its_grace_are_up(world, asks, monkeypatch,
                                                                               askers_turn):
    _Slow.slow, _Slow.finished = asks.ada, []
    monkeypatch.setattr("services.rooms.turns.streaming_service",
                        lambda db, workspace_id: _Slow(db, workspace_id, asks.calls, asks.script))
    monkeypatch.setattr(config, "AGENT_ASK_MAX_WAIT_SECONDS", QUICK_WAIT_S)
    monkeypatch.setattr(ask_jobs, "WAIT_GRACE_SECONDS", GRACE_S)
    ask = _waiting_ask(world, asks)
    started = time.monotonic()

    _deliver(ask)

    assert time.monotonic() - started < STOPPED_WITHIN_S
    assert _Slow.finished == [], "the turn was cancelled, not run to its end"
    assert the_ask(world, ask.id).delivered_at is not None


def test_a_turn_inside_the_wait_saves_no_reply_once_the_ask_no_longer_waits(world, asks, askers_turn):
    ask = _waiting_ask(world, asks)

    def _the_asker_stops_waiting(db):
        db.execute(text("UPDATE agent_asks SET state = 'timed_out', reason = 'no_reply' WHERE id = :id"),
                   {"id": ask.id})
        db.commit()

    asks.script[asks.ada] = _the_asker_stops_waiting
    before = len(messages(world))

    _deliver(ask)

    assert [turn["agent_id"] for turn in asks.calls] == [asks.ada]
    ask = the_ask(world, ask.id)
    assert (ask.state, ask.reply_message_id, ask.answered_at) == (ASK_TIMED_OUT, None, None)
    assert len(messages(world)) == before, "no reply and no note is posted for it"
    assert audit_rows(world, ROOM_AGENT_REPLIED) == []


def test_a_turn_inside_the_wait_saves_its_reply_while_the_ask_still_waits(world, asks, askers_turn):
    ask = _waiting_ask(world, asks)

    _deliver(ask)

    ask = the_ask(world, ask.id)
    reply = next(m for m in messages(world) if m.id == ask.reply_message_id)
    assert (ask.state, reply.author_agent_id) == (ASK_ANSWERED, asks.ada)


# ── rooms switched off ────────────────────────────────────────────────────────

def test_with_rooms_off_the_delivery_and_the_follow_up_run_nothing_and_the_expiry_still_ends_the_ask(
        world, asks, monkeypatch):
    waiting = _accepted(world, asks)
    answered = _accepted(world, asks)
    _deliver(answered)
    calls_before, messages_before = len(asks.calls), len(messages(world))
    monkeypatch.setattr(config, "ROOMS_ENABLED", False)

    _deliver(waiting)
    asyncio.run(ask_jobs.follow_up(str(answered.id)))

    assert len(asks.calls) == calls_before and len(messages(world)) == messages_before
    assert (the_ask(world, waiting.id).delivered_at, the_ask(world, answered.id).followed_up_at) == (None, None)
    asyncio.run(ask_jobs.expire(str(waiting.id)))
    ended = the_ask(world, waiting.id)
    assert (ended.state, ended.reason) == (ASK_TIMED_OUT, REASON_NO_REPLY)


# ── off the event loop ────────────────────────────────────────────────────────

def test_the_reads_and_the_claims_run_off_the_event_loop(world, asks, monkeypatch):
    ran_in_a_thread = []

    async def _recorded(fn, /, *args, **kwargs):
        ran_in_a_thread.append(fn.__name__)
        return await inline(fn, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", _recorded)
    ask = _accepted(world, asks)
    _deliver(ask)
    asyncio.run(ask_jobs.follow_up(str(ask.id)))
    waited = call(world, "ask_agent", mark(world, world.scout, posted(world)), to="Bo", body=BODY, wait_seconds=0.05)

    assert {"read_ask", "plan_for", "claimed_and_checked", "follow_up_claimed", "read_outcome"} <= set(
        ran_in_a_thread), ran_in_a_thread
    assert waited["state"] == ASK_TIMED_OUT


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

def test_the_expiry_times_out_a_still_waiting_ask_and_tells_the_room(world, asks, monkeypatch):
    ask = _accepted(world, asks)
    events = []
    monkeypatch.setattr(ask_states, "notify_room_event", lambda db, **ids: events.append(ids))

    asyncio.run(ask_jobs.run_expire_job(NS(id="j1", payload={"ask_id": str(ask.id)})))

    ask = the_ask(world, ask.id)
    assert (ask.state, ask.reason) == (ASK_TIMED_OUT, REASON_NO_REPLY)
    [row] = audit_rows(world, ROOM_ASK_TIMED_OUT)
    assert (row.user_id, row.actor_type) == (None, "system")
    assert events == [{"workspace_id": ask.workspace_id, "chat_id": ask.chat_id, "message_id": ask.message_id}]


def test_the_expiry_leaves_an_answered_ask_as_it_is(world, asks):
    ask = _accepted(world, asks)
    _deliver(ask)

    asyncio.run(ask_jobs.expire(str(ask.id)))

    assert the_ask(world, ask.id).state == ASK_ANSWERED and audit_rows(world, ROOM_ASK_TIMED_OUT) == []


def test_an_expiry_that_fails_is_raised_for_the_queue_and_never_into_the_askers_turn(world, asks, monkeypatch):
    ask = _accepted(world, asks)

    def _broken(db, ask_id, **_):
        raise RuntimeError("the database went away")

    monkeypatch.setattr(ask_states, "end_ask", _broken)

    with pytest.raises(RuntimeError):
        asyncio.run(ask_jobs.run_expire_job(NS(id="j1", payload={"ask_id": str(ask.id)})))
    ask_states.end_ask_now(ask.id, state=ASK_TIMED_OUT, reason=REASON_NO_REPLY)
    assert the_ask(world, ask.id).state == ASK_WAITING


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


def test_the_expiry_is_a_kind_of_its_own_with_slots_of_its_own(world, asks):
    spec = kind_of(EXPIRE_KIND)
    ask = _accepted(world, asks)

    assert EXPIRE_KIND != ASK_KIND and spec.handler is ask_jobs.run_expire_job
    assert spec.concurrency == spec.workspace_concurrency == EXPIRE_SLOTS >= 1
    kinds = {job.idempotency_key: job.kind for job in queued(world)}
    assert kinds == {str(ask.id): ASK_KIND, EXPIRE_KEY.format(ask_id=ask.id): EXPIRE_KIND}
