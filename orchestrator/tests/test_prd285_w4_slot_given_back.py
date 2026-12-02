"""PRD-285 §5.12: a slot of the in-flight limit always comes back.

An answer from a workspace's own model server holds one of its workspace's slots until it is closed.
The SDK closes every answer it reads. This file proves the net under that: an answer that is dropped
without being read or closed gives its slot back when it is collected, so a workspace's count can never
stay high after its calls are gone. The net runs in a finalizer, so it takes no lock: the slot is settled
at the next read or change of the counts.
"""
from __future__ import annotations

import gc

from core.security import pinned_http
from core.security.call_limits import CallLimits, Deadline
from tests.helpers_own_server_calls import Chunks, Clock

KEY = "workspace:a-dropped-answer"
LIMITS = CallLimits(max_seconds=60.0, max_bytes=1024, in_flight=1)


def _answer(body: Chunks) -> pinned_http._LimitedStream:
    clock = Clock()
    return pinned_http._LimitedStream(body, LIMITS, Deadline(at=LIMITS.max_seconds, clock=clock), KEY)


def test_an_answer_dropped_unread_and_unclosed_gives_its_slot_back():
    assert pinned_http.IN_FLIGHT.take(KEY, LIMITS.in_flight)
    body = Chunks([b"never read"])
    answer = _answer(body)
    assert pinned_http.IN_FLIGHT.taken(KEY) == 1

    del answer
    gc.collect()

    assert pinned_http.IN_FLIGHT.taken(KEY) == 0
    assert not body.read


def test_the_net_takes_no_lock_so_it_cannot_wait_on_a_thread_that_holds_it():
    """A finalizer can run in the middle of take or give_back, on the thread that holds the lock."""
    slots = pinned_http._InFlight()
    assert slots.take(KEY, LIMITS.in_flight)

    with slots._lock:                      # as if a finalizer ran while this thread held the lock
        slots.give_back_later(KEY)         # returns at once: nothing is waited for

    assert slots.taken(KEY) == 0           # settled at the next read
    assert slots.take(KEY, LIMITS.in_flight)


def test_an_answer_that_was_closed_gives_its_slot_back_once():
    assert pinned_http.IN_FLIGHT.take(KEY, LIMITS.in_flight)
    assert pinned_http.IN_FLIGHT.take("workspace:another", LIMITS.in_flight)
    try:
        answer = _answer(Chunks([b"x"]))
        answer.close()
        assert pinned_http.IN_FLIGHT.taken(KEY) == 0

        del answer
        gc.collect()

        # collected after close(): nothing is given back a second time, and no other count moves
        assert pinned_http.IN_FLIGHT.taken(KEY) == 0
        assert pinned_http.IN_FLIGHT.taken("workspace:another") == 1
    finally:
        pinned_http.IN_FLIGHT.give_back("workspace:another")
