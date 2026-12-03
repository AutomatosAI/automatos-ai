"""An agent's turn started by an ask, or by a late reply (PRD-289 Wave 2, §5.5, US-201, US-202).

The turn runs through the same path a mentioned agent's turn does (``services.rooms.turns.one_agent``: its
re-check, the room's input, the mark, the reply saved as the agent's, answering the message the turn answers).
What differs is only how the room is held:

* **One turn at a time.** A room runs one turn at a time (``holding_the_room``, the room's lock). An asker that
  WAITS for its reply holds that lock for its own turn while it waits, so the asked agent's turn runs inside
  the asker's turn: it takes no lock (``answering_inside_the_askers_turn``), and the room is still marked as
  answering. Every other turn, an asked turn whose asker does not wait and the asker's turn a late reply
  starts included, takes the lock as a mention's turn does; when the lock cannot be had in time it raises
  ``RoomBusy`` (the job is retried by its backoff), never a "room busy" note.
* **Once.** ``ready`` (an async callable) runs once the room is had and before anything else: it claims the
  ask (or the follow-up) and re-checks who may take the turn. False runs nothing.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator, Awaitable, Callable

from services.chat_turns import get_turn_registry
from services.rooms import turns as room_turns
from services.rooms.in_flight import clear_answering, mark_answering, room_in_flight

Ready = Callable[[], Awaitable[bool]]


@asynccontextmanager
async def answering_inside_the_askers_turn(plan: room_turns.RoomTurnPlan) -> AsyncIterator[None]:
    """The room marked answering for an asked turn that runs inside its waiting asker's turn, which holds the
    room's lock: no lock is taken here. Marks this sets are cleared here; marks the asker's turn set are left."""
    already = room_in_flight(plan.room_id)
    if not already:
        mark_answering(plan.room_id)
    try:
        await get_turn_registry().mark_inflight(plan.room_id)
        yield
    finally:
        if not already:
            clear_answering(plan.room_id)
            await get_turn_registry().clear_inflight(plan.room_id)


def _the_room(plan: room_turns.RoomTurnPlan, *, held: bool):
    return room_turns.holding_the_room(plan) if held else answering_inside_the_askers_turn(plan)


async def one_asked_turn(plan: room_turns.RoomTurnPlan, progress: room_turns.Progress, *, held: bool,
                         ready: Ready) -> AsyncIterator[str]:
    """The one agent of ``plan``'s turn, its frames as a mention's turn yields them, on a session of its own:
    with the room's lock (``held``) or inside the asker's turn. Nothing runs when ``ready`` answers False.
    ``RoomBusy`` when the lock could not be had."""
    db = room_turns.SessionLocal()
    try:
        async with _the_room(plan, held=held):
            if not await ready():
                return
            async for chunk in room_turns.one_agent(db, plan, plan.agents[0], progress):
                yield chunk
    finally:
        db.close()


__all__ = ["Ready", "answering_inside_the_askers_turn", "one_asked_turn"]
