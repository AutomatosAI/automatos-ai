"""An agent's turn started by an ask, or by a late reply (PRD-289 Wave 2, §5.5, US-201, US-202).

The turn runs through the same path a mentioned agent's turn does (``services.rooms.turns.one_agent``: its
re-check, the room's input, the mark, the reply saved as the agent's, answering the message the turn answers).
What differs is only how the room is held:

* **One turn at a time.** A room runs one turn at a time (``holding_the_room``, the room's lock). An asker that
  WAITS for its reply holds that lock for its own turn while it waits, so an asked turn the job runs inside that
  wait (``services.rooms.ask_jobs.inside_the_askers_wait``) takes no lock (``held`` False), and sets and clears no
  marker of the room's: the room's lock, its answering mark and its in-flight marker are the asker's turn's, which
  set them and clears them. Every other turn, an asked turn whose asker does not wait and the asker's turn a late
  reply starts included, takes the lock as a mention's turn does; when the lock cannot be had in time it raises
  ``RoomBusy`` (the job is retried by its backoff), never a "room busy" note.
* **Once.** ``ready`` (an async callable) runs once the room is had and before anything else: it claims the
  ask (or the follow-up) and re-checks who may take the turn. False runs nothing.
"""
from __future__ import annotations

from contextlib import nullcontext
from typing import Any, AsyncIterator, Awaitable, Callable

from consumers.chatbot.turn_work import ends_its_tasks
from services.rooms import turns as room_turns

Ready = Callable[[], Awaitable[bool]]


def _the_room(plan: room_turns.RoomTurnPlan, *, held: bool) -> Any:
    return room_turns.holding_the_room(plan) if held else nullcontext()


async def one_asked_turn(plan: room_turns.RoomTurnPlan, progress: room_turns.Progress, *, held: bool,
                         ready: Ready) -> AsyncIterator[str]:
    """The one agent of ``plan``'s turn, its frames as a mention's turn yields them, on a session of its own:
    with the room's lock (``held``) or inside the waiting asker's turn, with no lock and no marker of its own.
    Nothing runs when ``ready`` answers False. ``RoomBusy`` when the lock could not be had."""
    db = room_turns.SessionLocal()
    try:
        async with _the_room(plan, held=held), ends_its_tasks():
            if not await ready():
                return
            async for chunk in room_turns.one_agent(db, plan, plan.agents[0], progress):
                yield chunk
    finally:
        db.close()


__all__ = ["Ready", "one_asked_turn"]
