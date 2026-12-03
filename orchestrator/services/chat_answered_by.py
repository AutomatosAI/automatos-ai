"""PRD-291 Wave 3 (US-306, D24): a chat records the agents that answered in it.

When an agent answers a turn of an ordinary chat (never a room), the chat's ``last_context`` (the declared
JSONB column; no new column) gets three fields:

* ``agent_id`` and ``agent_name`` (``LAST_AGENT_FIELD``, ``LAST_AGENT_NAME_FIELD``): the agent that answered
  last. The run feed already names a chat's agent from these (``ActivityService._agent_from_chat_context``).
* ``answered_by`` (``ANSWERED_BY_FIELD``): every agent that has answered in the chat, a list of agent ids
  (integers) with no repeats, in the order they first answered. The run feed's agent filter reads it
  (``services.activity_agent_filter``).

Every other field of ``last_context`` (a room's ``room_field`` mark, for one) stays as it was: the three are
set with ``jsonb_set``, as ``services.rooms.field`` sets its mark.

**Two turns finishing together.** The record is ONE ``UPDATE`` whose new value is worked out from the row's
own ``last_context`` inside the statement; nothing is read first and written back. Postgres holds the row's
lock for the statement, and under READ COMMITTED a second ``UPDATE`` of the same chat waits for the first to
commit, then re-reads the row and works its value out from the committed one. So neither turn's agent is
lost, and the containment test (``@>``) keeps the list free of repeats. Turns of one chat in one process are
already one at a time (the session queue ``api.chat._produce_turn`` holds); this covers two workers.

**Never the person's turn's failure.** ``answered_by`` passes the reply's frames through unchanged and
records only after the last one has gone out. The record is written on the best-effort threads
(``core.best_effort``: off the event loop, and dropped with a log line when the connection pool has no room in
time), on a session of its own, waiting at most ``RECORD_LOCK_WAIT`` for the chat's row; any failure is logged
and the turn ends as it would have.

Nothing is filled in after the fact: a chat from before this change has no ``answered_by`` and is no agent's
in the feed.
"""
from __future__ import annotations

import logging
from typing import Any, AsyncIterator, Callable, TypeVar

from sqlalchemy import text

from core.best_effort import awaitable_off_loop
from core.models.rooms import CHAT_KIND_ROOM

logger = logging.getLogger(__name__)

LAST_AGENT_FIELD = "agent_id"
LAST_AGENT_NAME_FIELD = "agent_name"
ANSWERED_BY_FIELD = "answered_by"
# The longest the record waits for the chat's row before it gives up (logged); the turn has already answered.
RECORD_LOCK_WAIT = "2s"

T = TypeVar("T")

_LOCK_WAIT = text("SELECT set_config('lock_timeout', :wait, true)")
_RECORD = text("""
    UPDATE chats AS c
    SET last_context = jsonb_set(jsonb_set(jsonb_set(
            CASE WHEN jsonb_typeof(c.last_context) = 'object' THEN c.last_context ELSE CAST('{}' AS jsonb) END,
            ARRAY[CAST(:last_field AS text)], to_jsonb(a.id)),
            ARRAY[CAST(:name_field AS text)], COALESCE(to_jsonb(a.name), CAST('null' AS jsonb))),
            ARRAY[CAST(:set_field AS text)],
            CASE
                WHEN COALESCE(jsonb_typeof(c.last_context -> CAST(:set_field AS text)), '') <> 'array'
                    THEN jsonb_build_array(a.id)
                WHEN (c.last_context -> CAST(:set_field AS text)) @> jsonb_build_array(a.id)
                    THEN c.last_context -> CAST(:set_field AS text)
                ELSE (c.last_context -> CAST(:set_field AS text)) || jsonb_build_array(a.id)
            END)
    FROM agents AS a
    WHERE c.id = CAST(:chat AS uuid)
      AND a.id = CAST(:agent AS integer)
      AND c.kind <> :room_kind
      AND c.room_kind IS NULL
      AND COALESCE(jsonb_typeof(c.last_context), 'null') IN ('object', 'null')
    RETURNING c.id
""")


def record_answer(db: Any, chat_id: Any, agent_id: int) -> bool:
    """Record on the chat that ``agent_id`` answered a turn of it, in the caller's transaction (the caller
    commits). False when nothing was written: a room, or a chat or agent that does not exist."""
    params = {"chat": str(chat_id), "agent": int(agent_id), "room_kind": CHAT_KIND_ROOM,
              "last_field": LAST_AGENT_FIELD, "name_field": LAST_AGENT_NAME_FIELD, "set_field": ANSWERED_BY_FIELD}
    return db.execute(_RECORD, params).first() is not None


@awaitable_off_loop  # F105: on the best-effort threads, dropped (logged) when the pool has no room in time
def _record_on_a_session_of_its_own(new_session: Callable[[], Any], chat_id: Any, agent_id: int) -> None:
    """``record_answer`` on a new session, committed; rolled back and raised when it fails."""
    db = new_session()
    try:
        db.execute(_LOCK_WAIT, {"wait": RECORD_LOCK_WAIT})
        record_answer(db, chat_id, agent_id)
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


async def record_who_answered(new_session: Callable[[], Any], chat_id: Any, agent_id: int) -> None:
    """Record that ``agent_id`` answered in ``chat_id``, off the event loop; a failure is logged, never raised.
    ``new_session`` makes the session (``SessionLocal``; the caller passes its own, so a test's stands in)."""
    try:
        await _record_on_a_session_of_its_own(new_session, chat_id, agent_id)
    except Exception:  # noqa: BLE001 — logged with its trace; the person's turn has already been answered
        logger.exception("[chat] could not record that agent %s answered in chat %s", agent_id, chat_id)


async def answered_by(reply: AsyncIterator[T], new_session: Callable[[], Any], chat_id: Any,
                      agent_id: int) -> AsyncIterator[T]:
    """Every frame of ``reply``, unchanged, then the record that ``agent_id`` answered in ``chat_id``. A reply
    that raises, or is closed early (Stop), records nothing."""
    async for chunk in reply:
        yield chunk
    await record_who_answered(new_session, chat_id, agent_id)


__all__ = ["ANSWERED_BY_FIELD", "LAST_AGENT_FIELD", "LAST_AGENT_NAME_FIELD", "RECORD_LOCK_WAIT", "answered_by",
           "record_answer", "record_who_answered"]
