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

**A turn that answered.** ``answered_by`` passes the reply's frames through unchanged. A reply that raises,
is closed early (Stop, a dropped stream), or sends an error line (``services.chat_turns.is_error_frame``: the
streaming service catches its own failure, sends one error line and ends normally) records nothing.

**Two turns finishing together.** The record is ONE ``UPDATE`` whose new value is worked out from the row's
own ``last_context`` inside the statement; nothing is read first and written back. Postgres holds the row's
lock for the statement, and under READ COMMITTED a second ``UPDATE`` of the same chat waits for the first to
commit, then re-reads the row and works its value out from the committed one. So neither turn's agent is
lost, and the containment test (``@>``) keeps the list free of repeats.

**Never the person's turn's failure.** After the last frame has gone out, the record is handed to the
best-effort threads (``core.best_effort.off_loop``) and not waited for: the turn ends, and the chat's session
queue (``api.chat._produce_turn``) is released, without it. The write runs on a session of its own and waits
at most ``RECORD_LOCK_WAIT`` for the chat's row. A write that fails is logged with its trace, and one dropped
because the connection pool had no room in time is logged by ``core.best_effort``; either way the chat simply
has no record for that turn. The writes of two turns are not ordered: when two different agents answer
back-to-back turns of one chat and the first write is slow, ``agent_id`` and ``agent_name`` (answered last) can
name the earlier agent until the next turn; ``answered_by`` (the list the feed's filter reads) is unaffected,
because each write only adds its own id.

Nothing is filled in after the fact: a chat from before this change has no ``answered_by`` and is no agent's
in the feed.
"""
from __future__ import annotations

import logging
from typing import Any, AsyncIterator, Callable, TypeVar

from sqlalchemy import text

from core.best_effort import off_loop
from core.models.rooms import CHAT_KIND_ROOM
from services.chat_turns import is_error_frame

logger = logging.getLogger(__name__)

LAST_AGENT_FIELD = "agent_id"
LAST_AGENT_NAME_FIELD = "agent_name"
ANSWERED_BY_FIELD = "answered_by"
# The longest the record waits for the chat's row before it gives up (logged); the turn has already answered.
RECORD_LOCK_WAIT = "2s"

T = TypeVar("T")

_NOT_RECORDED = "[chat] could not record that agent %s answered in chat %s"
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
      -- the chat and the agent are this workspace's (a platform system agent serves every workspace)
      AND c.workspace_id = CAST(:ws AS uuid)
      AND (a.workspace_id = CAST(:ws AS uuid) OR (a.workspace_id IS NULL AND a.is_system_agent IS TRUE))
      AND c.kind <> :room_kind
      AND c.room_kind IS NULL
      AND COALESCE(jsonb_typeof(c.last_context), 'null') IN ('object', 'null')
    RETURNING c.id
""")


def record_answer(db: Any, workspace_id: Any, chat_id: Any, agent_id: int) -> bool:
    """Record on the chat that ``agent_id`` answered a turn of it, in the caller's transaction (the caller
    commits). False when nothing was written: a room, a chat or agent that does not exist, or a chat or agent
    that is not ``workspace_id``'s (a platform system agent serves every workspace)."""
    params = {"ws": None if workspace_id is None else str(workspace_id), "chat": str(chat_id),
              "agent": int(agent_id), "room_kind": CHAT_KIND_ROOM, "last_field": LAST_AGENT_FIELD,
              "name_field": LAST_AGENT_NAME_FIELD, "set_field": ANSWERED_BY_FIELD}
    return db.execute(_RECORD, params).first() is not None


@off_loop  # F105: on an event loop, handed to the best-effort threads and not waited for
def record_who_answered(new_session: Callable[[], Any], workspace_id: Any, chat_id: Any, agent_id: int) -> None:
    """Record that ``agent_id`` answered in ``chat_id``, on a new session, committed. Called on an event loop it
    returns at once and the write runs on the best-effort threads; anywhere else it runs inline. A failure is
    rolled back and logged with its trace, never raised. ``new_session`` makes the session (``SessionLocal``;
    the caller passes its own, so a test's stands in)."""
    try:
        db = new_session()
    except Exception:  # noqa: BLE001 — logged with its trace; the person's turn has already been answered
        logger.exception(_NOT_RECORDED, agent_id, chat_id)
        return
    try:
        db.execute(_LOCK_WAIT, {"wait": RECORD_LOCK_WAIT})
        record_answer(db, workspace_id, chat_id, agent_id)
        db.commit()
    except Exception:  # noqa: BLE001 — logged with its trace; the person's turn has already been answered
        logger.exception(_NOT_RECORDED, agent_id, chat_id)
        db.rollback()
    finally:
        db.close()


async def _close(reply: Any) -> None:
    """Close ``reply`` now when it can be closed (an async generator), so its own clean-up runs at once."""
    close = getattr(reply, "aclose", None)
    if close is not None:
        await close()


async def answered_by(reply: AsyncIterator[T], new_session: Callable[[], Any], workspace_id: Any, chat_id: Any,
                      agent_id: int) -> AsyncIterator[T]:
    """Every frame of ``reply``, unchanged; then, when the reply ended normally and sent no error line, the
    record that ``agent_id`` answered in ``chat_id`` is handed over (``record_who_answered``), not waited for.
    A reply that raises, is closed early (Stop) or sent an error line records nothing; ``reply`` is closed
    when this generator is."""
    failed = False
    try:
        async for chunk in reply:
            failed = failed or is_error_frame(chunk)
            yield chunk
    finally:
        await _close(reply)
    if not failed:
        record_who_answered(new_session, workspace_id, chat_id, agent_id)


__all__ = ["ANSWERED_BY_FIELD", "LAST_AGENT_FIELD", "LAST_AGENT_NAME_FIELD", "RECORD_LOCK_WAIT", "answered_by",
           "record_answer", "record_who_answered"]
