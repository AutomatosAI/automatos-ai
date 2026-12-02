"""An end user's chat turn: what it writes stays theirs (PRD-274 "Automatos for products", Wave 3, §5.5).

A product's server key may name the end user a turn is for (§8-6, §8-17). That turn is theirs: what it
remembers belongs in their namespace, ``mem:{ws}:end_user:{id}``, and nowhere another end user, the
owner's Auto or the workspace's other conversations would read it.

The rule is held where memory is written, by the turn's **end user**, a context variable, not path by
path (as ``core.security.memory_audience`` holds the reader):

- **A write is made only while their consent counts** (``writes_to_its_end_user``): it is checked
  before the write, and again after it. An end user whose erase has started (``end_users.erasing_at``)
  gets no new write, and a write that landed while the erase was deleting is taken back, so a turn still
  running when they are erased leaves nothing behind.
- **Every durable write lands in the end user's namespace** (``writes_to_its_end_user`` on the durable
  store's ``add``). The distilled facts of the turn, a tool's outcome, the context guard's flush: each
  names the workspace's namespace or an agent's, and each is written to the end user's instead, tagged
  with their subject (``end_user:{id}``) so their erasure finds it, and a fact with an owner is theirs.
  A write into another workspace during the turn is refused.
- **Nothing goes where the whole workspace reads** (``shared_with_no_end_user``): no L2 transcript
  (``memory_short_term``) and so no ``mem:{ws}:l2`` mirror, and no daily log. The Context Router reads
  those on every chat turn of the workspace. The end user's conversation stays in their chat.
- **Their conversation's L1 session follows the same consent rule** (``sessions_while_consented`` on
  ``update_session``): it is written only while their consent counts, and cleared if their erase started
  while it was written, so a turn still running when they are erased leaves no session excerpt behind.

What the turn **reads** is theirs and the workspace's, never another end user's:

- **The turn's subject is theirs** (``turn_subject``): the private-row guard and the standing rules
  read as the end user, not as the key's service user, whom every end user of the key shares.
- **Wherever it reads the workspace tier, it reads theirs with it** (``reads_its_end_users_memory`` on
  the durable store's ``search``): the two-tier recall's workspace search, and any search that widens
  to the workspace. An agent's own namespace is read as it is.
- **What they own is in their namespace** (``owned_reads_go_to_its_end_user`` on ``get_where_any``):
  a read of the rows the end user owns (their standing rules) reads their namespace.
- The memory caches key on the end user too (``end_user_key``), and the memory section reads no
  other conversation and no daily log on their turn (``modules.context.sections.memory``).

**Who sets it:** a server key's chat turn that names an end user whose consent is on record
(``endUserId`` on ``POST /api/chat``, ``api.chat_server_key``), for the whole turn
(``StreamingChatService.stream_response_with_agent``), the work it starts in-process included: its tool
calls, and a Playbook run it starts, a task of the turn. A board ticket it files is dispatched later, outside
the turn, as the board's own work. No other turn is an end user's, and every read and write of it goes where
it always has.

**A server key's own turn is nobody's, so it stores no memory** (PRD-274, made while building, 16 Nov 2026).
F154 holds a widget turn the same way: an anonymous visitor's, it stores no memory. A key's turn that names
no end user is no one's either. A tutor product sends a learner who has not consented that way, and a
monitoring service's analyst agent runs one such turn per advisory it reads. What was said in it is no fact
about the workspace, and written where the workspace reads, it would come back in another turn's answer:
another learner's, or the next advisory's. So the turn writes no memory anywhere (``keys_own_turn``, a
context variable set for the whole turn and the work it starts in-process, as above):

- every write the end-user hold wraps answers as when it stores nothing (``kept_from_a_keys_own_turn``):
  the durable store's ``add`` (the distilled facts, a tool's outcome, the context guard's flush, the L2
  mirror, the daily log), L2's ``store_short_term``, the daily summary and the L1 session;
- the turn runs no distil (``StreamingChatService._remember_the_turn``): no model call, no memory-stored frame;
- a tool's outcome is not captured (``modules.memory.tool_outcome_capture``), and a tool that stores memory
  says nothing was saved (F103), as it does for an end user whose erase has started.

A key's turn that names an end user is theirs, as above, and a person's turn is unchanged.

**A turn in a room (PRD-289 §5.6, ``core.security.room_turn``) stores no memory either**
(``stores_no_memory``): what is said in a room stays in the room. Every write the hold above covers
answers as when it stores nothing, the turn runs no distil and captures no tool outcome, and the memory
tool keeps nothing. Like a product's turn it reads no other conversation of the workspace and no daily log,
and makes no on-demand checkpoint (``reads_no_other_conversation``).

**A product's turn, a key's own or an end user's, follows §5.5 for what it reads and for the work done after
it** (``on_a_products_turn``):

- it reads the workspace's durable facts (and an end user's turn their own) and what the workspace can look
  up, never the workspace's other conversations (the Context Router's L2, a transcript promoted into the
  durable tier) or its daily logs (``modules.context.sections.memory``);
- nothing it makes is ingested into the workspace's knowledge (``ingest_agent_output`` in
  ``services.knowledge_flywheel``, held by ``shared_with_no_end_user``);
- an on-demand checkpoint is not made on its turn (``modules.memory.thread_checkpoint``);
- the idle thread-checkpoint sweep checkpoints an end user's conversation as their turn, into their own
  namespace, and never a key's own conversation or a widget visitor's (F154) (``services.memory_jobs``).
"""
from __future__ import annotations

import asyncio
import functools
import inspect
import logging
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, Iterator, Optional

from core.security.room_turn import in_a_room_turn

logger = logging.getLogger(__name__)

END_USER_ID_KEY = "end_user_id"
OWNER_KEY = "owner"  # a fact's owner (modules.memory.write_contract): who may see it when private
SUBJECT_PREFIX = "end_user:"
NAMESPACE_PREFIX = "mem:"
NOT_SHARED = "an end user's turn: nothing is shared with the workspace"
ERASED = "the end user is erased, or their erase has started: nothing more is written for them"
KEYS_OWN = "a server key's own turn: it stores no memory"
IN_A_ROOM = "a turn in a room: what is said in the room stays in the room, so it stores no memory"
KEPT_FROM_A_KEYS_OWN_TURN = "_kept_from_a_keys_own_turn"  # the mark every write the hold covers carries
CLEAR_ATTEMPTS = 3  # tries to clear a session written as their erase started, before the failure is raised
CLEAR_RETRY_SECONDS = 0.2  # the wait before the next try grows by this much each time


@dataclass(frozen=True)
class EndUser:
    """The end user a turn is for: ``(workspace, end_user_id)`` (§8-17)."""

    workspace_id: str
    end_user_id: str
    # The consent record the turn was admitted under: it keys the caches, and a write lands only while it
    # still stands. After an erase, a consent recorded again is a new record, so nothing cached or admitted
    # before the erase is read or written under the new one.
    record_id: Optional[str] = None

    @property
    def namespace(self) -> str:
        from modules.memory.unified_memory_service import MemoryNamespace

        return MemoryNamespace(self.workspace_id).end_user(self.end_user_id)

    @property
    def subject(self) -> str:
        """Their GDPR data-subject tag, as ``user:{users.id}`` is a person's (PRD-196 S6)."""
        return f"{SUBJECT_PREFIX}{self.end_user_id}"


# The turn's end user; None on every turn that is not an end user's.
_end_user: ContextVar[Optional[EndUser]] = ContextVar("end_user_turn", default=None)


def current_end_user() -> Optional[EndUser]:
    """The turn's end user; None on a turn that is no end user's."""
    return _end_user.get()


@contextmanager
def end_user_turn(end_user: Optional[EndUser]) -> Iterator[None]:
    """Run the block as ``end_user``'s turn (None: no end user's)."""
    token = _end_user.set(end_user)
    try:
        yield
    finally:
        try:
            _end_user.reset(token)
        except ValueError:  # closed from another context: left as it is (core.security.surface)
            pass


# Whether the turn is a server key's own, one that names no end user; False on every other turn.
_keys_own: ContextVar[bool] = ContextVar("keys_own_turn", default=False)


@contextmanager
def keys_own_turn(lean_request: Any) -> Iterator[None]:
    """Run the block as a server key's own turn when ``lean_request`` (``consumers.chatbot.lean_request``)
    is a key's and names no end user; as any other turn otherwise."""
    own = bool(getattr(lean_request, "server_key", False)) and getattr(lean_request, "end_user", None) is None
    token = _keys_own.set(own)
    try:
        yield
    finally:
        try:
            _keys_own.reset(token)
        except ValueError:  # closed from another context: left as it is (core.security.surface)
            pass


def on_a_keys_own_turn() -> bool:
    """Whether the turn is a server key's own, one that names no end user: it stores no memory."""
    return _keys_own.get()


def on_a_products_turn() -> bool:
    """Whether the turn is a product's (§5.5): a server key's own, or an end user's. It reads the workspace's
    durable facts (and an end user's own), never the workspace's other conversations or its daily logs."""
    return _keys_own.get() or _end_user.get() is not None


def stores_no_memory() -> bool:
    """Whether the turn stores no memory: a server key's own turn, or a turn in a room (PRD-289 §5.6)."""
    return _keys_own.get() or in_a_room_turn()


def reads_no_other_conversation() -> bool:
    """Whether the turn reads none of the workspace's other conversations, no daily log, and makes no
    on-demand checkpoint: a product's turn (§5.5), or a turn in a room (PRD-289 §5.6)."""
    return on_a_products_turn() or in_a_room_turn()


def why_nothing_is_kept() -> str:
    """Why the turn stores no memory, for a tool's answer."""
    return IN_A_ROOM if in_a_room_turn() else KEYS_OWN


def kept_nothing() -> Dict[str, Any]:
    """A durable write's answer on a turn that stores no memory: no error, nothing stored."""
    return {"success": False, "skipped": why_nothing_is_kept()}


def kept_from_a_keys_own_turn(answer: Any) -> Callable[[Callable[..., Awaitable[Any]]], Callable[..., Awaitable[Any]]]:
    """Wrap a memory write: on a turn that stores no memory (a server key's own, or one in a room:
    ``stores_no_memory``) it is not made, and the call answers ``answer`` (called when callable: what the
    write answers when it stores nothing). The check runs before the write's own work, a hop to a thread
    included. The wrapped write carries ``KEPT_FROM_A_KEYS_OWN_TURN``."""
    def decorate(write: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
        @functools.wraps(write)
        async def wrapped(*args: Any, **kwargs: Any) -> Any:
            if stores_no_memory():
                return answer() if callable(answer) else answer
            return await write(*args, **kwargs)

        setattr(wrapped, KEPT_FROM_A_KEYS_OWN_TURN, True)
        return wrapped

    return decorate


def turn_subject(person: Optional[str]) -> Optional[str]:
    """The turn's data subject: the end user's on their turn, else ``person`` (``user:{users.id}``)."""
    end_user = _end_user.get()
    return person if end_user is None else end_user.subject


def turn_viewer(person: Optional[str]) -> Optional[str]:
    """Whose private memory and standing rules the turn reads: its data subject (``turn_subject``); no one's
    on a turn in a room (PRD-289 §5.6), which reads in front of everyone there."""
    return None if in_a_room_turn() else turn_subject(person)


def end_user_key() -> str:
    """The turn's end user for a cache key: empty on a turn that is no end user's."""
    end_user = _end_user.get()
    if end_user is None:
        return ""
    return f"eu={end_user.end_user_id}" + (f":{end_user.record_id}" if end_user.record_id else "")


def _in_workspace(namespace: str, workspace_id: str) -> bool:
    own = f"{NAMESPACE_PREFIX}{workspace_id}"
    return namespace == own or namespace.startswith(own + ":")


def routed(end_user: EndUser, user_id: str, metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Where a write during ``end_user``'s turn goes: their namespace, their subject, and
    ``metadata`` naming them (a new dict). A fact with an owner is theirs, not the key's service
    user's, whom every end user of the key shares. A namespace of another workspace is refused."""
    if not _in_workspace(user_id, end_user.workspace_id):
        raise ValueError(f"an end user's turn writes only to their own workspace, not {user_id}")
    named = {**(metadata or {}), END_USER_ID_KEY: end_user.end_user_id}
    if named.get(OWNER_KEY):
        named[OWNER_KEY] = end_user.subject
    return {"user_id": end_user.namespace, "subject_id": end_user.subject, "metadata": named}


async def _consented(end_user: EndUser) -> bool:
    """Their consent is on record, no erase of them has started, and it is the record the turn was
    admitted under when it names one (a read on its own session)."""
    from core.database.database import SessionLocal
    from core.models.end_users import consent_record_id

    def check() -> bool:
        db = SessionLocal()
        try:
            record_id = consent_record_id(db, end_user.workspace_id, end_user.end_user_id)
        finally:
            db.close()
        return record_id is not None and end_user.record_id in (None, record_id)

    return await asyncio.to_thread(check)


def writes_to_its_end_user(add: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
    """Wrap the durable store's ``add``: during an end user's turn the write lands in their namespace,
    and only while their consent counts, checked before and after it (an erase that started meanwhile
    takes the write back). An erase deletes their namespace after marking them, so a write that landed
    first is deleted by the erase, and one that landed after is taken back here. On a server key's own
    turn no write is made at all (``kept_from_a_keys_own_turn``)."""
    signature = inspect.signature(add)

    @functools.wraps(add)
    async def wrapped(*args: Any, **kwargs: Any) -> Any:
        end_user = _end_user.get()
        if end_user is None:
            return await add(*args, **kwargs)
        if not await _consented(end_user):
            return {"success": False, "skipped": ERASED}
        bound = signature.bind(*args, **kwargs)
        bound.arguments.update(routed(end_user, bound.arguments["user_id"], bound.arguments.get("metadata")))
        result = await add(*bound.args, **bound.kwargs)
        if await _still_consented(end_user, lambda: _take_back(bound.arguments["self"], end_user, result)):
            return result
        return {"success": False, "skipped": ERASED}

    return kept_from_a_keys_own_turn(kept_nothing)(wrapped)


async def _still_consented(end_user: EndUser, undo: Callable[[], Awaitable[None]]) -> bool:
    """Whether their consent still counts once a write is made. When it doesn't, ``undo`` takes the write back.
    A check that fails is never read as consent: the write is taken back, then the failure is raised."""
    try:
        still = await _consented(end_user)
    except Exception:
        logger.exception("[end_user_turn] consent not checked after a write for workspace %s; taking it back",
                         end_user.workspace_id)
        await undo()
        raise
    if not still:
        await undo()
    return still


async def _take_back(store: Any, end_user: EndUser, result: Any) -> None:
    """Deletes the point a write just made, when the end user's erase started while it was made."""
    point_id = result.get("id") if isinstance(result, dict) else None
    if point_id:
        await store.delete([point_id], user_id=end_user.namespace)


def sessions_while_consented(update: Callable[..., Awaitable[None]]) -> Callable[..., Awaitable[None]]:
    """Wrap ``UnifiedMemoryService.update_session``: during an end user's turn their conversation's L1
    session (Redis) is written only while their consent counts, checked before and after it, as a durable
    write is. Their erase clears their conversations' sessions after marking them, so a session written
    first is cleared by the erase, and one written after is cleared here. A server key's own turn writes
    no session (``kept_from_a_keys_own_turn``)."""
    signature = inspect.signature(update)

    @functools.wraps(update)
    async def wrapped(*args: Any, **kwargs: Any) -> None:
        end_user = _end_user.get()
        if end_user is None:
            return await update(*args, **kwargs)
        if not await _consented(end_user):
            return None
        await update(*args, **kwargs)
        bound = signature.bind(*args, **kwargs).arguments
        await _still_consented(end_user, lambda: _clear_session(bound["self"], bound["workspace_id"],
                                                                bound["conversation_id"]))
        return None

    return kept_from_a_keys_own_turn(None)(wrapped)


async def _clear_session(service: Any, workspace_id: str, conversation_id: str) -> None:
    """Deletes a conversation's L1 session, written while the end user's erase started. Their erase has
    reported success, so a session left behind is an error: the delete is tried ``CLEAR_ATTEMPTS`` times,
    then the failure is logged, recorded and raised. With no Redis configured, no session was written."""
    from config import config

    key = service.namespace(workspace_id).session(conversation_id)
    for attempt in range(1, CLEAR_ATTEMPTS + 1):
        try:
            redis_client = service._get_redis()
            if redis_client is None and not config.REDIS_URL:
                return
            if redis_client is None:
                raise ConnectionError("Redis is configured but unavailable")
            await asyncio.to_thread(redis_client.get_redis().delete, key)
            return
        except Exception as exc:
            if attempt == CLEAR_ATTEMPTS:
                logger.error("[end_user_turn] an erased end user's session %s could not be cleared", key, exc_info=exc)
                await asyncio.to_thread(_record_left_session, workspace_id, key, exc)  # it writes error_events
                raise
            await asyncio.sleep(CLEAR_RETRY_SECONDS * attempt)


def _record_left_session(workspace_id: str, key: str, error: Exception) -> None:
    from core.utils.exception_telemetry import record_error

    record_error(subsystem="memory", operation="end_user_session_clear", workspace_id=workspace_id, error=error,
                 extra={"key": key})


def reads_its_end_users_memory(search: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
    """Wrap the durable store's ``search``: during an end user's turn, a search that reads the
    workspace's namespace reads theirs with it (one query, one ranked list)."""
    signature = inspect.signature(search)

    @functools.wraps(search)
    async def wrapped(*args: Any, **kwargs: Any) -> Any:
        end_user = _end_user.get()
        if end_user is None:
            return await search(*args, **kwargs)
        bound = signature.bind(*args, **kwargs)
        workspace = f"{NAMESPACE_PREFIX}{end_user.workspace_id}"
        also = tuple(bound.arguments.get("also_namespaces") or ())
        if workspace in (bound.arguments["user_id"], *also) and end_user.namespace not in also:
            bound.arguments["also_namespaces"] = (*also, end_user.namespace)
        return await search(*bound.args, **bound.kwargs)

    return wrapped


def owned_reads_go_to_its_end_user(read: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
    """Wrap the durable store's ``get_where_any``: during an end user's turn, a read of the rows the
    end user owns (``where`` names their subject as owner) reads their namespace, where those rows are."""
    signature = inspect.signature(read)

    @functools.wraps(read)
    async def wrapped(*args: Any, **kwargs: Any) -> Any:
        end_user = _end_user.get()
        if end_user is None:
            return await read(*args, **kwargs)
        bound = signature.bind(*args, **kwargs)
        where = bound.arguments.get("where") or {}
        if any(key.endswith(OWNER_KEY) and value == end_user.subject for key, value in where.items()):
            if not _in_workspace(bound.arguments["user_id"], end_user.workspace_id):
                raise ValueError(f"an end user's turn reads only its own workspace, not {bound.arguments['user_id']}")
            bound.arguments["user_id"] = end_user.namespace
        return await read(*bound.args, **bound.kwargs)

    return wrapped


def shared_with_no_end_user(skipped: Any) -> Callable[[Callable[..., Awaitable[Any]]], Callable[..., Awaitable[Any]]]:
    """Wrap a write the whole workspace reads (an L2 row, a daily log): during an end user's turn, or a
    server key's own (``kept_from_a_keys_own_turn``), it is not made, and the call answers ``skipped``
    (what the write answers when it stores nothing)."""
    def decorate(write: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
        @functools.wraps(write)
        async def wrapped(*args: Any, **kwargs: Any) -> Any:
            if _end_user.get() is not None:
                return skipped() if callable(skipped) else skipped
            return await write(*args, **kwargs)

        return kept_from_a_keys_own_turn(skipped)(wrapped)

    return decorate


def skipped_log() -> Dict[str, Any]:
    """A daily log's answer when none is written: no error, nothing stored, and whose turn it was."""
    return {"success": False, "skipped": why_nothing_is_kept() if stores_no_memory() else NOT_SHARED}
