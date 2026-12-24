"""PRD-237 S7 — a chat turn finishes even when the browser goes away.

Before this module the assistant reply was generated inside the HTTP response
generator: a reload, a closed tab or a navigation that aborted the fetch closed
the generator, the LLM stream was cancelled and ``save_message`` never ran — the
reply was lost. Now the turn is a **producer task** that owns its own lifetime
and DB session; the HTTP response is only a **consumer** reading from a queue.

* The consumer going away (disconnect) does NOT cancel the producer. The turn
  completes, the reply is saved, and — because the client missed it — a
  ``chat_changed`` NOTIFY is fired by the caller's ``on_complete`` hook so the
  reloaded page merges the reply live (PRD-205 S7 lane, zero new transport).
* An explicit Stop must still stop the model: ``TurnRegistry.request_cancel``
  cancels a turn running in THIS process directly and, because production runs
  several uvicorn workers, also sets a short-lived Redis marker that a watcher
  task beside the producer polls. The marker holds when Stop was asked, and ends
  only a turn whose request came before that. Redis is optional — without it, cancel is
  process-local (the same scope the existing per-process session queue already
  has) — and every marker op is bounded, so Redis never delays a chunk.
* ``TurnRegistry.is_in_flight`` answers ``GET /api/chat/{id}``'s ``turnInFlight``
  so a reloaded page can show "Auto is still replying" honestly.

Nothing here knows about FastAPI or the streaming service — it is plain asyncio
so it can be tested without the app.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from contextvars import ContextVar
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, Optional

from core.monitoring import turn_clock
from modules.voice.spoken_stream import TEXT_FRAME_PREFIX

logger = logging.getLogger(__name__)

#: A turn older than this is presumed dead if its marker is still around.
INFLIGHT_TTL_S = 15 * 60
#: A cancel request that nobody consumed within this window is forgotten.
CANCEL_TTL_S = 120
#: How often the cancel watcher looks for a cross-process cancel marker.
CANCEL_POLL_S = 0.5
#: How a turn ended, on its timing line (core.monitoring.turn_clock).
OUTCOME_COMPLETED, OUTCOME_CANCELLED, OUTCOME_FAILED = "completed", "cancelled", "failed"
#: Hard bound on every Redis marker op. The markers are an optimisation; the
#: turn's chunks must never wait on Redis. 2026-09-16: a registry pointed at a
#: remote Redis (the local .env carried the Railway URL) stalled every reply
#: mid-sentence — the poll ran between chunks, and redis-py's nested retries
#: turned one 1 s read timeout into minutes.
REDIS_OP_TIMEOUT_S = 2.0

_INFLIGHT_KEY = "chat:turn:inflight:{chat_id}"
_CANCEL_KEY = "chat:turn:cancel:{chat_id}"

#: When the request whose turn runs in this context came (epoch seconds).
_asked_at: ContextVar[Optional[float]] = ContextVar("chat_turn_asked_at", default=None)

OnComplete = Callable[..., Awaitable[None]]
Producer = Callable[[], AsyncIterator[str]]


def asked_now() -> None:
    """The request for a turn is here: a Stop from now on is for that turn, one before it is not. A
    route that does work before its turn starts calls this first; else the turn's start is the moment."""
    _asked_at.set(time.time())


class _Done:
    """Queue sentinel — the producer has nothing more to say."""


_DONE = _Done()


class TurnRegistry:
    """Which chats have a turn in flight, and how to stop one.

    Process-local truth (``_tasks``) plus best-effort Redis markers so the
    answer is right across workers. Every Redis failure degrades to local-only
    and is logged once at debug level — availability of the chat never depends
    on Redis.
    """

    def __init__(self) -> None:
        self._tasks: Dict[str, asyncio.Task] = {}
        self._redis = None
        self._redis_resolved = False

    # -- redis (optional) ---------------------------------------------------

    def _client(self):
        if self._redis_resolved:
            return self._redis
        self._redis_resolved = True
        try:
            from core.redis.client import get_redis_client
            from core.redis.connection import new_async_client

            base = get_redis_client()
            if base is None:
                return None
            from redis.asyncio.retry import Retry
            from redis.backoff import NoBackoff

            # No retries: a marker read that fails is a marker read that fails.
            # redis-py's default (10 retries with backoff, at the client AND the
            # connection level) multiplies one timeout into minutes.
            self._redis = new_async_client(
                base.target,
                decode_responses=True,
                socket_connect_timeout=1,
                socket_timeout=1,
                retry=Retry(NoBackoff(), 0),
            )
        except Exception:  # noqa: BLE001 — optional dependency, degrade to local
            logger.debug("[chat_turns] redis unavailable — process-local registry only", exc_info=True)
            self._redis = None
        return self._redis

    async def _redis_call(self, method: str, *args, **kwargs):
        client = self._client()
        if client is None:
            return None
        try:
            return await asyncio.wait_for(
                getattr(client, method)(*args, **kwargs), REDIS_OP_TIMEOUT_S
            )
        except Exception:  # noqa: BLE001 — marker ops are an optimisation
            logger.debug("[chat_turns] redis %s failed", method, exc_info=True)
            return None

    # -- lifecycle ----------------------------------------------------------

    def attach(self, chat_id: str, task: asyncio.Task) -> None:
        self._tasks[chat_id] = task

    def detach(self, chat_id: str, task: asyncio.Task) -> None:
        if self._tasks.get(chat_id) is task:
            del self._tasks[chat_id]

    async def mark_inflight(self, chat_id: str) -> None:
        await self._redis_call("set", _INFLIGHT_KEY.format(chat_id=chat_id), "1", ex=INFLIGHT_TTL_S)

    async def clear_inflight(self, chat_id: str) -> None:
        await self._redis_call("delete", _INFLIGHT_KEY.format(chat_id=chat_id))

    async def is_in_flight(self, chat_id: str) -> bool:
        task = self._tasks.get(chat_id)
        if task is not None and not task.done():
            return True
        return bool(await self._redis_call("exists", _INFLIGHT_KEY.format(chat_id=chat_id)))

    # -- cancel -------------------------------------------------------------

    async def request_cancel(self, chat_id: str) -> bool:
        """Stop the turn for ``chat_id``. True when something was reachable. The marker is when Stop
        was asked: it reaches a turn of another process, or one this chat's newest is queued behind."""
        task = self._tasks.get(chat_id)
        local = task is not None and not task.done()
        if local:
            task.cancel()
        marked = await self._redis_call(
            "set", _CANCEL_KEY.format(chat_id=chat_id), repr(time.time()), ex=CANCEL_TTL_S)
        return local or bool(marked)

    async def cancel_requested(self, chat_id: str, since: float) -> bool:
        """Consume a cancel marker set since ``since`` (epoch seconds), the moment the turn's request
        came (one-shot; GET+DEL works on any Redis).

        An earlier Stop was for an earlier turn. Its marker is left to expire: the process that holds
        that turn may not have read it yet."""
        key = _CANCEL_KEY.format(chat_id=chat_id)
        asked_at = await self._redis_call("get", key)
        if not asked_at or float(asked_at) < since:
            return False
        await self._redis_call("delete", key)
        return True

    @property
    def local_turns(self) -> int:
        return sum(1 for t in self._tasks.values() if not t.done())


_registry: Optional[TurnRegistry] = None


def get_turn_registry() -> TurnRegistry:
    global _registry
    if _registry is None:
        _registry = TurnRegistry()
    return _registry


#: The AI-SDK data-stream error line starts with this (the streaming handler's
#: ``format_aisdk_error`` writes the same prefix).
ERROR_FRAME_PREFIX = "e:"


def error_frame(message: str, code: Optional[str] = None) -> str:
    """The AI-SDK data-stream error line the frontend parses (``e:``) — the same
    ``{"message", "code"}`` shape the streaming handler emits (PRD-239 S4)."""
    payload = {"message": message}
    if code:
        payload["code"] = code
    return ERROR_FRAME_PREFIX + json.dumps(payload) + "\n"


def is_error_frame(frame: Any) -> bool:
    """Whether ``frame`` is an error line: a string that starts with ``ERROR_FRAME_PREFIX``."""
    return isinstance(frame, str) and frame.startswith(ERROR_FRAME_PREFIX)


async def _produce_into(
    queue: "asyncio.Queue",
    *,
    chat_id: str,
    produce: Producer,
    registry: TurnRegistry,
) -> dict:
    """Drain the producer into the queue; report how it ended.

    Nothing here touches Redis: the cross-process cancel marker is watched by
    ``_watch_cancel`` beside this coroutine, so a slow Redis can never hold a
    chunk back.
    """
    outcome = {"completed": False, "cancelled": False}
    started = time.monotonic()
    chunks = 0
    source = produce()
    try:
        async for chunk in source:
            chunks += 1
            if isinstance(chunk, str) and chunk.startswith(TEXT_FRAME_PREFIX):
                turn_clock.mark(turn_clock.MARK_FIRST_TEXT)
            await queue.put(chunk)
        outcome["completed"] = True
        logger.info(
            "[chat_turns] turn completed for chat %s (%d chunks, %.1fs)",
            chat_id, chunks, time.monotonic() - started,
        )
    except asyncio.CancelledError:
        outcome["cancelled"] = True
        logger.info(
            "[chat_turns] turn cancelled for chat %s after %d chunks, %.1fs",
            chat_id, chunks, time.monotonic() - started,
        )
    except Exception as exc:  # noqa: BLE001 — surface to the client, never lose the loop
        logger.exception("[chat_turns] turn failed for chat %s", chat_id)
        await queue.put(error_frame(str(exc) or exc.__class__.__name__))
    except BaseException as exc:  # noqa: BLE001 — GeneratorExit / exit signals: say so, then let it go
        logger.error(
            "[chat_turns] turn aborted by %s for chat %s after %d chunks",
            exc.__class__.__name__, chat_id, chunks, exc_info=True,
        )
        raise
    finally:
        # Release the producer's resources (its DB session) now, not at GC time.
        try:
            await source.aclose()
        except Exception:  # noqa: BLE001 — a close that fails leaves the DB session open: say so
            logger.warning("[chat_turns] producer aclose failed for chat %s", chat_id, exc_info=True)
    return outcome


async def _watch_cancel(chat_id: str, registry: TurnRegistry, producer: asyncio.Task, since: float) -> None:
    """Poll the cross-process cancel marker OFF the delivery path and cancel
    the producer when one set since ``since`` appears. Each poll is bounded
    (``_redis_call``); the producer never waits for one."""
    while True:
        await asyncio.sleep(CANCEL_POLL_S)
        if producer.cancelling():  # Stop reached it here and it is ending; the marker may be for the turn before it
            return
        if await registry.cancel_requested(chat_id, since):
            logger.info("[chat_turns] cancel marker seen for chat %s — cancelling the turn", chat_id)
            producer.cancel()
            return


def _ended_as(outcome: dict) -> str:
    """How the producer ended, for the turn's timing line."""
    if outcome.get("completed"):
        return OUTCOME_COMPLETED
    return OUTCOME_CANCELLED if outcome.get("cancelled") else OUTCOME_FAILED


async def _run_producer(
    queue: "asyncio.Queue",
    *,
    chat_id: str,
    produce: Producer,
    on_complete: Optional[OnComplete],
    client_gone: asyncio.Event,
    registry: TurnRegistry,
) -> None:
    asked_at = _asked_at.get() or time.time()
    task = asyncio.current_task()
    watcher: Optional[asyncio.Task] = None
    if task is not None:
        registry.attach(chat_id, task)
        if registry._client() is not None:
            watcher = asyncio.create_task(
                _watch_cancel(chat_id, registry, task, asked_at), name=f"chat-turn-cancel-watch:{chat_id}"
            )
    outcome = {"completed": False, "cancelled": True}
    try:
        await registry.mark_inflight(chat_id)  # inside the try: a Stop that lands here still ends the client's stream
        turn_clock.mark(turn_clock.MARK_PRODUCER)
        outcome = await _produce_into(queue, chat_id=chat_id, produce=produce, registry=registry)
    finally:
        turn_clock.finish(chat_id, _ended_as(outcome))  # the turn's one timing line, whatever its ending
        if watcher is not None:
            watcher.cancel()
        await queue.put(_DONE)
        if task is not None:
            registry.detach(chat_id, task)
        await registry.clear_inflight(chat_id)
        if on_complete is not None:
            try:
                await on_complete(
                    completed=outcome["completed"],
                    cancelled=outcome["cancelled"],
                    client_gone=client_gone.is_set(),
                )
            except Exception:  # noqa: BLE001 — the hook is an optimisation
                logger.debug("[chat_turns] on_complete failed for chat %s", chat_id, exc_info=True)


def _log_task_outcome(task: "asyncio.Task") -> None:
    """The producer task's ending, whatever it was — a turn that vanishes
    without a line here is the bug, not a quiet success."""
    if task.cancelled():
        logger.info("[chat_turns] producer task %s ended cancelled", task.get_name())
        return
    exc = task.exception()
    if exc is not None:
        logger.error(
            "[chat_turns] producer task %s died with %s: %s",
            task.get_name(), exc.__class__.__name__, exc, exc_info=exc,
        )
    else:
        logger.debug("[chat_turns] producer task %s finished", task.get_name())


async def run_detached_turn(
    *,
    chat_id: str,
    produce: Producer,
    on_complete: Optional[OnComplete] = None,
    registry: Optional[TurnRegistry] = None,
) -> AsyncIterator[str]:
    """Start the turn now; yield its chunks for as long as the client listens.

    ``produce`` is called exactly once, inside a task the response does not own.
    ``on_complete(completed=, cancelled=, client_gone=)`` runs when the producer
    ends, whatever happened to the consumer. Closing this generator early (the
    HTTP client went away) only records ``client_gone`` — the turn carries on.
    """
    turn_clock.mark(turn_clock.MARK_RESPONSE_STARTED)
    reg = registry or get_turn_registry()
    queue: "asyncio.Queue" = asyncio.Queue()
    client_gone = asyncio.Event()
    task = asyncio.create_task(
        _run_producer(
            queue,
            chat_id=chat_id,
            produce=produce,
            on_complete=on_complete,
            client_gone=client_gone,
            registry=reg,
        ),
        name=f"chat-turn:{chat_id}",
    )
    task.add_done_callback(_log_task_outcome)
    logger.info("[chat_turns] turn started for chat %s", chat_id)
    finished = False
    try:
        while True:
            item = await queue.get()
            if isinstance(item, _Done):
                finished = True
                return
            yield item
    finally:
        if not finished:
            client_gone.set()
