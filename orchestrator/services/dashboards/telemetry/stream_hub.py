"""PRD-308 §5.3 (D3/D4): viewer-gated dashboard SSE broadcast hub with Redis Pub/Sub & :lite fallback.

Guarantees:
* 1-to-N fan-out: N browser tabs on one dashboard share one upstream TSDB/log fetch per tick.
* Bounded per-subscriber queue (``maxsize=8``) with drop-oldest backpressure so slow tabs never stall
  fast tabs or grow memory.
* Per-user (``DASHBOARD_SSE_MAX_PER_USER``) and per-workspace (``DASHBOARD_SSE_MAX_PER_WORKSPACE``)
  connection caps raising ``StreamCapacityExceeded`` (HTTP 429).
* Bounded per-channel ``Last-Event-ID`` ring buffer (``REPLAY_HISTORY_MAX=32``) so reconnecting tabs
  recover multi-feed bursts without dropping sibling feeds.
* Viewer grace period (``DASHBOARD_STREAM_GRACE_SECONDS``): keeps a dashboard active briefly after
  the last tab closes, then drops it cleanly so idle dashboards generate 0 upstream queries.
* When Redis is configured (``redis_target_from_config()``): uses ``core.redis.connection.new_async_client``
  (PRD-278 TLS compliant) with a pooled publisher, viewer leases (one sorted set, ``dash:viewers``), and
  auto-reconnecting Redis Pub/Sub (``dash:stream:{ws}:{dash}``); falls back cleanly to in-process
  fan-out on single-worker local / ``:lite`` installs.
* With several workers (``config.WEB_CONCURRENCY``) and no Redis, a viewer would get only the frames of the worker
  it is connected to, so live streaming is refused (``live_push_refused``, ``LIVE_PUSH_REFUSED``) and the page
  reads its figures on its timer instead. Each such read keeps the dashboard viewed on the worker that served it
  for ``POLLED_VIEW_SECONDS`` (``note_polled``), longer than the page's minute between reads, so that worker's
  ticker keeps its live feeds running.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Deque, Dict, Mapping, Optional, Set, Tuple
from uuid import UUID

from config import config

logger = logging.getLogger(__name__)

SUBSCRIBER_QUEUE_MAX = 8
REPLAY_HISTORY_MAX = 32
# A sorted set of the dashboards somebody has open, each scored by when its lease ends (epoch seconds).
VIEWERS_KEY = "dash:viewers"
STREAM_CHANNEL_PREFIX = "dash:stream:"
REDIS_RECONNECT_BASE_SECONDS = 1.0
REDIS_RECONNECT_MAX_SECONDS = 15.0
POLLED_VIEW_SECONDS = 90.0
LIVE_PUSH_REFUSED = ("Live updates need Redis when the API runs more than one worker, and this install runs {workers} "
                     "without it, so this dashboard reads its figures every minute instead. Set REDIS_URL, or run "
                     "one worker, to turn live updates on.")


class StreamCapacityExceeded(RuntimeError):
    """Raised when a user or workspace exceeds concurrent SSE stream limits."""


@dataclass(frozen=True)
class StreamFrame:
    """One A2UI 1.0 ``updateDataModel`` SSE frame."""

    seq: int
    workspace_id: str
    dashboard_id: str
    message: Dict[str, Any]
    created_at: float = field(default_factory=time.time)

    def payload_dict(self) -> Dict[str, Any]:
        return {"messages": [self.message], "seq": self.seq}

    def to_sse(self) -> str:
        body = json.dumps(self.payload_dict(), separators=(",", ":"), default=str)
        return f"id: {self.seq}\nevent: updateDataModel\ndata: {body}\n\n"


@dataclass(eq=False)
class _Subscriber:
    user_key: str
    workspace_id: str
    dashboard_id: str
    queue: asyncio.Queue[Optional[StreamFrame]]


@dataclass
class _DashboardChannel:
    workspace_id: str
    dashboard_id: str
    subscribers: Set[_Subscriber] = field(default_factory=set)
    seq: int = 0
    history: Deque[StreamFrame] = field(default_factory=lambda: deque(maxlen=REPLAY_HISTORY_MAX))
    grace_until: float = 0.0


def _redis_target():
    """Resolve PRD-278 ``RedisTarget`` from config, or None when Redis is not configured."""
    from core.redis.connection import redis_target_from_config

    try:
        return redis_target_from_config()
    except ValueError:
        return None


def _redis_configured() -> bool:
    return _redis_target() is not None


def live_push_refused() -> bool:
    """Whether live streaming is refused here: more than one worker (``config.WEB_CONCURRENCY``) and no Redis."""
    return int(config.WEB_CONCURRENCY) > 1 and not _redis_configured()


def live_push_refused_sentence() -> str:
    """The sentence a refused stream answers with (``LIVE_PUSH_REFUSED``)."""
    return LIVE_PUSH_REFUSED.format(workers=int(config.WEB_CONCURRENCY))


def _new_async_redis():
    from core.redis.connection import new_async_client

    target = _redis_target()
    if target is None:
        return None
    return new_async_client(target, decode_responses=True, socket_connect_timeout=2.0, socket_timeout=5.0)


def _new_async_pubsub_redis():
    """Pub/Sub subscriber client: connect bounded, NO socket_timeout (subscriptions idle by design)."""
    from core.redis.connection import new_async_client

    target = _redis_target()
    if target is None:
        return None
    return new_async_client(
        target,
        decode_responses=True,
        socket_connect_timeout=2.0,
        socket_keepalive=True,
        health_check_interval=30,
    )


def _pubsub_channel(workspace_id: str, dashboard_id: str) -> str:
    return f"{STREAM_CHANNEL_PREFIX}{workspace_id}:{dashboard_id}"


def _push_drop_oldest(queue: asyncio.Queue[Optional[StreamFrame]], frame: Optional[StreamFrame]) -> None:
    if queue.full():
        try:
            queue.get_nowait()
        except asyncio.QueueEmpty:
            pass
    try:
        queue.put_nowait(frame)
    except asyncio.QueueFull:
        pass


class DashboardStreamHub:
    """In-process + optional Redis-backed fan-out hub for live telemetry dashboards."""

    def __init__(
        self,
        *,
        grace_seconds: Optional[float] = None,
        on_redis_reconnect: Optional[Callable[[str, str], Awaitable[None]]] = None,
    ) -> None:
        self._grace_override = grace_seconds
        self._on_redis_reconnect = on_redis_reconnect
        self._channels: Dict[Tuple[str, str], _DashboardChannel] = {}
        self._user_counts: Dict[str, int] = {}
        self._ws_counts: Dict[str, int] = {}
        self._redis_tasks: Dict[Tuple[str, str], asyncio.Task[None]] = {}
        self._redis_ready: Dict[Tuple[str, str], asyncio.Event] = {}
        self._redis_pub_client: Any = None

    def grace_seconds(self) -> float:
        if self._grace_override is not None:
            return float(self._grace_override)
        return float(max(0, int(config.DASHBOARD_STREAM_GRACE_SECONDS)))

    def _check_capacity(self, user_key: str, workspace_id: str) -> None:
        max_user = max(1, int(config.DASHBOARD_SSE_MAX_PER_USER))
        max_ws = max(1, int(config.DASHBOARD_SSE_MAX_PER_WORKSPACE))
        if self._user_counts.get(user_key, 0) >= max_user:
            raise StreamCapacityExceeded(f"Maximum concurrent dashboard streams per user ({max_user}) reached")
        if self._ws_counts.get(workspace_id, 0) >= max_ws:
            raise StreamCapacityExceeded(f"Maximum concurrent dashboard streams per workspace ({max_ws}) reached")

    def subscribe(
        self,
        workspace_id: Any,
        dashboard_id: Any,
        user_key: str,
        *,
        last_event_id: Optional[int] = None,
    ) -> _Subscriber:
        ws, dash = str(workspace_id), str(dashboard_id)
        self._check_capacity(user_key, ws)
        key = (ws, dash)
        channel = self._channels.get(key)
        if channel is None:
            channel = _DashboardChannel(workspace_id=ws, dashboard_id=dash)
            self._channels[key] = channel
        sub = _Subscriber(
            user_key=user_key,
            workspace_id=ws,
            dashboard_id=dash,
            queue=asyncio.Queue(maxsize=SUBSCRIBER_QUEUE_MAX),
        )
        channel.subscribers.add(sub)
        channel.grace_until = 0.0
        self._user_counts[user_key] = self._user_counts.get(user_key, 0) + 1
        self._ws_counts[ws] = self._ws_counts.get(ws, 0) + 1

        if last_event_id is not None:
            for hist_frame in channel.history:
                if hist_frame.seq > last_event_id:
                    _push_drop_oldest(sub.queue, hist_frame)

        self._ensure_redis_subscriber(key)
        return sub

    def note_polled(self, workspace_id: Any, dashboard_id: Any, *, now_monotonic: Optional[float] = None) -> None:
        """Keep a dashboard viewed on this worker for ``POLLED_VIEW_SECONDS`` after a read of its figures, for a
        page that reads them on its timer because live streaming is refused (module docstring)."""
        ws, dash = str(workspace_id), str(dashboard_id)
        channel = self._channels.get((ws, dash))
        if channel is None:
            channel = _DashboardChannel(workspace_id=ws, dashboard_id=dash)
            self._channels[(ws, dash)] = channel
        mono = time.monotonic() if now_monotonic is None else now_monotonic
        channel.grace_until = max(channel.grace_until, mono + POLLED_VIEW_SECONDS)

    def unsubscribe(self, sub: _Subscriber, *, now_monotonic: Optional[float] = None) -> None:
        key = (sub.workspace_id, sub.dashboard_id)
        channel = self._channels.get(key)
        if channel is not None and sub in channel.subscribers:
            channel.subscribers.discard(sub)
            self._decrement_counts(sub)
            if not channel.subscribers:
                mono = time.monotonic() if now_monotonic is None else now_monotonic
                channel.grace_until = mono + self.grace_seconds()
                self._stop_redis_subscriber(key)

    def _decrement_counts(self, sub: _Subscriber) -> None:
        new_u = self._user_counts.get(sub.user_key, 1) - 1
        if new_u <= 0:
            self._user_counts.pop(sub.user_key, None)
        else:
            self._user_counts[sub.user_key] = new_u
        new_w = self._ws_counts.get(sub.workspace_id, 1) - 1
        if new_w <= 0:
            self._ws_counts.pop(sub.workspace_id, None)
        else:
            self._ws_counts[sub.workspace_id] = new_w

    def publish_local(self, workspace_id: Any, dashboard_id: Any, message: Mapping[str, Any]) -> StreamFrame:
        ws, dash = str(workspace_id), str(dashboard_id)
        key = (ws, dash)
        channel = self._channels.get(key)
        if channel is None:
            # Never allocate orphaned channels for 0-viewer alerting dashboards.
            return StreamFrame(seq=0, workspace_id=ws, dashboard_id=dash, message=dict(message))
        channel.seq += 1
        frame = StreamFrame(seq=channel.seq, workspace_id=ws, dashboard_id=dash, message=dict(message))
        channel.history.append(frame)
        for sub in list(channel.subscribers):
            _push_drop_oldest(sub.queue, frame)
        return frame

    async def publish(self, workspace_id: Any, dashboard_id: Any, message: Mapping[str, Any]) -> StreamFrame:
        """Broadcast an ``updateDataModel`` frame locally and (when configured) via Redis Pub/Sub."""
        ws, dash = str(workspace_id), str(dashboard_id)
        if _redis_configured():
            published = await self._publish_redis(ws, dash, message)
            ready = self._redis_ready.get((ws, dash))
            if published and ready is not None and ready.is_set():
                ch = self._channels.get((ws, dash))
                seq = (ch.seq + 1) if ch is not None else 1
                return StreamFrame(seq=seq, workspace_id=ws, dashboard_id=dash, message=dict(message))
        return self.publish_local(ws, dash, message)

    def _local_active_ids(self, *, now_monotonic: Optional[float] = None) -> Set[UUID]:
        mono = time.monotonic() if now_monotonic is None else now_monotonic
        active: Set[UUID] = set()
        expired: list[Tuple[str, str]] = []
        for key, ch in list(self._channels.items()):
            if ch.subscribers or (ch.grace_until > 0.0 and mono < ch.grace_until):
                self._add_uuid(active, ch.dashboard_id)
            elif not ch.subscribers and (ch.grace_until <= 0.0 or mono >= ch.grace_until):
                expired.append(key)
        for key in expired:
            self._channels.pop(key, None)
        return active

    def active_viewer_dashboard_ids(self, *, now_monotonic: Optional[float] = None) -> Set[UUID]:
        """Local viewer-active dashboard UUIDs (sync helper for unit/in-process callers)."""
        return self._local_active_ids(now_monotonic=now_monotonic)

    async def active_viewer_dashboard_ids_async(self, *, now_monotonic: Optional[float] = None) -> Set[UUID]:
        """Dashboard UUIDs with >= 1 active viewer across local + Redis leases without blocking the loop."""
        active = self._local_active_ids(now_monotonic=now_monotonic)
        if _redis_configured():
            for dash_id in await self._leased_dashboards_async():
                self._add_uuid(active, dash_id)
        return active

    @staticmethod
    def _add_uuid(target: Set[UUID], raw: str) -> None:
        try:
            target.add(UUID(raw))
        except (TypeError, ValueError):
            pass

    async def _get_pub_client(self):
        if self._redis_pub_client is None:
            self._redis_pub_client = _new_async_redis()
        return self._redis_pub_client

    async def _reset_pub_client(self) -> None:
        client = self._redis_pub_client
        self._redis_pub_client = None
        if client is not None:
            try:
                await client.aclose()
            except Exception:  # noqa: BLE001
                pass

    @staticmethod
    async def _redis_now(client: Any) -> float:
        """Now, on Redis's clock: every host writes and reads the leases by it, so none lapses early or late
        because two hosts' clocks differ."""
        seconds, microseconds = await client.time()
        return seconds + microseconds / 1_000_000

    async def refresh_viewer_lease_async(self, workspace_id: Any, dashboard_id: Any) -> None:
        """Extend the dashboard's viewer lease in Redis (no-op when Redis is not configured)."""
        if not _redis_configured():
            return
        try:
            client = await self._get_pub_client()
            if client is None:
                return
            ttl = max(15, int(self.grace_seconds()) + 15)
            until = await self._redis_now(client) + ttl
            # gt: a write held up on its way never shortens the lease a later one has already extended.
            await client.zadd(VIEWERS_KEY, {f"{workspace_id}:{dashboard_id}": until}, gt=True)
        except Exception:  # noqa: BLE001 — transient Redis failure degrades to in-process leases
            logger.debug("Telemetry viewer lease refresh skipped (Redis unavailable)")
            await self._reset_pub_client()

    async def _leased_dashboards_async(self) -> Set[str]:
        """The dashboards with a live lease, from any process; lapsed ones are dropped. Asked on every tick of
        every process, so it reads one key, never the keyspace."""
        try:
            client = await self._get_pub_client()
            if client is None:
                return set()
            now = await self._redis_now(client)
            await client.zremrangebyscore(VIEWERS_KEY, "-inf", now)
            leased = await client.zrangebyscore(VIEWERS_KEY, now, "+inf")
            return {member.partition(":")[2] for member in leased}
        except Exception:  # noqa: BLE001 — transient Redis failure degrades to in-process leases
            logger.debug("Telemetry viewer leases not read (Redis unavailable)")
            await self._reset_pub_client()
            return set()

    async def _publish_redis(self, ws: str, dash: str, message: Mapping[str, Any]) -> bool:
        try:
            client = await self._get_pub_client()
            if client is None:
                return False
            await client.publish(_pubsub_channel(ws, dash), json.dumps(dict(message), default=str))
            return True
        except Exception:  # noqa: BLE001
            logger.debug("Telemetry Redis publish failed; falling back to local broadcast")
            await self._reset_pub_client()
            return False

    def _ensure_redis_subscriber(self, key: Tuple[str, str]) -> None:
        if not _redis_configured() or key in self._redis_tasks:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        ready = asyncio.Event()
        self._redis_ready[key] = ready
        self._redis_tasks[key] = loop.create_task(self._redis_listener(key, ready))

    def _stop_redis_subscriber(self, key: Tuple[str, str]) -> None:
        self._redis_ready.pop(key, None)
        task = self._redis_tasks.pop(key, None)
        if task is not None and not task.done():
            task.cancel()

    def _has_subscribers(self, key: Tuple[str, str]) -> bool:
        ch = self._channels.get(key)
        return ch is not None and bool(ch.subscribers)

    async def _consume_pubsub_once(
        self, ws: str, dash: str, ready: asyncio.Event, on_ready: Callable[[], None]
    ) -> None:
        client = _new_async_pubsub_redis()
        if client is None:
            return
        pubsub = client.pubsub()
        channel_name = _pubsub_channel(ws, dash)
        try:
            await pubsub.subscribe(channel_name)
            ready.set()
            on_ready()
            async for item in pubsub.listen():
                if item.get("type") != "message":
                    continue
                try:
                    parsed = json.loads(item["data"])
                except (TypeError, ValueError):
                    continue
                if isinstance(parsed, dict):
                    self.publish_local(ws, dash, parsed)
        finally:
            ready.clear()
            try:
                await pubsub.unsubscribe(channel_name)
                await pubsub.aclose()
            except Exception:  # noqa: BLE001
                pass
            try:
                await client.aclose()
            except Exception:  # noqa: BLE001
                pass

    async def _redis_listener(self, key: Tuple[str, str], ready: asyncio.Event) -> None:
        ws, dash = key
        backoff = REDIS_RECONNECT_BASE_SECONDS
        reconnected = False

        def _mark_ready() -> None:
            nonlocal backoff
            backoff = REDIS_RECONNECT_BASE_SECONDS

        try:
            while self._has_subscribers(key):
                try:
                    if reconnected and self._on_redis_reconnect is not None:
                        await self._on_redis_reconnect(ws, dash)
                    await self._consume_pubsub_once(ws, dash, ready, _mark_ready)
                except asyncio.CancelledError:
                    raise
                except Exception:  # noqa: BLE001
                    logger.debug("Telemetry Redis listener reconnecting for %s:%s in %.1fs", ws, dash, backoff)
                if not self._has_subscribers(key):
                    break
                reconnected = True
                await asyncio.sleep(backoff)
                backoff = min(REDIS_RECONNECT_MAX_SECONDS, backoff * 2.0)
        finally:
            ready.clear()
            if self._redis_ready.get(key) is ready:
                self._redis_ready.pop(key, None)
            if self._redis_tasks.get(key) is asyncio.current_task():
                self._redis_tasks.pop(key, None)

    def end_streams(self) -> None:
        """End every open stream of this worker: each subscriber's generator stops at its next frame, so its
        response completes (``stream_snapshot.install_stream_drain`` calls it on a stop signal)."""
        for ch in list(self._channels.values()):
            for sub in list(ch.subscribers):
                _push_drop_oldest(sub.queue, None)

    async def shutdown_all(self) -> None:
        """Signal all SSE subscribers to exit cleanly, cancel Redis tasks, and close pooled clients."""
        self.end_streams()
        tasks = list(self._redis_tasks.values())
        self._redis_tasks.clear()
        self._redis_ready.clear()
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.wait(tasks, timeout=2.0)
        await self._reset_pub_client()
        self._channels.clear()
        self._user_counts.clear()
        self._ws_counts.clear()


_HUB: Optional[DashboardStreamHub] = None


def get_dashboard_stream_hub() -> DashboardStreamHub:
    global _HUB
    if _HUB is None:
        _HUB = DashboardStreamHub()
    return _HUB


def reset_dashboard_stream_hub() -> None:
    global _HUB
    _HUB = None


__all__ = [
    "LIVE_PUSH_REFUSED", "POLLED_VIEW_SECONDS", "REPLAY_HISTORY_MAX", "SUBSCRIBER_QUEUE_MAX", "DashboardStreamHub",
    "StreamCapacityExceeded", "StreamFrame", "get_dashboard_stream_hub", "live_push_refused",
    "live_push_refused_sentence", "reset_dashboard_stream_hub",
]
