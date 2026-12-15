"""PRD-308 §5.3 (D3/D4): viewer-gated dashboard SSE broadcast hub with Redis Pub/Sub & :lite fallback.

Guarantees:
* 1-to-N fan-out: N browser tabs on one dashboard share one upstream TSDB/log fetch per tick.
* Bounded per-subscriber queue (``maxsize=8``) with drop-oldest backpressure so slow tabs never stall
  fast tabs or grow memory.
* Per-user (``DASHBOARD_SSE_MAX_PER_USER``) and per-workspace (``DASHBOARD_SSE_MAX_PER_WORKSPACE``)
  connection caps raising ``StreamCapacityExceeded`` (HTTP 429).
* ``Last-Event-ID`` replay of the latest frame when a reconnecting tab is behind.
* Viewer grace period (``DASHBOARD_STREAM_GRACE_SECONDS``): keeps a dashboard active briefly after
  the last tab closes, then drops it cleanly so idle dashboards generate 0 upstream queries.
* When ``redis_configured`` (``bool(config.REDIS_URL)``): mirrors viewer leases in Redis
  (``dash:viewers:{ws}:{dash}``) and broadcasts ``updateDataModel`` frames over Redis Pub/Sub
  (``dash:stream:{ws}:{dash}``) for multi-worker/Enterprise installs; falls back cleanly to
  in-process fan-out on single-worker local / ``:lite`` installs.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Set, Tuple
from uuid import UUID

from config import config

logger = logging.getLogger(__name__)

SUBSCRIBER_QUEUE_MAX = 8
VIEWER_LEASE_PREFIX = "dash:viewers:"
STREAM_CHANNEL_PREFIX = "dash:stream:"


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
    queue: asyncio.Queue[StreamFrame]


@dataclass
class _DashboardChannel:
    workspace_id: str
    dashboard_id: str
    subscribers: Set[_Subscriber] = field(default_factory=set)
    seq: int = 0
    last_frame: Optional[StreamFrame] = None
    grace_until: float = 0.0


def _redis_configured() -> bool:
    return bool(getattr(config, "REDIS_URL", "") or "")


def _lease_key(workspace_id: str, dashboard_id: str) -> str:
    return f"{VIEWER_LEASE_PREFIX}{workspace_id}:{dashboard_id}"


def _pubsub_channel(workspace_id: str, dashboard_id: str) -> str:
    return f"{STREAM_CHANNEL_PREFIX}{workspace_id}:{dashboard_id}"


def _push_drop_oldest(queue: asyncio.Queue[StreamFrame], frame: StreamFrame) -> None:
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

    def __init__(self, *, grace_seconds: Optional[float] = None) -> None:
        self._grace_override = grace_seconds
        self._channels: Dict[Tuple[str, str], _DashboardChannel] = {}
        self._user_counts: Dict[str, int] = {}
        self._ws_counts: Dict[str, int] = {}
        self._redis_tasks: Dict[Tuple[str, str], asyncio.Task[None]] = {}

    def _grace(self) -> float:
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

        if (
            last_event_id is not None
            and channel.last_frame is not None
            and channel.last_frame.seq > last_event_id
        ):
            _push_drop_oldest(sub.queue, channel.last_frame)

        self._ensure_redis_subscriber(key)
        return sub

    def unsubscribe(self, sub: _Subscriber, *, now_monotonic: Optional[float] = None) -> None:
        key = (sub.workspace_id, sub.dashboard_id)
        channel = self._channels.get(key)
        if channel is not None and sub in channel.subscribers:
            channel.subscribers.discard(sub)
            self._decrement_counts(sub)
            if not channel.subscribers:
                mono = time.monotonic() if now_monotonic is None else now_monotonic
                channel.grace_until = mono + self._grace()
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
            channel = _DashboardChannel(workspace_id=ws, dashboard_id=dash)
            self._channels[key] = channel
        channel.seq += 1
        frame = StreamFrame(seq=channel.seq, workspace_id=ws, dashboard_id=dash, message=dict(message))
        channel.last_frame = frame
        for sub in list(channel.subscribers):
            _push_drop_oldest(sub.queue, frame)
        return frame

    async def publish(self, workspace_id: Any, dashboard_id: Any, message: Mapping[str, Any]) -> StreamFrame:
        """Broadcast an ``updateDataModel`` frame locally and (when configured) via Redis Pub/Sub."""
        ws, dash = str(workspace_id), str(dashboard_id)
        if _redis_configured():
            published = await self._publish_redis(ws, dash, message)
            if published:
                # If no local Redis subscriber task is active for this channel, still update local state.
                if (ws, dash) not in self._redis_tasks:
                    return self.publish_local(ws, dash, message)
                ch = self._channels.get((ws, dash))
                seq = (ch.seq + 1) if ch is not None else 1
                return StreamFrame(seq=seq, workspace_id=ws, dashboard_id=dash, message=dict(message))
        return self.publish_local(ws, dash, message)

    def active_viewer_dashboard_ids(self, *, now_monotonic: Optional[float] = None) -> Set[UUID]:
        """Dashboard UUIDs with >= 1 active viewer or still inside their post-disconnect grace window."""
        mono = time.monotonic() if now_monotonic is None else now_monotonic
        active: Set[UUID] = set()
        expired: list[Tuple[str, str]] = []
        for key, ch in list(self._channels.items()):
            if ch.subscribers or (ch.grace_until > 0.0 and mono < ch.grace_until):
                self._add_uuid(active, ch.dashboard_id)
            elif not ch.subscribers and ch.grace_until > 0.0 and mono >= ch.grace_until:
                expired.append(key)
        for key in expired:
            self._channels.pop(key, None)
        if _redis_configured():
            for dash_id in self._scan_redis_leases():
                self._add_uuid(active, dash_id)
        return active

    @staticmethod
    def _add_uuid(target: Set[UUID], raw: str) -> None:
        try:
            target.add(UUID(raw))
        except (TypeError, ValueError):
            pass

    def refresh_viewer_lease(self, workspace_id: Any, dashboard_id: Any) -> None:
        """Refresh the Redis viewer lease key (no-op when Redis is not configured)."""
        if not _redis_configured():
            return
        try:
            from core.redis.client import get_redis_client

            client = get_redis_client()
            if client is None or getattr(client, "_client", None) is None:
                return
            ttl = max(15, int(self._grace()) + 15)
            client._client.setex(_lease_key(str(workspace_id), str(dashboard_id)), ttl, "1")
        except Exception:  # noqa: BLE001 — transient Redis failure degrades to in-process leases
            logger.debug("Telemetry viewer lease refresh skipped (Redis unavailable)")

    def _scan_redis_leases(self) -> Set[str]:
        found: Set[str] = set()
        try:
            from core.redis.client import get_redis_client

            client = get_redis_client()
            raw_client = getattr(client, "_client", None) if client is not None else None
            if raw_client is None:
                return found
            for raw_key in raw_client.scan_iter(match=f"{VIEWER_LEASE_PREFIX}*", count=100):
                key_str = raw_key.decode("utf-8") if isinstance(raw_key, bytes) else str(raw_key)
                parts = key_str[len(VIEWER_LEASE_PREFIX):].split(":", 1)
                if len(parts) == 2 and parts[1]:
                    found.add(parts[1])
        except Exception:  # noqa: BLE001
            logger.debug("Telemetry viewer lease scan skipped (Redis unavailable)")
        return found

    async def _publish_redis(self, ws: str, dash: str, message: Mapping[str, Any]) -> bool:
        try:
            import redis.asyncio as aioredis

            client = aioredis.from_url(config.REDIS_URL, decode_responses=True)
            try:
                await client.publish(_pubsub_channel(ws, dash), json.dumps(dict(message), default=str))
                return True
            finally:
                await client.aclose()
        except Exception:  # noqa: BLE001
            logger.debug("Telemetry Redis publish failed; falling back to local broadcast")
            return False

    def _ensure_redis_subscriber(self, key: Tuple[str, str]) -> None:
        if not _redis_configured() or key in self._redis_tasks:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._redis_tasks[key] = loop.create_task(self._redis_listener(key))

    def _stop_redis_subscriber(self, key: Tuple[str, str]) -> None:
        task = self._redis_tasks.pop(key, None)
        if task is not None and not task.done():
            task.cancel()

    async def _redis_listener(self, key: Tuple[str, str]) -> None:
        ws, dash = key
        try:
            import redis.asyncio as aioredis

            client = aioredis.from_url(config.REDIS_URL, decode_responses=True)
            pubsub = client.pubsub()
            await pubsub.subscribe(_pubsub_channel(ws, dash))
            try:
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
                await pubsub.unsubscribe(_pubsub_channel(ws, dash))
                await pubsub.aclose()
                await client.aclose()
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            logger.debug("Telemetry Redis listener ended for %s:%s", ws, dash)
        finally:
            self._redis_tasks.pop(key, None)

    async def shutdown_all(self) -> None:
        """Cancel all Redis subscriber tasks and clear channels cleanly."""
        tasks = list(self._redis_tasks.values())
        self._redis_tasks.clear()
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.wait(tasks, timeout=2.0)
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
    "SUBSCRIBER_QUEUE_MAX", "DashboardStreamHub", "StreamCapacityExceeded", "StreamFrame",
    "get_dashboard_stream_hub", "reset_dashboard_stream_hub",
]
