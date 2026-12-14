"""PRD-300 live telemetry SSE hub: viewer-gated ticks and A2UI 1.0 updateDataModel fan-out."""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, Optional, Set, Tuple
from uuid import UUID

from services.a2ui_pages.catalogue import FEEDS_ROOT
from services.a2ui_pages.document import dashboard_surface_id, data_model_update

FEEDS_PATH = "/" + FEEDS_ROOT
DEFAULT_GRACE_SECONDS = 30.0
SUBSCRIBER_QUEUE_MAX = 32

FeedFetcher = Callable[[], Awaitable[Dict[str, Any]]]


@dataclass(frozen=True)
class StreamFrame:
    """One serialized A2UI 1.0 `updateDataModel` SSE event."""

    seq: int
    emitted_at: float
    payload: Dict[str, Any]

    def to_sse(self) -> str:
        body = json.dumps(self.payload, separators=(",", ":"))
        return f"id: {self.seq}\nevent: updateDataModel\ndata: {body}\n\n"


@dataclass
class _DashboardChannel:
    dashboard_id: UUID
    interval_seconds: float
    grace_seconds: float
    has_alert_rules: bool
    fetcher: FeedFetcher
    subscribers: Set[asyncio.Queue[StreamFrame]] = field(default_factory=set)
    producer_task: Optional[asyncio.Task[None]] = None
    grace_task: Optional[asyncio.Task[None]] = None
    last_frame: Optional[StreamFrame] = None
    seq: int = 0
    upstream_fetches: int = 0


class ViewerGatedDashboardHub:
    """Fans out one upstream TSDB/log fetch per tick to all viewers and stops polling when idle.

    - Multiple tabs on the same `(workspace_id, dashboard_id)` share one producer task (N tabs -> 1 query/tick).
    - When the last viewer disconnects and `has_alert_rules` is False, a grace timer runs (`grace_seconds`,
      default 30s) before stopping the producer so reloads stay warm and idle dashboards burn 0 queries.
    - Dashboards with active alert rules continue evaluating even with 0 viewers.
    """

    def __init__(self, *, default_grace_seconds: float = DEFAULT_GRACE_SECONDS) -> None:
        self._default_grace = default_grace_seconds
        self._channels: Dict[Tuple[str, str], _DashboardChannel] = {}

    def _key(self, workspace_id: Any, dashboard_id: Any) -> Tuple[str, str]:
        return (str(workspace_id), str(dashboard_id))

    def active_viewers(self, workspace_id: Any, dashboard_id: Any) -> int:
        ch = self._channels.get(self._key(workspace_id, dashboard_id))
        return len(ch.subscribers) if ch else 0

    def is_running(self, workspace_id: Any, dashboard_id: Any) -> bool:
        ch = self._channels.get(self._key(workspace_id, dashboard_id))
        return bool(ch and ch.producer_task and not ch.producer_task.done())

    def upstream_fetch_count(self, workspace_id: Any, dashboard_id: Any) -> int:
        ch = self._channels.get(self._key(workspace_id, dashboard_id))
        return ch.upstream_fetches if ch else 0

    def _publish(self, ch: _DashboardChannel, feeds_data: Dict[str, Any]) -> StreamFrame:
        ch.seq += 1
        surface_id = dashboard_surface_id(ch.dashboard_id)
        message = data_model_update(surface_id, FEEDS_PATH, feeds_data)
        frame = StreamFrame(
            seq=ch.seq,
            emitted_at=time.monotonic(),
            payload={"messages": [message], "seq": ch.seq},
        )
        ch.last_frame = frame
        for q in list(ch.subscribers):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            q.put_nowait(frame)
        return frame

    async def _produce(self, key: Tuple[str, str], ch: _DashboardChannel) -> None:
        try:
            while True:
                feeds_data = await ch.fetcher()
                ch.upstream_fetches += 1
                self._publish(ch, feeds_data)
                await asyncio.sleep(ch.interval_seconds)
        except asyncio.CancelledError:
            return

    async def _stop_after_grace(self, key: Tuple[str, str], ch: _DashboardChannel) -> None:
        try:
            await asyncio.sleep(ch.grace_seconds)
            if not ch.subscribers and not ch.has_alert_rules and ch.producer_task:
                ch.producer_task.cancel()
                await asyncio.gather(ch.producer_task, return_exceptions=True)
                ch.producer_task = None
        except asyncio.CancelledError:
            return

    def _ensure_channel(
        self,
        workspace_id: Any,
        dashboard_id: UUID,
        fetcher: FeedFetcher,
        *,
        interval_seconds: float,
        grace_seconds: Optional[float],
        has_alert_rules: bool,
    ) -> Tuple[Tuple[str, str], _DashboardChannel]:
        key = self._key(workspace_id, dashboard_id)
        ch = self._channels.get(key)
        if ch is None:
            ch = _DashboardChannel(
                dashboard_id=dashboard_id,
                interval_seconds=max(0.01, interval_seconds),
                grace_seconds=self._default_grace if grace_seconds is None else grace_seconds,
                has_alert_rules=has_alert_rules,
                fetcher=fetcher,
            )
            self._channels[key] = ch
        else:
            ch.has_alert_rules = has_alert_rules
        if ch.grace_task and not ch.grace_task.done():
            ch.grace_task.cancel()
            ch.grace_task = None
        if ch.producer_task is None or ch.producer_task.done():
            ch.producer_task = asyncio.create_task(self._produce(key, ch))
        return key, ch

    async def subscribe(
        self,
        workspace_id: Any,
        dashboard_id: UUID,
        fetcher: FeedFetcher,
        *,
        interval_seconds: float = 5.0,
        grace_seconds: Optional[float] = None,
        has_alert_rules: bool = False,
        last_event_id: Optional[int] = None,
    ) -> AsyncIterator[StreamFrame]:
        """Yield live A2UI 1.0 `updateDataModel` frames while connected; triggers grace shutdown on exit."""
        key, ch = self._ensure_channel(
            workspace_id,
            dashboard_id,
            fetcher,
            interval_seconds=interval_seconds,
            grace_seconds=grace_seconds,
            has_alert_rules=has_alert_rules,
        )
        queue: asyncio.Queue[StreamFrame] = asyncio.Queue(maxsize=SUBSCRIBER_QUEUE_MAX)
        ch.subscribers.add(queue)
        try:
            if ch.last_frame is not None and (last_event_id is None or ch.last_frame.seq > last_event_id):
                yield ch.last_frame
            while True:
                yield await queue.get()
        finally:
            ch.subscribers.discard(queue)
            if not ch.subscribers and not ch.has_alert_rules:
                ch.grace_task = asyncio.create_task(self._stop_after_grace(key, ch))

    async def shutdown_all(self) -> None:
        tasks = []
        for ch in self._channels.values():
            if ch.grace_task and not ch.grace_task.done():
                ch.grace_task.cancel()
                tasks.append(ch.grace_task)
            if ch.producer_task and not ch.producer_task.done():
                ch.producer_task.cancel()
                tasks.append(ch.producer_task)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._channels.clear()
