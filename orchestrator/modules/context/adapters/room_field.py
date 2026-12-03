"""PRD-289 Wave 3 (§5.8, US-301): a room's shared field, kept by the Mission field's own adapter.

One field implementation: a room's entries live in the same Qdrant collection (``SHARED_COLLECTION``), are
embedded by the adapter's embedder, written with the adapter's retried upsert, deduplicated and reinforced as
a Mission's patterns are, and ranked by the adapter's own scoring (``_scored_search_inner``: resonance,
decay, archival, Hebbian reinforcement). What differs is the owner: a room's entry is keyed by ``room_id``
(``room_field_keys``) and carries no ``field_id`` and no ``workspace_id``, so nothing that reads a Mission's
field or a workspace's recall can reach it.

The ranked search is called below its telemetry wrapper (``_scored_search``): that wrapper sends the query's
words to the retrieval scores, and a room's words are not read outside the room.

A field is made by its first entry: there is nothing to create first. It is deleted with its room
(``delete``) and erased with its workspace (``VectorFieldSharedContext.erase_workspace``).
"""
from __future__ import annotations

import hashlib
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Dict, List, Optional

from core.qdrant import FieldCondition, Filter, FilterSelector, MatchValue, PayloadSchemaType, PointStruct
from core.qdrant_writes import upsert_retrying_a_timeout_once
from modules.context.adapters.room_field_keys import (
    KIND_KEY, MESSAGE_KEY, ROOM_KEY, ROOM_WORKSPACE_KEY, room_filter, rooms_of_workspace_filter,
)
from modules.context.adapters.vector_field import SCROLL_PAGE, SHARED_COLLECTION, VectorFieldSharedContext

logger = logging.getLogger(__name__)

KIND_FINDING = "finding"
KIND_SUMMARY = "summary"
# What one room entry carries in an export (the Mission's keys, then the room's own).
EXPORT_KEYS = ("key", "value", "strength", "agent_id", "created_at", "last_accessed", "access_count",
               ROOM_KEY, KIND_KEY, MESSAGE_KEY)
_INDEXED = (ROOM_KEY, ROOM_WORKSPACE_KEY)


@dataclass(frozen=True)
class RoomFieldEntry:
    """One entry: bounded text written in room ``room_id`` of ``workspace_id`` by ``agent_id``, from the message
    ``message_id`` when known."""

    room_id: str
    workspace_id: str
    key: str
    value: str
    kind: str
    agent_id: int
    message_id: Optional[str] = None
    strength: float = 1.0


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def entry_payload(entry: RoomFieldEntry, content_hash: str, strength: float) -> Dict[str, Any]:
    """The point's payload: the room's keys and the scoring keys the adapter reads; no ``field_id``, no
    ``workspace_id`` and no ``subject_id``."""
    now = _now()
    return {
        ROOM_KEY: str(entry.room_id), ROOM_WORKSPACE_KEY: str(entry.workspace_id), KIND_KEY: entry.kind,
        MESSAGE_KEY: entry.message_id, "agent_id": int(entry.agent_id), "key": entry.key, "value": entry.value,
        "strength": strength, "created_at": now, "last_accessed": now, "access_count": 0, "expired_at": None,
        "content_hash": content_hash,
    }


class RoomField:
    """The rooms' fields, over one ``VectorFieldSharedContext`` (its client, embedder and scoring)."""

    def __init__(self, inner: VectorFieldSharedContext) -> None:
        self._inner = inner
        self._indexed = False

    async def _ready(self) -> None:
        """The shared collection, and the payload indexes a room's reads filter on (idempotent in Qdrant)."""
        await self._inner.ensure_shared_collection()
        if self._indexed:
            return
        for name in _INDEXED:
            try:
                await self._inner._client.create_payload_index(
                    collection_name=SHARED_COLLECTION, field_name=name, field_schema=PayloadSchemaType.KEYWORD,
                    wait=True)
            except Exception:  # noqa: BLE001 — "already exists" after the first boot; logged
                logger.debug("[RoomField] payload index %s present", name, exc_info=True)
        self._indexed = True

    async def _same_entry(self, room_id: str, content_hash: str) -> Any:
        flt = Filter(must=[*room_filter(room_id).must,
                           FieldCondition(key="content_hash", match=MatchValue(value=content_hash))])
        points, _ = await self._inner._client.scroll(collection_name=SHARED_COLLECTION, scroll_filter=flt,
                                                     limit=1, with_payload=False, with_vectors=False)
        return points[0] if points else None

    async def write(self, entry: RoomFieldEntry) -> None:
        """Write ``entry`` into its room's field (made by its first entry). The same words again reinforce the
        entry already there, as a Mission's field does. Raises when the store does not take it."""
        await self._ready()
        content = f"{entry.key}: {entry.value}"
        content_hash = hashlib.sha256(content.encode()).hexdigest()
        same = await self._same_entry(entry.room_id, content_hash)
        if same is not None:
            await self._inner._reinforce_single(same.id)
            return
        vector = await self._inner._embedder.generate_embedding(content)
        strength = min(max(float(entry.strength), 0.0), 1.0) * self._inner._boundary_permeability
        point = PointStruct(id=str(uuid.uuid4()), vector=vector, payload=entry_payload(entry, content_hash, strength))
        await upsert_retrying_a_timeout_once(self._inner._client, SHARED_COLLECTION, [point])

    async def search(self, room_id: str, query: str, top_k: int, record_access: bool = True) -> List[Dict[str, Any]]:
        """The room's entries most relevant to ``query``, ranked as a Mission's field is; no other entry."""
        await self._ready()
        return await self._inner._scored_search_inner(room_filter(room_id), query, top_k, label=f"room={room_id}",
                                                      record_access=record_access)

    async def has_entries(self, room_id: str) -> bool:
        """Whether the room's field holds at least one entry: one scroll of one point, no payload. Raises when
        the store does not answer."""
        points, _ = await self._inner._client.scroll(collection_name=SHARED_COLLECTION,
                                                     scroll_filter=room_filter(room_id), limit=1,
                                                     with_payload=False, with_vectors=False)
        return bool(points)

    async def stability(self, room_id: str) -> Dict[str, Any]:
        """How settled the room's field is, read without reinforcing anything: how many entries, how many still
        above the archival line, and their mean decayed strength."""
        patterns = await self._inner._list_patterns(room_filter(room_id), f"room={room_id}")
        strengths = [p["decayed_strength"] for p in patterns]
        active = sum(1 for p in patterns if not p["is_archived"])
        mean = round(sum(strengths) / len(strengths), 4) if strengths else 0.0
        return {"pattern_count": len(patterns), "active_patterns": active, "avg_strength": mean}

    async def delete(self, room_id: str) -> int:
        """Delete every entry of the room's field; how many there were. Raises when the store does not take
        the delete (the caller keeps the room)."""
        flt = room_filter(room_id)
        count = await self._inner._count_by_filter(flt)
        await self._inner._client.delete(collection_name=SHARED_COLLECTION, points_selector=FilterSelector(filter=flt))
        logger.info("[RoomField] deleted %d entr(ies) of room %s's field", count, room_id)
        return count

    async def scroll_workspace(self, workspace_id: str, page_size: int = SCROLL_PAGE) -> AsyncIterator[List[Dict[str, Any]]]:
        """Every room entry of a workspace, a page of export lines at a time (its export and move only)."""
        offset: Any = None
        while True:
            points, offset = await self._inner._client.scroll(
                collection_name=SHARED_COLLECTION, scroll_filter=rooms_of_workspace_filter(workspace_id),
                limit=page_size, offset=offset, with_payload=True, with_vectors=False)
            if points:
                yield [{key: (p.payload or {}).get(key) for key in EXPORT_KEYS} for p in points]
            if not points or offset is None:
                return


async def export_with_rooms(inner: VectorFieldSharedContext, workspace_id: str) -> List[Dict[str, Any]]:
    """The GDPR export's field lines: the workspace's Mission patterns (``export_workspace``, as before), then
    every entry of its rooms' fields, which travel with the workspace as its Missions' do."""
    missions = await inner.export_workspace(str(workspace_id))
    rooms = [line async for page in RoomField(inner).scroll_workspace(str(workspace_id)) for line in page]
    return [*missions, *rooms]


__all__ = ["EXPORT_KEYS", "KIND_FINDING", "KIND_SUMMARY", "RoomField", "RoomFieldEntry", "entry_payload",
           "export_with_rooms"]
