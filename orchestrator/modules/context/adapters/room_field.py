"""PRD-289 Wave 3 (§5.8, US-301): a room's shared field, kept by the Mission field's own adapter.

One field implementation: a room's entries live in the same Qdrant collection (``SHARED_COLLECTION``), are
embedded by the adapter's embedder, written with the adapter's retried upsert, deduplicated and reinforced as
a Mission's patterns are, and ranked by the adapter's own scoring (``_scored_search_inner``: resonance,
decay, archival, Hebbian reinforcement). What differs is the owner: a room's entry is keyed by ``room_id``
(``room_field_keys``) and carries no ``field_id`` and no ``workspace_id``, so nothing that reads a Mission's
field or a workspace's recall can reach it.

The ranked search is called below its telemetry wrapper (``_scored_search``): that wrapper sends the query's
words to the retrieval scores, and a room's words are not read outside the room.

A field is made by its first entry: there is nothing to create first. It holds at most
``config.ROOM_FIELD_MAX_ENTRIES``: before a new entry would pass that, the entries that have decayed below the
archival line go, then the weakest (``removed_for_one_more``), never the room's current summary. Each entry
names the person whose turn wrote it (``asker_id``, from the room's mark, never a parameter), so erasing that
person removes it (``delete_asked_by``). It is deleted with its room (``delete``) and erased with its workspace
(``VectorFieldSharedContext.erase_workspace``).

A write is two steps (``ready``, then ``put``) so the embedding is made before the caller locks the room's row,
and only the store's write runs under that lock. Between them the caller commits the room's mark
(``modules.tools.discovery.handlers_room_field._written``), so a room with no mark has no entries: a room's
delete and a person's erasure call ``delete`` and ``delete_asked_by`` only where a room is marked.
"""
from __future__ import annotations

import hashlib
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Dict, List, Optional, Sequence

from config import config
from core.qdrant import FieldCondition, Filter, FilterSelector, MatchValue, PayloadSchemaType, PointStruct
from core.qdrant_writes import upsert_retrying_a_timeout_once
from core.security.room_turn import current_room_turn
from modules.context.adapters.room_field_keys import (
    ASKER_KEY, KIND_KEY, MESSAGE_KEY, ROOM_KEY, ROOM_WORKSPACE_KEY, asked_by_filter, room_filter,
    rooms_of_workspace_filter,
)
from modules.context.adapters.vector_field import SCROLL_PAGE, SHARED_COLLECTION, VectorFieldSharedContext

logger = logging.getLogger(__name__)

KIND_FINDING = "finding"
KIND_SUMMARY = "summary"
# What one room entry carries in an export (the Mission's keys, then the room's own).
EXPORT_KEYS = ("key", "value", "strength", "agent_id", "created_at", "last_accessed", "access_count",
               ROOM_KEY, KIND_KEY, MESSAGE_KEY)
# The payload indexes a room's reads and deletes filter on (``asker_id``: a person's erasure).
_INDEXED = ((ROOM_KEY, PayloadSchemaType.KEYWORD), (ROOM_WORKSPACE_KEY, PayloadSchemaType.KEYWORD),
            (ASKER_KEY, PayloadSchemaType.INTEGER))
# What the cap and the has-entries read need of an entry: its decay, its age and whether it is a summary.
_SCORED_KEYS = ["strength", "last_accessed", "access_count", "created_at", KIND_KEY]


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


@dataclass(frozen=True)
class ReadyEntry:
    """An entry ready to be put in its room's field: its hash, and its vector (None when the same words were
    already in the room's field, so nothing was embedded)."""

    entry: RoomFieldEntry
    content_hash: str
    vector: Optional[List[float]]


@dataclass(frozen=True)
class ScoredEntry:
    """What the cap reads of one entry: its id, current strength, whether it has decayed below the archival
    line (as a read drops it), when it was made and its kind."""

    id: str
    strength: float
    faded: bool
    created_at: str
    kind: Optional[str]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def asker_of(room_id: str) -> Optional[int]:
    """The person whose turn is writing into ``room_id`` now: the room mark's asker; None with no mark for
    that room."""
    turn = current_room_turn()
    if turn is None or str(turn.room_id) != str(room_id) or turn.asker_id is None:
        return None
    return int(turn.asker_id)


def entry_payload(entry: RoomFieldEntry, content_hash: str, strength: float) -> Dict[str, Any]:
    """The point's payload: the room's keys, the asker the room's mark names, and the scoring keys the adapter
    reads; no ``field_id``, no ``workspace_id`` and no ``subject_id``."""
    now = _now()
    return {
        ROOM_KEY: str(entry.room_id), ROOM_WORKSPACE_KEY: str(entry.workspace_id), KIND_KEY: entry.kind,
        MESSAGE_KEY: entry.message_id, ASKER_KEY: asker_of(entry.room_id), "agent_id": int(entry.agent_id),
        "key": entry.key, "value": entry.value, "strength": strength, "created_at": now, "last_accessed": now,
        "access_count": 0, "expired_at": None, "content_hash": content_hash,
    }


def current_summary(entries: Sequence[ScoredEntry]) -> Optional[str]:
    """The id of the room's newest summary (US-302), the one the cap never removes; None without one."""
    summaries = [e for e in entries if e.kind == KIND_SUMMARY]
    return max(summaries, key=lambda e: e.created_at).id if summaries else None


def removed_for_one_more(entries: Sequence[ScoredEntry], cap: int) -> List[str]:
    """The ids to remove so one more entry fits within ``cap``: every entry decayed below the archival line,
    then, while still at the cap, the weakest (lowest current strength, oldest first on a tie). Never the
    room's current summary."""
    summary = current_summary(entries)
    faded = [e.id for e in entries if e.faded and e.id != summary]
    gone = set(faded)
    live = [e for e in entries if e.id not in gone]
    excess = max(len(live) - cap + 1, 0)
    weakest = sorted((e for e in live if e.id != summary), key=lambda e: (e.strength, e.created_at))[:excess]
    return [*faded, *(e.id for e in weakest)]


class RoomField:
    """The rooms' fields, over one ``VectorFieldSharedContext`` (its client, embedder and scoring)."""

    def __init__(self, inner: VectorFieldSharedContext) -> None:
        self._inner = inner
        self._indexed = False

    async def _ready(self) -> None:
        """The shared collection, and the payload indexes a room's reads filter on: made once per instance (the
        turn's is one per process, ``services.rooms.field.shared_room_field``). Two tasks that race both ask;
        Qdrant takes an index it already has."""
        await self._inner.ensure_shared_collection()
        if self._indexed:
            return
        for name, schema in _INDEXED:
            try:
                await self._inner._client.create_payload_index(
                    collection_name=SHARED_COLLECTION, field_name=name, field_schema=schema, wait=True)
            except Exception:  # noqa: BLE001 — "already exists" after the first boot; logged
                logger.debug("[RoomField] payload index %s present", name, exc_info=True)
        self._indexed = True

    async def _same_entry(self, room_id: str, content_hash: str) -> Any:
        flt = Filter(must=[*room_filter(room_id).must,
                           FieldCondition(key="content_hash", match=MatchValue(value=content_hash))])
        points, _ = await self._inner._client.scroll(collection_name=SHARED_COLLECTION, scroll_filter=flt,
                                                     limit=1, with_payload=False, with_vectors=False)
        return points[0] if points else None

    async def _pages(self, room_id: str) -> AsyncIterator[List[Any]]:
        """The room's entries, a page at a time, with what the cap and the has-entries read need."""
        offset: Any = None
        while True:
            points, offset = await self._inner._client.scroll(
                collection_name=SHARED_COLLECTION, scroll_filter=room_filter(room_id), limit=SCROLL_PAGE,
                offset=offset, with_payload=_SCORED_KEYS, with_vectors=False)
            if points:
                yield points
            if not points or offset is None:
                return

    def _scored(self, point: Any, now: datetime) -> ScoredEntry:
        """One entry's current strength at ``now``, and whether it has decayed below the archival line: the
        test a read applies (``VectorFieldSharedContext._scored_search_inner``)."""
        payload = point.payload or {}
        age = now - datetime.fromisoformat(payload["last_accessed"])
        age_hours = age.total_seconds() / 3600
        strength = self._inner._compute_decayed_strength(payload["strength"], age_hours, payload["access_count"])
        return ScoredEntry(id=str(point.id), strength=strength, faded=strength < self._inner._archival_threshold,
                           created_at=str(payload.get("created_at") or ""), kind=payload.get(KIND_KEY))

    async def ready(self, entry: RoomFieldEntry) -> ReadyEntry:
        """``entry`` embedded, unless the same words are already in its room's field (no lock needed)."""
        await self._ready()
        content_hash = hashlib.sha256(f"{entry.key}: {entry.value}".encode()).hexdigest()
        same = await self._same_entry(entry.room_id, content_hash)
        vector = None if same is not None else await self._inner._embedder.generate_embedding(
            f"{entry.key}: {entry.value}")
        return ReadyEntry(entry=entry, content_hash=content_hash, vector=vector)

    async def put(self, ready: ReadyEntry) -> None:
        """Put a ready entry in its room's field (made by its first entry). The same words again reinforce the
        entry already there, as a Mission's field does; a new entry first makes room for itself within the cap.
        Raises when the store does not take it."""
        entry = ready.entry
        same = await self._same_entry(entry.room_id, ready.content_hash)
        if same is not None:
            await self._inner._reinforce_single(same.id)
            return
        vector = ready.vector
        if vector is None:  # the same words were there when it was readied and are gone now
            vector = await self._inner._embedder.generate_embedding(f"{entry.key}: {entry.value}")
        await self._make_room_for_one(entry.room_id)
        strength = min(max(float(entry.strength), 0.0), 1.0) * self._inner._boundary_permeability
        point = PointStruct(id=str(uuid.uuid4()), vector=vector,
                            payload=entry_payload(entry, ready.content_hash, strength))
        await upsert_retrying_a_timeout_once(self._inner._client, SHARED_COLLECTION, [point])

    async def write(self, entry: RoomFieldEntry) -> None:
        """``ready`` then ``put``, in one call. Raises when the store does not take it."""
        await self.put(await self.ready(entry))

    async def _make_room_for_one(self, room_id: str) -> None:
        """At the cap (``config.ROOM_FIELD_MAX_ENTRIES``, one count), the entries ``removed_for_one_more``
        names are deleted, so the new one keeps the room's field within it."""
        cap = max(int(config.ROOM_FIELD_MAX_ENTRIES), 1)
        if await self._inner._count_by_filter(room_filter(room_id)) < cap:
            return
        now = datetime.now(timezone.utc)
        entries = [self._scored(point, now) async for page in self._pages(room_id) for point in page]
        doomed = removed_for_one_more(entries, cap)
        if doomed:
            await self._inner._client.delete(collection_name=SHARED_COLLECTION, points_selector=doomed)
            logger.info("[RoomField] room %s's field at its cap: %d entr(ies) removed", room_id, len(doomed))

    async def search(self, room_id: str, query: str, top_k: int, record_access: bool = True) -> List[Dict[str, Any]]:
        """The room's entries most relevant to ``query``, ranked as a Mission's field is; no other entry. The
        query's words are not logged."""
        await self._ready()
        return await self._inner._scored_search_inner(room_filter(room_id), query, top_k, label=f"room={room_id}",
                                                      record_access=record_access, log_query=False)

    async def has_entries(self, room_id: str) -> bool:
        """Whether the room's field holds at least one entry a read would return: one not decayed below the
        archival line (the read's own test). Reads a page at a time and stops at the first. Raises when the
        store does not answer."""
        now = datetime.now(timezone.utc)
        async for page in self._pages(room_id):
            if any(not self._scored(point, now).faded for point in page):
                return True
        return False

    async def stability(self, room_id: str) -> Dict[str, Any]:
        """How settled the room's field is, read without reinforcing anything: how many entries, how many still
        above the archival line, and their mean decayed strength."""
        patterns = await self._inner._list_patterns(room_filter(room_id), f"room={room_id}")
        strengths = [p["decayed_strength"] for p in patterns]
        active = sum(1 for p in patterns if not p["is_archived"])
        mean = round(sum(strengths) / len(strengths), 4) if strengths else 0.0
        return {"pattern_count": len(patterns), "active_patterns": active, "avg_strength": mean}

    async def delete(self, room_id: str) -> int:
        """Delete every entry of the room's field (asked for a marked room only); how many there were. Raises
        when the store does not take the delete (the caller keeps the room)."""
        flt = room_filter(room_id)
        count = await self._inner._count_by_filter(flt)
        await self._inner._client.delete(collection_name=SHARED_COLLECTION, points_selector=FilterSelector(filter=flt))
        logger.info("[RoomField] deleted %d entr(ies) of room %s's field", count, room_id)
        return count

    async def delete_asked_by(self, workspace_id: str, asker_id: int) -> int:
        """Delete every room entry of ``workspace_id`` that a turn of ``asker_id`` wrote, in any room; how many
        there were. Raises when the store does not take the delete."""
        await self._ready()
        flt = asked_by_filter(str(workspace_id), int(asker_id))
        count = await self._inner._count_by_filter(flt)
        await self._inner._client.delete(collection_name=SHARED_COLLECTION, points_selector=FilterSelector(filter=flt))
        logger.info("[RoomField] deleted %d room entr(ies) asked by person %s in workspace %s", count, asker_id,
                    workspace_id)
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


__all__ = ["EXPORT_KEYS", "KIND_FINDING", "KIND_SUMMARY", "ReadyEntry", "RoomField", "RoomFieldEntry", "ScoredEntry",
           "asker_of", "current_summary", "entry_payload", "export_with_rooms", "removed_for_one_more"]
