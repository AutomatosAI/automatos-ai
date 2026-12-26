"""
Durable Memory Store — PRD-187 S1 (P2-06, the un-split)
========================================================

In-process L3 durable memory on the platform's own Qdrant — the same
running instance field memory uses (``vector_field.py``), second collection.
Replaces the mem0-fork-as-a-service: no HTTP hop, no circuit breaker, no
remote deployment to die silently. When this store is unreachable the
failure is LOUD (error-level with traceback) — a health signal, never a
silent skip.

Interface mirrors the retired fork client (add/search/get_all/delete)
so ``UnifiedMemoryService``'s L3 seam rewires mechanically, plus the
filter-delete surfaces (workspace GDPR erase/export, exact-namespace
erase) the old per-namespace HTTP API could never offer.

Points carry both the ``namespace`` (the MemoryNamespace user_id string —
``mem:{ws}``, ``mem:{ws}:agent:{id}``, …) and a top-level ``workspace_id``
payload so tenancy is fail-closed and GDPR erasure is one filter delete.
"""

from __future__ import annotations

import hashlib
import heapq
import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple, Union

from config import config
from core.llm.embedding_manager import EmbeddingManager
from core.qdrant import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    HasIdCondition,
    HnswConfigDiff,
    MatchAny,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    QdrantRestClient,
    VectorParams,
)
from core.qdrant_writes import is_timeout, upsert_retrying_a_timeout_once
from modules.memory.injection_filter import STATED_BY_KEY, deletable_by
from core.security.end_user_turn import (owned_reads_go_to_its_end_user, reads_its_end_users_memory,
                                         writes_to_its_end_user)
from core.security.memory_audience import current_reader, for_its_reader, labels_what_its_reader_writes, visible_to
from modules.memory.memory_tool import MEMORY_PATH_KEY
from modules.memory.retired import is_retired, leaves_out_retired, retired_metadata, unretired
from modules.memory.search_cache import forgets_cached_searches

logger = logging.getLogger(__name__)

# Points per scroll request.
SCROLL_PAGE = 256
# P256-FIX-N14-4: what ``delete_in_workspace`` found.
DELETED = "deleted"
NOT_FOUND = "not_found"
NOT_THEIRS = "not_theirs"


def filter_by_relevance_floor(results: List[Dict], floor: float) -> List[Dict]:
    """Drop scored results below the similarity floor (PRD-159 S3).

    Results without a score are kept (cannot judge); scored-but-below-floor are
    dropped so low-relevance junk is never injected into context. A floor <= 0
    disables filtering. (Rehoused from the retired mem0 client — the rule is
    store-agnostic.)
    """
    if not floor or floor <= 0:
        return results
    return [r for r in results if r.get("score") is None or (r.get("score") or 0) >= floor]


def workspace_from_namespace(user_id: str) -> Optional[str]:
    """Extract the workspace id from a MemoryNamespace user_id string.

    All L3 namespaces are ``mem:{workspace_id}[:scope...]`` (PRD-79); scoped
    callers that don't pass an explicit workspace_id still get fail-closed
    tenancy on the payload via this parse.
    """
    if not user_id or not user_id.startswith("mem:"):
        return None
    parts = user_id.split(":")
    return parts[1] if len(parts) > 1 and parts[1] else None


def _made_before(created_at: Any, cutoff: datetime) -> bool:
    """A point's ``created_at`` (an ISO time, as ``add`` writes it) is before ``cutoff``; False when unreadable."""
    try:
        made = datetime.fromisoformat(str(created_at).replace("Z", "+00:00"))
    except ValueError:
        return False
    return (made if made.tzinfo else made.replace(tzinfo=timezone.utc)) < cutoff


def _content_hash(text: str, metadata: Dict[str, Any]) -> str:
    """What two writes to one namespace must share to be the same memory: the text, and for a memory
    tool's note its path too, so two files that hold the same text stay two files."""
    path = metadata.get(MEMORY_PATH_KEY)
    return hashlib.sha256((f"{path}\0{text}" if path else text).encode()).hexdigest()


def _any_of(values_by_key: Optional[Dict[str, List[str]]]) -> Optional[List[FieldCondition]]:
    """The filter's ``should`` (or ``must_not``): a condition per payload key, that it holds one of its values."""
    return [FieldCondition(key=key, match=MatchAny(any=list(values)))
            for key, values in (values_by_key or {}).items()] or None


def _is_point_id(memory_id: Any) -> bool:
    """Whether ``memory_id`` is a point id this store writes (a UUID): anything else is no
    memory of any workspace, and is never sent to Qdrant, which refuses it."""
    try:
        uuid.UUID(str(memory_id))
    except ValueError:
        return False
    return True


class DurableMemoryStore:
    """Qdrant-backed L3 durable memory (collection ``durable_memory``).

    Same client/ensure-collection/payload-index pattern as
    ``VectorFieldSharedContext`` — deliberately, so Wave-3 P2-16 can
    consolidate the two collections under one client by renaming, not
    migrating.
    """

    def __init__(self) -> None:
        # PRD-238 S10: an empty QDRANT_URL means durable (L3) memory is OFF —
        # the local edition ships no Qdrant by default. Every public operation
        # then answers with its empty shape instead of dialling a host that
        # does not exist (which logged a traceback per turn). SaaS sets a real
        # URL and is unchanged.
        self._enabled = bool(config.QDRANT_URL)
        self._client = (
            QdrantRestClient(
                url=config.QDRANT_URL,
                api_key=config.QDRANT_API_KEY or None,
                timeout=30,
            )
            if self._enabled
            else None
        )
        self._embedder = EmbeddingManager()
        self._collection = config.DURABLE_MEMORY_COLLECTION
        self._dimension = config.FIELD_EMBEDDING_DIM
        self._bootstrap_done = False
        if not self._enabled:
            logger.info("[Durable] QDRANT_URL is empty — durable memory is off in this edition")

    @property
    def enabled(self) -> bool:
        """True when a Qdrant URL is configured (durable memory is on)."""
        return self._enabled

    def embeddings_ready(self) -> bool:
        """True when this store's embedder has a real provider; False when no key was found and it
        fell back to the degraded stand-in, which refuses to embed, so nothing can be added or found.
        Loads the provider as the first add or search would (a settings and key-store read: call it
        off the event loop). The embedder keeps what it loaded; settings it could not read and a key
        it did not find are looked for again after a wait."""
        from core.llm.embedding_status import provider_ready

        return provider_ready(self._embedder)

    #: What a disabled store answers, per operation shape.
    _DISABLED_ADD = {"success": False, "skipped": True, "error": "durable memory not configured (QDRANT_URL empty)"}

    # ── Bootstrap ───────────────────────────────────────────────

    async def ensure_collection(self) -> None:
        """Idempotent — create the durable collection and its payload indexes
        if missing. Safe to call on every operation."""
        if self._bootstrap_done:
            return
        if not self._enabled:
            raise RuntimeError("durable memory not configured (QDRANT_URL empty)")

        try:
            exists = await self._client.collection_exists(self._collection)
        except Exception:
            logger.error("[Durable] collection_exists check failed", exc_info=True)
            raise

        if not exists:
            await self._client.create_collection(
                collection_name=self._collection,
                vectors_config=VectorParams(
                    size=self._dimension,
                    distance=Distance.COSINE,
                    on_disk=True,
                ),
                hnsw_config=HnswConfigDiff(on_disk=True),
                on_disk_payload=True,
            )
            logger.info("[Durable] Created collection %s", self._collection)

        for field_name, schema in [
            ("namespace", PayloadSchemaType.KEYWORD),
            ("workspace_id", PayloadSchemaType.KEYWORD),
            # PRD-196 S6 (GDPR): the data-subject tag. A keyword payload index so
            # subject-level erasure is one filter-delete (workspace_id AND
            # subject_id), the same shape as the workspace erase.
            ("subject_id", PayloadSchemaType.KEYWORD),
            ("content_hash", PayloadSchemaType.KEYWORD),
            ("created_at", PayloadSchemaType.KEYWORD),
            # PRD-256 P256-FIX-RVW-11: the standing-rules read and the dedupe filter on the owner.
            ("metadata.owner", PayloadSchemaType.KEYWORD),
        ]:
            try:
                await self._client.create_payload_index(
                    collection_name=self._collection,
                    field_name=field_name,
                    field_schema=schema,
                    wait=True,
                )
            except Exception:
                logger.debug("[Durable] payload index %s present", field_name)

        self._bootstrap_done = True

    # ── Filter helpers ──────────────────────────────────────────

    @staticmethod
    def _namespace_filter(user_id: str) -> Filter:
        return Filter(must=[
            FieldCondition(key="namespace", match=MatchValue(value=user_id)),
        ])

    @classmethod
    def _namespaces_filter(cls, user_id: str, also: Tuple[str, ...]) -> Filter:
        """``user_id``'s namespace, or it and ``also``'s in one match (PRD-274 Wave 0). Every
        ``also`` namespace must be of ``user_id``'s workspace (tenant isolation): a ValueError
        otherwise, before any query runs."""
        if not also:
            return cls._namespace_filter(user_id)
        home = workspace_from_namespace(user_id)
        strangers = [ns for ns in also if home is None or workspace_from_namespace(ns) != home]
        if strangers:
            raise ValueError(f"also_namespaces must be of {user_id}'s workspace, not {strangers}")
        return Filter(must=[
            FieldCondition(key="namespace", match=MatchAny(any=[user_id, *also])),
        ])

    @staticmethod
    def _workspace_filter(workspace_id: str) -> Filter:
        return Filter(must=[
            FieldCondition(key="workspace_id", match=MatchValue(value=str(workspace_id))),
        ])

    @staticmethod
    def _subject_filter(workspace_id: str, subject_id: str) -> Filter:
        """PRD-196 S6: workspace_id AND subject_id — fail-closed tenancy, so a
        subject erase can never reach beyond the requesting workspace."""
        return Filter(must=[
            FieldCondition(key="workspace_id", match=MatchValue(value=str(workspace_id))),
            FieldCondition(key="subject_id", match=MatchValue(value=str(subject_id))),
        ])

    @staticmethod
    def _item_from_payload(point_id: Any, payload: Dict, score: Optional[float] = None) -> Dict:
        """Map a point to the memory-item shape L3 consumers already read
        (same keys the mem0 search/get_all results carried)."""
        payload = payload or {}
        return {
            "id": str(point_id),
            "memory": payload.get("content"),
            "score": score,
            "metadata": payload.get("metadata"),
            "created_at": payload.get("created_at"),
            "namespace": payload.get("namespace"),
        }

    # ── Write ───────────────────────────────────────────────────

    @writes_to_its_end_user  # PRD-274 W3: an end user's turn writes to their own namespace
    @labels_what_its_reader_writes  # Wave 4b: a labelled agent's write carries its labels
    @forgets_cached_searches
    async def add(
        self,
        messages: List[Dict[str, str]],
        user_id: str,
        metadata: Optional[Dict] = None,
        workspace_id: Optional[str] = None,
        subject_id: Optional[str] = None,
    ) -> Dict:
        """Store one durable memory under a namespace.

        Messages are joined to a single text (user content verbatim, other
        roles prefixed) — the same normalisation the retired client applied.
        Same-content writes in the same namespace dedup to the existing point.

        PRD-196 S6: ``subject_id`` is an optional namespaced data-subject tag
        (``user:{users.id}`` — the INTERNAL id, never a Clerk string) written to
        the payload so a single human's memories can be filter-deleted for GDPR.
        Untagged writes (heartbeat / playbook / agent-internal) store a null tag
        and are reported as untagged history on a subject erase, never as erased.
        """
        if not self._enabled:
            return dict(self._DISABLED_ADD)
        await self.ensure_collection()

        text_parts = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if content:
                text_parts.append(f"{role}: {content}" if role != "user" else content)
        text = "\n".join(text_parts)
        if not text:
            return {"success": False, "error": "empty content"}

        ws = str(workspace_id) if workspace_id else workspace_from_namespace(user_id)
        content_hash = _content_hash(text, metadata or {})

        deduped = await self._deduped(user_id, content_hash, metadata or {})
        if deduped is not None:
            return deduped

        embedding = await self._embedder.generate_embedding(text)
        point_id = str(uuid.uuid4())
        point = PointStruct(
            id=point_id,
            vector=embedding,
            payload={
                "namespace": user_id,
                "workspace_id": ws,
                "subject_id": subject_id,  # PRD-196 S6 (GDPR data-subject tag)
                "content": text,
                "metadata": metadata or {},
                "created_at": datetime.now(timezone.utc).isoformat(),
                "content_hash": content_hash,
            },
        )
        try:
            await upsert_retrying_a_timeout_once(self._client, self._collection, [point])
        except Exception as exc:
            if not is_timeout(exc):
                raise
            # F103: never silently — the log says what was lost, the caller is told it was not saved.
            logger.warning("memory write lost: %s, %d chars (%r, after one retry)", user_id, len(text), exc)
            return {"success": False, "error": "the memory store did not answer in time, twice"}
        logger.info("[Durable] Stored memory namespace=%s len=%d", user_id, len(text))
        return {"success": True, "id": point_id}

    # ── Read ────────────────────────────────────────────────────

    @reads_its_end_users_memory  # PRD-274 W3: an end user's turn reads theirs with the workspace's
    @for_its_reader  # Wave 4b: nothing labelled for agents the run's reader is not
    @leaves_out_retired  # P256-FIX-N15-9: a rule the owner replaced is never recalled
    async def search(
        self,
        query: str,
        user_id: str,
        limit: int = 5,
        workspace_id: Optional[str] = None,
        also_namespaces: Tuple[str, ...] = (),
    ) -> List[Dict]:
        """Semantic search within a namespace, floor-filtered (PRD-159 S3).

        ``also_namespaces`` widens the one query to more namespaces of the same
        workspace (an agent's chat turn reads the workspace's facts too): one
        embedding, one ranked list.
        """
        if not self._enabled:
            return []
        await self.ensure_collection()

        # PRD-197 S4: memory-seam substrate telemetry — candidates/latency/
        # errors feed the Command Center substrate tile. Fire-and-forget;
        # a raise still propagates to the caller unchanged.
        seam_t0 = time.perf_counter()
        try:
            results = await self._query(query, self._namespaces_filter(user_id, tuple(also_namespaces)), limit)
        except Exception:
            self._record_search(workspace_id, query, seam_t0, None)
            raise
        logger.debug(
            "[Durable] search namespace=%s query=%r → %d results",
            user_id, query[:60], len(results),
        )
        returned = results[:limit]
        self._record_search(workspace_id, query, seam_t0, returned)
        return returned

    async def _query(self, query: str, query_filter: Filter, limit: int) -> List[Dict]:
        """The ranked rows matching ``query_filter``, above the relevance floor."""
        query_embedding = await self._embedder.generate_embedding(query)
        response = await self._client.query_points(
            collection_name=self._collection,
            query=query_embedding,
            query_filter=query_filter,
            limit=max(limit, 1),
        )
        results = [self._item_from_payload(hit.id, hit.payload, score=hit.score) for hit in response.points]
        return filter_by_relevance_floor(results, config.MEMORY_RELEVANCE_FLOOR)

    @staticmethod
    def _record_search(workspace_id: Optional[str], query: str, seam_t0: float,
                       returned: Optional[List[Dict]]) -> None:
        """PRD-197 S4: one search's substrate metric; ``returned`` None records an error."""
        from core.observability.substrate_metrics import (
            SEAM_MEMORY,
            STATUS_EMPTY,
            STATUS_ERROR,
            STATUS_HIT,
            record_substrate_search_nowait,
        )

        latency_ms = (time.perf_counter() - seam_t0) * 1000.0
        if returned is None:
            record_substrate_search_nowait(seam=SEAM_MEMORY, workspace_id=workspace_id, candidates=0,
                                           latency_ms=latency_ms, status=STATUS_ERROR, query=query)
            return
        record_substrate_search_nowait(
            seam=SEAM_MEMORY,
            workspace_id=workspace_id,
            candidates=len(returned),
            latency_ms=latency_ms,
            status=STATUS_HIT if returned else STATUS_EMPTY,
            query=query,
            top_score=float(returned[0].get("score") or 0.0) if returned else 0.0,
        )

    async def get_all(
        self,
        user_id: str,
        limit: int = 100,
        workspace_id: Optional[str] = None,
    ) -> List[Dict]:
        """A namespace's memories, up to ``limit`` (unscored, in the point ids' order, which is no order
        of time: for the latest ones use ``get_newest``)."""
        return await self._scroll(self._namespace_filter(user_id), limit)

    async def get_newest(self, user_id: str, limit: int, also_namespaces: Tuple[str, ...] = (),
                         any_of: Optional[Dict[str, List[str]]] = None,
                         none_of: Optional[Dict[str, List[str]]] = None) -> List[Dict]:
        """The ``limit`` most recent memories of a namespace, and of ``also_namespaces`` with it, newest
        first; ``any_of`` as in ``get_where_any``, ``none_of`` its opposite. Points are scrolled in the order
        of their random ids, so every matching one is read and only the newest are held; what the run's reader
        may not see, and what was retired, is left out before they are counted."""
        if not self._enabled:
            return []
        await self.ensure_collection()
        reader = current_reader()
        flt = Filter(must=self._namespaces_filter(user_id, tuple(also_namespaces)).must, should=_any_of(any_of),
                     must_not=_any_of(none_of))
        newest: List[Dict] = []
        async for points in self._pages(flt):
            rows = (self._item_from_payload(p.id, p.payload) for p in points)
            shown = [row for row in rows if not is_retired(row) and visible_to(row, reader)]
            newest = heapq.nlargest(limit, [*newest, *shown], key=lambda row: str(row.get("created_at") or ""))
        return newest

    async def _pages(self, flt: Filter, page_size: int = SCROLL_PAGE,
                     with_payload: Union[bool, List[str]] = True) -> AsyncIterator[List[Any]]:
        """Every point ``flt`` matches, a page at a time, without vectors."""
        offset: Any = None
        while True:
            points, offset = await self._client.scroll(
                collection_name=self._collection, scroll_filter=flt, limit=page_size, offset=offset,
                with_payload=with_payload, with_vectors=False)
            if points:
                yield points
            if not points or offset is None:
                return

    async def get_one(self, memory_id: str, user_id: str) -> Optional[Dict]:
        """The memory ``memory_id`` when it belongs to the namespace ``user_id``, else None. One
        point read by id, so it is found however many the namespace holds (a scroll's order is
        the point ids', not the newest first). A store that can't be read raises."""
        if not self._enabled or not _is_point_id(memory_id):
            return None
        await self.ensure_collection()
        points = await self._client.retrieve(self._collection, ids=[memory_id], with_payload=True)
        payload = (points[0].payload or {}) if points else {}
        if not points or payload.get("namespace") != user_id:
            return None
        return self._item_from_payload(points[0].id, payload)

    @for_its_reader
    @leaves_out_retired
    async def get_many(self, memory_ids: List[str], namespaces: List[str]) -> List[Dict]:
        """The memories with these ids that are kept in one of ``namespaces``, read by id as ``get_one``
        reads one. A store that can't be read raises."""
        ids = [memory_id for memory_id in memory_ids if _is_point_id(memory_id)]
        if not self._enabled or not ids:
            return []
        await self.ensure_collection()
        points = await self._client.retrieve(self._collection, ids=ids, with_payload=True)
        rows = [self._item_from_payload(point.id, point.payload) for point in points]
        return [row for row in rows if row["namespace"] in namespaces]

    @owned_reads_go_to_its_end_user  # PRD-274 W3: what an end user owns is in their namespace
    async def get_where_any(self, user_id: str, any_of: Dict[str, List[str]], limit: int = 100,
                            where: Optional[Dict[str, str]] = None) -> List[Dict]:
        """PRD-256 FX-015: the namespace's memories whose payload matches at least one of
        ``any_of`` (a payload key, ``metadata.type`` say, to the values it may hold) and every
        ``where`` key exactly (P256-FIX-RVW-11: ``metadata.owner``, so the scan holds one
        person's rows, never the whole workspace's); unscored, scroll order, no embedding call."""
        exact = [FieldCondition(key=key, match=MatchValue(value=value)) for key, value in (where or {}).items()]
        flt = Filter(must=[*self._namespace_filter(user_id).must, *exact], should=_any_of(any_of))
        return await self._scroll(flt, limit)

    @for_its_reader  # Wave 4b: nor listed for them
    @leaves_out_retired  # P256-FIX-N15-9: nor listed (the rules, the Memory page, Auto's browse)
    async def _scroll(self, flt: Filter, limit: int) -> List[Dict]:
        """The memories ``flt`` matches, up to ``limit`` (unscored, scroll order)."""
        if not self._enabled:
            return []
        await self.ensure_collection()

        out: List[Dict] = []
        next_offset: Any = None
        while len(out) < limit:
            points, next_offset = await self._client.scroll(
                collection_name=self._collection,
                scroll_filter=flt,
                limit=min(256, limit - len(out)),
                offset=next_offset,
                with_payload=True,
                with_vectors=False,
            )
            if not points:
                break
            out.extend(self._item_from_payload(p.id, p.payload) for p in points)
            if next_offset is None:
                break
        return out[:limit]

    # ── Delete ──────────────────────────────────────────────────

    @forgets_cached_searches
    async def delete(
        self,
        memory_ids: List[str],
        user_id: str,
        workspace_id: Optional[str] = None,
    ) -> bool:
        """Delete memories by id, only where the point belongs to ``user_id``
        (preserves the namespace-ownership check the old bulk API enforced)."""
        if not self._enabled:
            return False
        await self.ensure_collection()

        points = await self._client.retrieve(self._collection, ids=list(memory_ids))
        owned = [p.id for p in points if (p.payload or {}).get("namespace") == user_id]
        if not owned:
            return False
        await self._client.delete(
            collection_name=self._collection,
            points_selector=owned,
        )
        logger.info("[Durable] Deleted %d memor(ies) namespace=%s", len(owned), user_id)
        return True

    async def delete_if_unmodified(
        self,
        items: List[Tuple[str, str]],
        user_id: str,
        workspace_id: Optional[str] = None,
    ) -> bool:
        """Atomically delete ``(memory_id, created_at)`` points matching both ``namespace == user_id``
        and their observed ``created_at`` timestamp so a concurrently restated memory is preserved."""
        if not self._enabled:
            return False
        await self.ensure_collection()
        by_ts: Dict[str, List[str]] = {}
        for mem_id, created_at in items:
            if mem_id and created_at:
                by_ts.setdefault(str(created_at), []).append(str(mem_id))
        if not by_ts:
            return False
        ws = str(workspace_id) if workspace_id else workspace_from_namespace(user_id)
        for created_at, ids in by_ts.items():
            must: List[Any] = [
                HasIdCondition(has_id=ids),
                FieldCondition(key="namespace", match=MatchValue(value=user_id)),
                FieldCondition(key="created_at", match=MatchValue(value=created_at)),
            ]
            if ws:
                must.append(FieldCondition(key="workspace_id", match=MatchValue(value=ws)))
            await self._client.delete(
                collection_name=self._collection,
                points_selector=FilterSelector(filter=Filter(must=must)),
            )
        logger.info("[Durable] Conditionally deleted %d memor(ies) namespace=%s", len(items), user_id)
        return True

    @forgets_cached_searches
    async def delete_in_workspace(self, memory_id: str, workspace_id: str,
                                  deleter_subject_id: Optional[str] = None) -> str:
        """P256-FIX-N14-4 (F418): delete the memory the Memory page shows by this id, in whichever
        of the workspace's namespaces it was stored (its own, an agent's, the daily log's): the
        point's own namespace must be this workspace's, read from the point, never assumed. A
        private memory with an owner is deleted by that owner alone (``deletable_by``). Returns
        ``DELETED``, ``NOT_FOUND`` (no such point in this workspace) or ``NOT_THEIRS``."""
        if not self._enabled or not _is_point_id(memory_id):
            return NOT_FOUND
        await self.ensure_collection()
        points = await self._client.retrieve(self._collection, ids=[memory_id], with_payload=True)
        payload = (points[0].payload or {}) if points else {}
        if not points or workspace_from_namespace(payload.get("namespace") or "") != str(workspace_id):
            return NOT_FOUND
        if not deletable_by(payload, deleter_subject_id):
            return NOT_THEIRS
        await self._client.delete(collection_name=self._collection, points_selector=[points[0].id])
        logger.info("[Durable] Deleted memory %s namespace=%s", memory_id, payload.get("namespace"))
        return DELETED

    @forgets_cached_searches
    async def retire(self, user_id: str, rows: List[Dict], replaced_by: str) -> List[str]:
        """P256-FIX-N15-9 (F429): mark ``rows`` retired, replaced by the rule ``replaced_by``
        (``modules.memory.retired``): each keeps its metadata and gains when and by what; reads
        leave it out from then on. Only rows of the namespace ``user_id`` are marked; the ids
        marked. Nothing is deleted."""
        if not self._enabled:
            return []
        at = datetime.now(timezone.utc).isoformat()
        marked: List[str] = []
        for row in rows:
            if row.get("namespace") != user_id or not _is_point_id(row.get("id")):
                continue
            await self._client.set_payload(
                collection_name=self._collection,
                payload={"metadata": retired_metadata(row.get("metadata"), replaced_by, at)},
                points=[row["id"]],
            )
            marked.append(str(row["id"]))
        return marked

    # ── GDPR (PRD-181 S3/S4 surface) ────────────────────────────

    @forgets_cached_searches
    async def erase_workspace(self, workspace_id: str) -> int:
        """GDPR erasure — one filter delete over the ``workspace_id`` payload
        index (no namespace enumeration; the whole point of the un-split)."""
        if not self._enabled:
            return 0
        await self.ensure_collection()
        flt = self._workspace_filter(workspace_id)
        count = await self._count_by_filter(flt)
        await self._client.delete(
            collection_name=self._collection,
            points_selector=FilterSelector(filter=flt),
        )
        logger.warning(
            "[Durable] GDPR erased %d durable memor(ies) for workspace %s",
            count, workspace_id,
        )
        return count

    @forgets_cached_searches
    async def erase_subject(self, workspace_id: str, subject_id: str) -> int:
        """GDPR subject-level erasure (PRD-196 S6) — one filter-delete over the
        ``workspace_id`` AND ``subject_id`` payload indexes. Fail-closed: never
        workspace-wide. Returns the number of memories erased (0 if the subject
        has no tagged rows — e.g. only untagged pre-tag history exists)."""
        if not self._enabled:
            return 0
        await self.ensure_collection()
        flt = self._subject_filter(workspace_id, subject_id)
        count = await self._count_by_filter(flt)
        await self._client.delete(
            collection_name=self._collection,
            points_selector=FilterSelector(filter=flt),
        )
        logger.warning(
            "[Durable] GDPR subject-erased %d durable memor(ies) for subject=%s ws=%s",
            count, subject_id, workspace_id,
        )
        return count

    @forgets_cached_searches
    async def prune_older_than(self, user_id: str, cutoff: datetime) -> int:
        """Deletes the memories in one exact namespace made before ``cutoff`` (an end user's retention,
        PRD-274 W3), retired ones too; how many. Read in pages straight from the store, so neither the
        run's reader nor the retired filter leaves an old one out. A memory with no readable
        ``created_at`` is kept."""
        if not self._enabled:
            return 0
        await self.ensure_collection()
        old: List[Any] = []
        async for points in self._pages(self._namespace_filter(user_id), with_payload=["created_at"]):
            old.extend(p.id for p in points if _made_before((p.payload or {}).get("created_at"), cutoff))
        if old:
            await self._client.delete(collection_name=self._collection, points_selector=old)
            logger.info("[Durable] Pruned %d memor(ies) older than %s in namespace=%s", len(old), cutoff, user_id)
        return len(old)

    @forgets_cached_searches
    async def erase_namespace(self, user_id: str) -> int:
        """Delete every memory in one exact namespace (e.g. a deleted
        playbook's ``mem:{ws}:recipe:{id}`` bucket). Same filter-delete shape
        as ``erase_workspace``."""
        if not self._enabled:
            return 0
        await self.ensure_collection()
        flt = self._namespace_filter(user_id)
        count = await self._count_by_filter(flt)
        await self._client.delete(
            collection_name=self._collection,
            points_selector=FilterSelector(filter=flt),
        )
        logger.info("[Durable] Erased %d memor(ies) in namespace=%s", count, user_id)
        return count

    async def scroll_workspace(
        self, workspace_id: str, page_size: int = SCROLL_PAGE,
    ) -> AsyncIterator[List[Tuple[str, Dict]]]:
        """Every durable memory of a workspace, a page of ``(point id, payload)`` at a time, without
        vectors and without a cap (PRD-273's workspace export streams them all). Nothing when
        durable memory is off in this edition."""
        if not self._enabled:
            return
        await self.ensure_collection()
        async for points in self._pages(self._workspace_filter(workspace_id), page_size=page_size):
            yield [(str(p.id), p.payload or {}) for p in points]

    async def _count_by_filter(self, flt: Filter) -> int:
        try:
            res = await self._client.count(
                collection_name=self._collection, count_filter=flt, exact=True,
            )
            return int(getattr(res, "count", 0) or 0)
        except Exception:
            logger.debug("[Durable] count_by_filter failed", exc_info=True)
            return 0

    # ── Health ──────────────────────────────────────────────────

    async def health(self) -> Dict[str, Any]:
        """Real backend health — pings Qdrant, mirrors the field adapter's
        contract so monitoring can tell live-but-empty from down."""
        if not self._enabled:
            return {
                "healthy": False,
                "configured": False,
                "backend": "durable_memory",
                "collection": self._collection,
                "error": "QDRANT_URL empty — durable memory is off in this edition",
            }
        try:
            await self._client.get_collections()
            return {
                "healthy": True,
                "backend": "durable_memory",
                "collection": self._collection,
            }
        except Exception as exc:
            return {
                "healthy": False,
                "backend": "durable_memory",
                "error": f"{type(exc).__name__}: {exc}",
            }

    # ── Internals ───────────────────────────────────────────────

    async def _deduped(self, user_id: str, content_hash: str, metadata: Dict) -> Optional[Dict]:
        """The add's answer when this content is already stored (for an owned write, this
        owner's row, dated now: P256-FIX-RVW-41); None when it is new and must be stored."""
        owner = metadata.get("owner")
        existing = await self._find_by_hash(user_id, content_hash, owner=owner)
        if existing is None:
            return None
        logger.debug("[Durable] Deduplicated add in namespace=%s", user_id)
        if owner:
            await self._restated_now(user_id, existing, metadata)
        return {"success": True, "id": str(existing.id), "deduped": True}

    async def _restated_now(self, user_id: str, existing: Any, metadata: Dict) -> None:
        """P256-FIX-RVW-41: an owner restating their own row dates it now, so the restated
        rule is their newest (it leads the standing rules and beats the rule it replaced).
        P256-FIX-N14-4: a row Auto wrote that the owner now says in their own words becomes
        their standing rule (``stated_by`` is added, never taken off). P256-FIX-N15-9: a row a
        newer rule retired is back when the owner says it again in their own words (another write
        of it leaves it retired). Nothing else changes; a timeout keeps the old row as it was and
        says so in the log."""
        payload: Dict[str, Any] = {"created_at": datetime.now(timezone.utc).isoformat()}
        stored = (getattr(existing, "payload", None) or {}).get("metadata") or {}
        stated = metadata.get(STATED_BY_KEY)
        kept = unretired(stored) if stated else stored  # P256-FIX-N15-9: the owner saying it again brings it back
        if stated and not kept.get(STATED_BY_KEY):
            kept = {**kept, STATED_BY_KEY: stated}
        if kept != stored:
            payload["metadata"] = kept
        try:
            await self._client.set_payload(
                collection_name=self._collection,
                payload=payload,
                points=[existing.id],
            )
        except Exception as exc:
            if not is_timeout(exc):
                raise
            logger.warning("memory restated but not re-dated: %s, point %s (%r)", user_id, existing.id, exc)

    async def _find_by_hash(self, user_id: str, content_hash: str, owner: Optional[str] = None):
        """The namespace's row with this content, and, for an owned write, this owner's
        (P256-FIX-RVW-11: a person restating a fact stored ownerless, or another member's,
        gets a row of their own, never the other row's id; the existing row is left as it is)."""
        if not self._enabled:
            return None
        mine = [FieldCondition(key="metadata.owner", match=MatchValue(value=str(owner)))] if owner else []
        results, _ = await self._client.scroll(
            collection_name=self._collection,
            scroll_filter=Filter(must=[
                FieldCondition(key="namespace", match=MatchValue(value=user_id)),
                FieldCondition(key="content_hash", match=MatchValue(value=content_hash)),
                *mine,
            ]),
            limit=1,
        )
        return results[0] if results else None
