"""Shared stand-ins for the PRD-289 Wave 3 room-field tests (``test_prd289_w3_*``).

The field's real adapter (``VectorFieldSharedContext``) and the rooms' store over it (``RoomField``) run as
they do in production; two things stand in:

* **Qdrant** (``FakeQdrant``): the field collection kept in a dict, answering the client calls the adapter
  makes. Unlike the earlier fakes it applies each filter (``must``, ``should``, ``must_not``; ``MatchValue``
  and ``MatchAny``) as Qdrant does, so a read that would reach a room's entry in production reaches it here
  too. It records every call, and ``fail`` makes the named calls raise (an unreachable store).
* **the embedder** (``WordsEmbedder``): a vector per word, so entries sharing words with the query score.

The adapter is built without its constructor (which dials Qdrant), as ``test_prd273_w1_memory_scroll.py``
builds it, with the scoring settings ``config`` gives it.
"""
from __future__ import annotations

import hashlib
import math
from types import SimpleNamespace as NS
from typing import Any, Dict, Iterable, List, Optional

from config import config
from core.qdrant import FilterSelector, MatchAny
from modules.context.adapters.room_field import RoomField
from modules.context.adapters.vector_field import VectorFieldSharedContext

DIMENSION = 32


class StoreDown(RuntimeError):
    """What the fake answers for a call named in ``fail``: the store did not answer."""


def _condition_holds(condition: Any, payload: Dict[str, Any]) -> bool:
    value = payload.get(condition.key)
    if isinstance(condition.match, MatchAny):
        return value in list(condition.match.any)
    return value == condition.match.value


def matches(flt: Any, payload: Optional[Dict[str, Any]]) -> bool:
    """Whether ``payload`` passes ``flt``, as Qdrant reads a filter (no filter: every point)."""
    if flt is None:
        return True
    payload = payload or {}
    if flt.must is not None and not all(_condition_holds(c, payload) for c in flt.must):
        return False
    if flt.should and not any(_condition_holds(c, payload) for c in flt.should):
        return False
    return not (flt.must_not and any(_condition_holds(c, payload) for c in flt.must_not))


def _cosine(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    size = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / size if size else 0.0


class FakeQdrant:
    """The field collection in memory, filters applied; every call recorded as ``(name, details)``."""

    def __init__(self, fail: Iterable[str] = ()) -> None:
        self.points: Dict[str, NS] = {}
        self.calls: List[tuple] = []
        self.fail = set(fail)

    def _called(self, name: str, **details: Any) -> None:
        self.calls.append((name, details))
        if name in self.fail:
            raise StoreDown(name)

    def _matching(self, flt: Any) -> List[NS]:
        return [point for point in self.points.values() if matches(flt, point.payload)]

    def _selected(self, selector: Any) -> List[NS]:
        if isinstance(selector, FilterSelector):
            return self._matching(selector.filter)
        if isinstance(selector, (list, tuple)):
            return [self.points[str(i)] for i in selector if str(i) in self.points]
        return self._matching(selector)

    async def collection_exists(self, collection_name: str) -> bool:
        self._called("collection_exists", collection=collection_name)
        return True

    async def create_payload_index(self, collection_name: str, field_name: str, field_schema: Any,
                                   wait: bool = True) -> None:
        self._called("create_payload_index", collection=collection_name, field=field_name)

    async def upsert(self, collection_name: str, points: List[Any], wait: bool = True) -> None:
        self._called("upsert", collection=collection_name, payloads=[dict(p.payload or {}) for p in points])
        for point in points:
            self.points[str(point.id)] = NS(id=str(point.id), vector=list(point.vector), payload=dict(point.payload))

    async def scroll(self, collection_name: str, scroll_filter: Any = None, limit: int = 10, offset: Any = None,
                     with_payload: Any = True, with_vectors: bool = False):
        self._called("scroll", collection=collection_name, filter=scroll_filter)
        found = self._matching(scroll_filter)
        start = int(offset or 0)
        page = found[start:start + limit]
        following = start + limit if start + limit < len(found) else None
        return [NS(id=p.id, payload=dict(p.payload) if with_payload else None) for p in page], following

    async def count(self, collection_name: str, count_filter: Any = None, exact: bool = True) -> NS:
        self._called("count", collection=collection_name, filter=count_filter)
        return NS(count=len(self._matching(count_filter)))

    async def delete(self, collection_name: str, points_selector: Any, wait: bool = True) -> None:
        self._called("delete", collection=collection_name, selector=points_selector)
        for point in self._selected(points_selector):
            self.points.pop(point.id, None)

    async def set_payload(self, collection_name: str, payload: Dict[str, Any], points: Any, wait: bool = True) -> None:
        self._called("set_payload", collection=collection_name, payload=dict(payload))
        for point in self._selected(points):
            point.payload = {**point.payload, **payload}

    async def retrieve(self, collection_name: str, ids: List[Any], with_payload: Any = True,
                       with_vectors: bool = False) -> List[NS]:
        self._called("retrieve", collection=collection_name, ids=list(ids))
        return [NS(id=p.id, payload=dict(p.payload)) for p in self._selected(list(ids))]

    async def query_points(self, collection_name: str, query: List[float], query_filter: Any = None,
                           limit: int = 10, with_payload: Any = True) -> NS:
        self._called("query_points", collection=collection_name, filter=query_filter)
        hits = sorted(((_cosine(query, p.vector), p) for p in self._matching(query_filter)),
                      key=lambda pair: pair[0], reverse=True)[:limit]
        return NS(points=[NS(id=p.id, score=score, payload=dict(p.payload)) for score, p in hits])

    async def aclose(self) -> None:
        self._called("aclose")

    def named(self, name: str) -> List[Dict[str, Any]]:
        """The details of every call of ``name``."""
        return [details for called, details in self.calls if called == name]

    def payloads(self) -> List[Dict[str, Any]]:
        return [dict(point.payload) for point in self.points.values()]


class WordsEmbedder:
    """A vector per word: texts sharing words are near each other."""

    def __init__(self) -> None:
        self.texts: List[str] = []

    async def generate_embedding(self, text: str) -> List[float]:
        self.texts.append(text)
        vector = [0.0] * DIMENSION
        for word in text.lower().replace(":", " ").split():
            vector[int(hashlib.sha256(word.encode()).hexdigest(), 16) % DIMENSION] += 1.0
        return vector


def adapter(client: Optional[FakeQdrant] = None) -> VectorFieldSharedContext:
    """The field's real adapter over the fake Qdrant and embedder."""
    store = object.__new__(VectorFieldSharedContext)
    store._client = client if client is not None else FakeQdrant()
    store._embedder = WordsEmbedder()
    store._decay_rate = config.FIELD_DECAY_RATE
    store._reinforce_bonus = config.FIELD_REINFORCE_BONUS
    store._reinforce_cap = config.FIELD_REINFORCE_CAP
    store._archival_threshold = config.FIELD_ARCHIVAL_THRESHOLD
    store._boundary_permeability = config.FIELD_BOUNDARY_PERMEABILITY
    store._dimension = DIMENSION
    store._half_life_access_scale = config.FIELD_HALF_LIFE_ACCESS_SCALE
    store._bootstrap_done = True
    return store


def rooms(inner: VectorFieldSharedContext) -> RoomField:
    """The rooms' fields over ``inner``."""
    return RoomField(inner)


class PutRecorded:
    """The rooms' store, its ``put`` recorded as ``"put"`` in ``events`` (the order a write's steps ran in), and
    raising ``failure`` instead of putting when one is given (a store that fails, or a turn cancelled, inside
    the put)."""

    def __init__(self, store: RoomField, events: List[str], failure: Optional[BaseException] = None) -> None:
        self.store, self.events, self.failure = store, events, failure

    async def ready(self, entry: Any) -> Any:
        return await self.store.ready(entry)

    async def put(self, ready: Any) -> None:
        self.events.append("put")
        if self.failure is not None:
            raise self.failure
        await self.store.put(ready)


def quiet_telemetry(monkeypatch: Any) -> None:
    """The Mission field's search telemetry made a no-op (it writes to the database)."""
    from core.observability import substrate_metrics

    monkeypatch.setattr(substrate_metrics, "record_substrate_search_nowait", lambda **kwargs: None)


__all__ = ["DIMENSION", "FakeQdrant", "PutRecorded", "StoreDown", "WordsEmbedder", "adapter", "matches", "quiet_telemetry", "rooms"]
