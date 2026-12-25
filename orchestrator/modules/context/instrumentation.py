"""Instrumentation wrapper for SharedContextPort A/B experiments.

Each context (a mission's field) has running counts, never a list of what was written or asked:
the wrapper lives as long as its process, so anything kept per event would grow for ever. The
counts are this process's own, and only the most recently used contexts keep theirs.
"""

from __future__ import annotations

import logging
import time
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Optional

from core.ports.context import SharedContextPort

logger = logging.getLogger(__name__)

# How many contexts keep their counts in one process; the least recently used goes first.
MAX_CONTEXTS_COUNTED = 1000

INJECT = "inject"
QUERY = "query"


def _one_more(by_agent: Mapping[int, int], agent_id: int) -> dict[int, int]:
    """``by_agent`` with one more for ``agent_id`` (a new dict)."""
    return {**by_agent, agent_id: by_agent.get(agent_id, 0) + 1}


@dataclass(frozen=True)
class ExperimentMetrics:
    """The running counts of one context/mission run. Immutable: ``counting`` answers the next one."""

    context_id: str
    backend: str  # "vector_field" or "redis"
    event_count: int = 0
    total_injections: int = 0
    total_queries: int = 0
    query_latency_ms: float = 0.0  # summed over the queries
    query_results: int = 0  # summed over the queries
    injections_by_agent: Mapping[int, int] = field(default_factory=dict)
    queries_by_agent: Mapping[int, int] = field(default_factory=dict)

    def counting(self, operation: str, agent_id: int, latency_ms: float, results: int = 0) -> "ExperimentMetrics":
        """These counts with one more ``operation`` by ``agent_id``. An operation that is neither an
        inject nor a query (create, trace, destroy) counts as an event only."""
        counted = replace(self, event_count=self.event_count + 1)
        if operation == INJECT:
            return replace(counted, total_injections=self.total_injections + 1,
                           injections_by_agent=_one_more(self.injections_by_agent, agent_id))
        if operation == QUERY:
            return replace(counted, total_queries=self.total_queries + 1,
                           query_latency_ms=self.query_latency_ms + latency_ms,
                           query_results=self.query_results + results,
                           queries_by_agent=_one_more(self.queries_by_agent, agent_id))
        return counted

    @property
    def avg_query_latency_ms(self) -> float:
        return self.query_latency_ms / self.total_queries if self.total_queries else 0.0

    @property
    def avg_results_per_query(self) -> float:
        return self.query_results / self.total_queries if self.total_queries else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "context_id": self.context_id,
            "backend": self.backend,
            "total_injections": self.total_injections,
            "total_queries": self.total_queries,
            "avg_query_latency_ms": round(self.avg_query_latency_ms, 2),
            "avg_results_per_query": round(self.avg_results_per_query, 2),
            "injections_by_agent": dict(self.injections_by_agent),
            "queries_by_agent": dict(self.queries_by_agent),
            "event_count": self.event_count,
        }


class InstrumentedSharedContext(SharedContextPort):
    """Decorator that wraps any SharedContextPort and captures metrics."""

    def __init__(self, inner: SharedContextPort, backend_name: str) -> None:
        self._inner = inner
        self._backend_name = backend_name
        self._metrics: "OrderedDict[str, ExperimentMetrics]" = OrderedDict()

    def _record(self, operation: str, context_id: str, agent_id: int, started: float, results: int = 0) -> None:
        """Count one ``operation`` that began at ``started`` (``time.monotonic``)."""
        latency_ms = (time.monotonic() - started) * 1000
        before = self._metrics.get(context_id) or ExperimentMetrics(context_id=context_id, backend=self._backend_name)
        self._metrics[context_id] = before.counting(operation, agent_id, latency_ms, results)
        self._metrics.move_to_end(context_id)
        while len(self._metrics) > MAX_CONTEXTS_COUNTED:
            self._metrics.popitem(last=False)
        logger.debug(
            "instrumentation %s context=%s agent=%d latency=%.1fms",
            operation, context_id, agent_id, latency_ms,
        )

    async def create_context(
        self,
        team_agent_ids: list[int],
        initial_data: Optional[dict[str, Any]] = None,
        provenance: Optional[dict[str, Any]] = None,
    ) -> str:
        start = time.monotonic()
        context_id = await self._inner.create_context(team_agent_ids, initial_data, provenance)
        self._record("create", context_id, 0, start)
        return context_id

    async def inject(
        self,
        context_id: str,
        key: str,
        value: str,
        agent_id: int,
        strength: float = 1.0,
        provenance: Optional[dict[str, Any]] = None,
    ) -> None:
        start = time.monotonic()
        await self._inner.inject(context_id, key, value, agent_id, strength, provenance)
        self._record(INJECT, context_id, agent_id, start)

    async def query(
        self,
        context_id: str,
        query: str,
        agent_id: int,
        top_k: int = 10,
        record_access: bool = True,
        workspace_id: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        start = time.monotonic()
        kwargs: dict[str, Any] = {"record_access": record_access}
        if workspace_id is not None:
            kwargs["workspace_id"] = workspace_id
        results = await self._inner.query(
            context_id, query, agent_id, top_k, **kwargs,
        )
        # PRD-178 S2: distinguish a read-only trace from a live query in
        # telemetry (a trace neither reinforces nor should skew query KPIs).
        self._record(QUERY if record_access else "trace", context_id, agent_id, start, len(results))
        return results

    async def context_exists(self, context_id: str) -> bool:
        """Pass through to inner adapter's existence check (no metric)."""
        if hasattr(self._inner, "context_exists"):
            return await self._inner.context_exists(context_id)
        return True  # Backends without exists check assume valid

    async def destroy_context(self, context_id: str) -> None:
        start = time.monotonic()
        await self._inner.destroy_context(context_id)
        self._record("destroy", context_id, 0, start)

    def get_metrics(self, context_id: str) -> Optional[ExperimentMetrics]:
        return self._metrics.get(context_id)

    def get_all_metrics(self) -> dict[str, ExperimentMetrics]:
        return dict(self._metrics)
