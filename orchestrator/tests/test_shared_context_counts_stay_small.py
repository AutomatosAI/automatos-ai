"""The counts a mission's shared context keeps: the same numbers, and a size that does not grow.

The wrapper around the shared context lives as long as its process. It kept one record for every
write and every query of every mission, and every mission it had ever seen.
"""
from __future__ import annotations

import asyncio
import dataclasses

import pytest

from modules.context import instrumentation
from modules.context.instrumentation import ExperimentMetrics, InstrumentedSharedContext


class _Inner:
    """A shared context whose every query finds two entries."""

    def __init__(self) -> None:
        self._made = 0

    async def create_context(self, team_agent_ids, initial_data=None, provenance=None):
        self._made += 1
        return f"ctx-{self._made}"

    async def inject(self, *_args, **_kwargs):
        return None

    async def query(self, *_args, **_kwargs):
        return [{"value": "a"}, {"value": "b"}]

    async def destroy_context(self, _context_id):
        return None


async def _a_mission(shared, writes=3):
    context_id = await shared.create_context([1, 2])
    for n in range(writes):
        await shared.inject(context_id, f"k{n}", "v", agent_id=1)
    await shared.query(context_id, "what is known", agent_id=2)
    await shared.query(context_id, "a panel looks", agent_id=0, record_access=False)
    return context_id


def test_the_counts_are_the_ones_the_mission_page_reads():
    shared = InstrumentedSharedContext(_Inner(), "vector_field")
    context_id = asyncio.run(_a_mission(shared))

    counts = shared.get_metrics(context_id).to_dict()
    latency = counts.pop("avg_query_latency_ms")
    assert latency >= 0
    assert counts == {
        "context_id": context_id, "backend": "vector_field",
        "total_injections": 3, "total_queries": 1, "avg_results_per_query": 2.0,
        "injections_by_agent": {1: 3}, "queries_by_agent": {2: 1},
        "event_count": 6,  # create, three writes, the query, and the look that is not counted as one
    }


def test_a_mission_of_many_writes_keeps_no_more_than_one_of_a_few():
    shared = InstrumentedSharedContext(_Inner(), "vector_field")

    def kept(writes):
        metrics = shared.get_metrics(asyncio.run(_a_mission(shared, writes)))
        values = [getattr(metrics, field.name) for field in dataclasses.fields(metrics)]
        return sum(len(value) for value in values if hasattr(value, "__len__") and not isinstance(value, str))

    assert kept(200) == kept(2)


def test_only_the_most_recent_contexts_keep_their_counts(monkeypatch):
    monkeypatch.setattr(instrumentation, "MAX_CONTEXTS_COUNTED", 2)
    shared = InstrumentedSharedContext(_Inner(), "redis")

    async def missions():
        first = await shared.create_context([1])
        second = await shared.create_context([1])
        await shared.inject(first, "k", "v", agent_id=1)  # the first is used again, so the second is the oldest
        third = await shared.create_context([1])
        return first, second, third

    first, second, third = asyncio.run(missions())
    assert set(shared.get_all_metrics()) == {first, third}
    assert shared.get_metrics(second) is None


def test_counting_answers_new_counts_and_changes_none():
    before = ExperimentMetrics(context_id="c", backend="redis")
    after = before.counting(instrumentation.INJECT, 4, 1.0)
    assert (before.total_injections, dict(before.injections_by_agent)) == (0, {})
    assert (after.total_injections, dict(after.injections_by_agent)) == (1, {4: 1})
    with pytest.raises(dataclasses.FrozenInstanceError):
        after.total_injections = 9
