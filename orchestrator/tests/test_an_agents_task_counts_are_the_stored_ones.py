"""An agent's completed and failed task counts are the ones its record keeps, and always add up to its total."""
from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from services.agent_usage_view import performance_of


def _counts(**figures):
    agent = NS(name="Analyst", status="active", performance_metrics=figures, model_usage_stats=None)
    answer = performance_of(7, agent, {})
    return answer["total_tasks"], answer["completed_tasks"], answer["failed_tasks"]


@pytest.mark.parametrize("completed, failed", [(2, 1), (1, 2), (29, 71)])
def test_the_stored_counts_are_shown_as_they_are(completed, failed):
    total = completed + failed
    assert _counts(total_tasks_executed=total, success_count=completed, failure_count=failed,
                   success_rate=completed / total) == (total, completed, failed)


@pytest.mark.parametrize("total, rate, completed", [(10, 0.9, 9), (3, 0.6667, 2), (100, 0.29, 29), (4, 1.0, 4)])
def test_a_record_without_the_two_counts_is_split_with_nothing_lost(total, rate, completed):
    assert _counts(total_tasks_executed=total, success_rate=rate) == (total, completed, total - completed)
