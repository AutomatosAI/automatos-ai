"""A Mission's cost read-out (``GET /api/missions/{id}/cost``, ``platform_get_mission`` with ``include_cost``)
totals its tokens as the Mission page does.

The page reads the ``llm_usage`` ledger when it holds more than the counters (night 1: a counter read 0 while the
ledger held 1.26M tokens); the cost read-out summed the steps' counters alone, so the two showed different
numbers for one Mission. ``services.mission_cost.mission_cost`` now takes the ledger's total, and prices it, when
the ledger holds more; each step's row still gives its own counter.
"""
from __future__ import annotations

from types import SimpleNamespace as NS
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

LEDGER = 1_260_000


def _db(step_tokens, ledger):
    db = MagicMock()
    steps = [NS(id=f"step-{n}", title=f"Step {n}", tokens_used=tokens) for n, tokens in enumerate(step_tokens)]
    db.query.return_value.filter.return_value.order_by.return_value.all.return_value = steps
    if isinstance(ledger, Exception):
        db.execute.side_effect = ledger
    else:
        db.execute.return_value.scalar.return_value = ledger
    return db


@pytest.mark.parametrize("step_tokens, ledger, total", [
    ((0, 0), LEDGER, LEDGER),                                  # before: 0, while the page read 1,260,000
    ((120, 30), 5, 150),                                       # a ledger behind the counters keeps them
    ((120, 30), RuntimeError("ledger unreachable"), 150),      # a ledger that cannot be read keeps them
])
def test_the_total_is_the_ledgers_when_it_holds_more(step_tokens, ledger, total):
    from modules.policy import pricing
    from services.mission_cost import mission_cost

    cost = mission_cost(_db(step_tokens, ledger), NS(id=uuid4()))

    assert cost["total_tokens"] == total
    assert cost["estimated_cost"] == pricing.price_total_tokens_usd(None, None, total)
    assert [task["tokens_used"] for task in cost["tasks"]] == list(step_tokens)
