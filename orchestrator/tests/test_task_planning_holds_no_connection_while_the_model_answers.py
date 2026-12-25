"""Planning a ticket ends its read transaction before it asks the model.

``POST /api/v1/tasks/plan`` and ``/plan/refine`` read on the request's session (who is calling, what the workspace
knows), then wait on the model. The transaction ends in between, off the event loop, so no database connection is
held for the length of the answer.
"""
from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from api import board_tasks


@pytest.mark.parametrize("route, reads", [("plan_task", ["knowledge"]), ("refine_task", [])])
def test_the_transaction_ends_before_the_model_is_asked(monkeypatch, route, reads):
    steps, threads = [], []

    class _Model:
        def __init__(self, **_kwargs):
            pass

        async def generate_response(self, messages):
            steps.append("model")
            return NS(content='{"questions": [], "title": "Count the stock"}')

    async def knowledge(_db, _workspace_id, _goal):
        steps.append("knowledge")
        return ""

    def rollback():
        steps.append("transaction ended")
        threads.append(threading.get_ident())

    monkeypatch.setattr("core.llm.manager.LLMManager", _Model)
    monkeypatch.setattr(board_tasks, "live_prompt", lambda _slug: NS(text="Plan the ticket."))
    monkeypatch.setattr(board_tasks, "_board_planning_context", knowledge)
    request = NS(json=AsyncMock(return_value={"raw_prompt": "Count the stock", "answers": []}))

    asyncio.run(getattr(board_tasks, route)(request=request, ctx=NS(workspace_id=uuid4()), db=NS(rollback=rollback)))

    assert steps == [*reads, "transaction ended", "model"]
    assert threading.get_ident() not in threads
