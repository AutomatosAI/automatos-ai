"""PRD-307 Wave 1 (§10.3 item 6): a limit that stops the retry of a failed chat call is what the person reads.

A model call that fails inside the tool loop is asked once more with a shorter prompt. When the spending limit refuses
that second call, the reply is the limit's sentence and code, not the model's earlier error. The real tool loop, with
the model scripted. No database.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from consumers.chatbot.turn_errors import TurnFailed
from services.budgets.errors import BUDGET_EXCEEDED_CODE, BudgetExceededError
from tests.test_prd256_fix_one_answer_on_screen import TOOLS, WS, _call, _chat_budgets, _service  # noqa: F401

SENTENCE = "This workspace reached its daily spending limit of $5.00. It resets at midnight UTC."
MODEL_ERROR = "the prompt is too long"


def _reply_after(monkeypatch, *outcomes):
    """What the failed turn says when its first answer asks for a tool and the calls after it end as ``outcomes``."""
    import consumers.chatbot.service as chat

    monkeypatch.setattr(chat, "guard_the_retry", AsyncMock(side_effect=lambda messages, tools, *_a, **_k: (
        messages, True, tools)))
    service = _service(True)
    service._agent_display_name = lambda _agent_id: "Auto"
    model = NS(generate_response=AsyncMock(side_effect=outcomes), config=NS(model="gpt-4o"))
    runtime = NS(llm_manager=model, agent_id=1, workspace_id=WS, metadata=NS(name="Auto"))
    first = NS(content="", tool_calls=[_call("platform_get_mission")], finish_reason="tool_calls", usage=None,
               reasoning=None, streamed=False, model="gpt-4o")

    async def turn():
        said = None
        with pytest.raises(TurnFailed):  # a turn that did not answer is a failed one, never a reply
            async for chunk in service._stream_tool_loop(first, [{"role": "user", "content": "How is mission 41?"}],
                                                         runtime, {}, TOOLS, streamed_rounds=[], reasoning_log=[]):
                if isinstance(chunk, dict) and chunk.get("_final_response"):
                    said = chunk["_final_response"].content
        return said

    return asyncio.run(turn()), model.generate_response.await_count


def test_a_stop_during_the_retry_is_said_and_not_the_error_before_it(monkeypatch):
    said, calls = _reply_after(monkeypatch, RuntimeError(MODEL_ERROR), BudgetExceededError(SENTENCE))
    assert (str(said), said.code, calls) == (SENTENCE, BUDGET_EXCEEDED_CODE, 2)


def test_another_failure_of_the_retry_still_says_the_first_error(monkeypatch):
    said, calls = _reply_after(monkeypatch, RuntimeError(MODEL_ERROR), RuntimeError("and again"))
    assert MODEL_ERROR in said and calls == 2
