"""An agent's figures count every model call of a turn, not the first alone.

A turn that runs tools asks the model once per round; the later rounds carry the tools' results. The agent's record
took the first reply's tokens only. The real tool loop with a scripted model. No database.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS

from consumers.chatbot.turn_tokens import counts_the_tokens, starts_the_count, turn_tokens, usage_tokens
from tests.test_prd256_fix_one_answer_on_screen import ANSWER, TOOLS, WS, _call, _chat_budgets, _service  # noqa: F401


def _reply(content="", calls=None, **usage):
    return NS(content=content, tool_calls=calls, reasoning=None, streamed=False, usage=usage or None,
              finish_reason="tool_calls" if calls else "stop")


class _Model:
    def __init__(self, *replies):
        self.replies = list(replies)

    async def generate_response(self, messages, tools=None, on_delta=None):
        return self.replies.pop(0)


async def _drain(frames):
    return [frame async for frame in frames]


def test_a_turn_with_tools_counts_the_first_reply_and_every_round():
    first = _reply(calls=[_call("platform_get_mission")], total_tokens=100)
    model = _Model(first, _reply(ANSWER, total_tokens=900))
    runtime = NS(llm_manager=model, agent_id=322, workspace_id=WS, metadata=NS(name="Auto"))
    messages = [{"role": "user", "content": "Approve the mission for me."}]

    async def scenario():
        svc = _service(True)
        starts_the_count(svc)
        await _drain(svc._stream_llm_call(model, messages, TOOLS))
        await _drain(svc._stream_tool_loop(first, messages, runtime, {}, TOOLS, prefetched=[]))
        return turn_tokens(svc, first)

    assert asyncio.run(scenario()) == 1000


def test_a_new_turn_starts_from_nothing():
    chat = NS()
    counts_the_tokens(chat, _reply(total_tokens=50))
    starts_the_count(chat)
    counts_the_tokens(chat, _reply(prompt_tokens=30, completion_tokens=12))
    assert turn_tokens(chat, None) == 42


def test_a_reply_without_usage_counts_nothing_and_is_handed_back():
    chat, reply = NS(), _reply("hello")
    assert counts_the_tokens(chat, reply) is reply
    assert turn_tokens(chat, reply) is None


def test_the_sums_a_provider_may_report():
    assert usage_tokens(_reply(total_tokens=7, prompt_tokens=100)) == 7
    assert usage_tokens(_reply(input_tokens=3, output_tokens=4)) == 7
    assert usage_tokens(_reply(total_tokens=True)) is None
