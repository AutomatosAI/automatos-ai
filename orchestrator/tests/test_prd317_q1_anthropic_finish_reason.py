"""PRD-317 Q1 — direct Anthropic keys normalize ``stop_reason == "max_tokens"`` to ``finish_reason == "length"``,
bringing Chat's cut note, the planner's cut error, tool-loop truncation recovery, and agent continuation into
parity with Bedrock and Google."""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from types import SimpleNamespace as NS

import pytest

from consumers.chatbot.service import StreamingChatService
from core.llm import output_budget
from core.llm.clients import anthropic_client
from core.llm.clients.anthropic_client import AnthropicProvider
from modules.coordination import planner
from modules.tools.execution.tool_loop import ToolLoopExecutor
from tests.helpers_anthropic_stream import FakeStream, MESSAGES, provider_on, reply_message, streamed_call, text_of


def _raw_anthropic(stop_reason, *, text="partial output", tool_calls=()):
    blocks = [NS(type="text", text=text)] + [
        NS(type="tool_use", id=tc["id"], name=tc["name"], input=tc["input"]) for tc in tool_calls
    ]
    usage = NS(input_tokens=10, output_tokens=20)
    return NS(content=blocks, usage=usage, model="claude-sonnet-4-5", stop_reason=stop_reason)


@pytest.mark.parametrize("raw_reason, expected", [
    ("max_tokens", "length"),
    ("end_turn", "end_turn"),
    ("tool_use", "tool_use"),
    ("stop_sequence", "stop_sequence"),
    (None, None),
])
def test_anthropic_llm_response_maps_max_tokens_to_length(raw_reason, expected):
    reply = AnthropicProvider._llm_response(_raw_anthropic(raw_reason))
    assert reply.finish_reason == expected


def test_anthropic_sync_async_and_stream_all_report_length_on_max_tokens(monkeypatch):
    from config import config

    monkeypatch.setattr(anthropic_client, "effort_for", lambda _cfg: None)
    monkeypatch.setattr(config, "ANTHROPIC_STREAMING", "all")
    raw = reply_message(text_of("Cut reply"), stop_reason="max_tokens")
    provider = provider_on(stream=FakeStream([text_of("Cut reply")], final=raw), whole=raw)

    sync_reply = provider.generate_response_sync(MESSAGES)
    async_reply = asyncio.run(provider.generate_response(MESSAGES))
    stream_reply, _heard = streamed_call(provider)

    assert sync_reply.finish_reason == "length"
    assert async_reply.finish_reason == "length"
    assert stream_reply.finish_reason == "length"


def test_chat_cut_note_fires_on_anthropic_max_tokens():
    reply = AnthropicProvider._llm_response(_raw_anthropic("max_tokens", text="Cut reply"))
    output_budget.note_cut(reply, purpose="chat", budget=4096, model=reply.model)

    assert output_budget.cut_at(reply) == 4096
    note = output_budget.cut_note_for(reply)
    assert note is not None and "4,096" in note
    assert StreamingChatService._answer_additions(None, reply) == [note]


def test_planner_reports_cut_error_on_anthropic_max_tokens():
    reply = AnthropicProvider._llm_response(_raw_anthropic("max_tokens", text='{"tasks": ['))
    output_budget.note_cut(reply, purpose="planner", budget=8192, model=reply.model)

    err = planner._unreadable_plan_error(reply)
    assert err == planner.PLAN_CUT_ERROR.format(budget=8192)
    assert err != planner.NO_JSON_ERROR


def test_tool_loop_recovers_truncated_tool_call_from_anthropic_max_tokens():
    cut_reply = AnthropicProvider._llm_response(
        _raw_anthropic("max_tokens", text="", tool_calls=[{"id": "t1", "name": "write_file", "input": {"a": 1}}]),
    )
    cut_reply.tool_calls[0]["function"]["arguments"] = '{"path": "a.txt", "content": "unterminated'

    recovered = AnthropicProvider._llm_response(_raw_anthropic("end_turn", text="Recovered response"))
    calls = []

    async def fake_llm(messages, tools=None):
        calls.append(list(messages))
        return recovered

    async def fake_tool(name, args, workspace_id):
        raise AssertionError("tool should not execute during truncation recovery")

    loop = ToolLoopExecutor(llm_callback=fake_llm, tool_callback=fake_tool)
    result = asyncio.run(
        loop._maybe_recover_truncated_args(cut_reply, [{"role": "user", "content": "write a file"}], None)
    )

    assert len(calls) == 1
    assert calls[0][-1]["role"] == "system"
    assert result.content == "Recovered response" and result.finish_reason == "end_turn"


def test_agent_factory_continues_cut_off_anthropic_reply(monkeypatch):
    import modules.agents.factory.agent_factory as af
    import modules.tools.tool_router as tr

    monkeypatch.setattr(af, "get_monitoring_service", lambda: NS(record_agent_execution=lambda **kw: None))
    monkeypatch.setattr(tr, "get_tools_for_agent", lambda **kw: [])

    part1 = AnthropicProvider._llm_response(_raw_anthropic("max_tokens", text="Part 1 "))
    part2 = AnthropicProvider._llm_response(_raw_anthropic("end_turn", text="Part 2"))
    calls = []

    class StubLLM:
        config = NS(model="claude-sonnet-4-5")

        async def generate_response(self, messages, tools=None, **kwargs):
            calls.append(list(messages))
            return part1 if len(calls) == 1 else part2

    factory = af.AgentFactory.__new__(af.AgentFactory)
    factory.db_session = None
    factory.active_agents = {}
    factory.logger = logging.getLogger("test.q1")
    runtime = af.AgentRuntime(
        agent_id=101,
        metadata=af.AgentMetadata(name="Continuation Agent", agent_type="worker"),
        llm_manager=StubLLM(),
        lifecycle_state=af.AgentLifecycle.ACTIVE,
        created_at=datetime.now(timezone.utc),
        tools=[],
        tool_executor=None,
        workspace_id="11111111-1111-1111-1111-111111111111",
    )
    factory.active_agents[runtime.agent_id] = runtime

    result = asyncio.run(
        factory.execute_with_prompt(
            agent=runtime.agent_id,
            prompt="Write a long report.",
            system_prompt="You are a test agent.",
            use_memory=False,
            max_retries=1,
        )
    )

    assert result["status"] == "success"
    assert len(calls) == 2
    assert any("Continue" in str(m.get("content", "")) for m in calls[1])
    assert "Part 1" in result["result"] and "Part 2" in result["result"]
