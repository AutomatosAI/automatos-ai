"""PRD-285 US-104 (§5.5 rule 3, B10, D-5): a request that cannot fit is never sent; tools left out are said.

The context guard dropped the tools when they alone took more than 60% of the window, said so only in
a log line, and sent a request it never measured. On your own server with a window under 128,000
(``request_fit.checks_the_fit``) it now leaves out first any tools that alone pass the fit limit, and
measures the request after compaction against the window less the call's output budget and the margin
(``core.llm.request_fit``):

- the tools do not fit beside the messages: they are left out. A chat reply carries on and ends with a
  line naming the model, how many tokens the tools take and how many the model reads; a run is stopped
  before it starts (D-5) and its board ticket closes failed with a sentence carrying both numbers;
- the messages do not fit even without the tools: the request is stopped before any model call, with a
  sentence naming the model, what the request needs and what the model reads.

A window of 128,000 or more, and another provider's window of any size, is guarded exactly as before
(pinned here). A model on your own server
whose row says it cannot use tools is sent none, with no notice and no stop (§5.7); a row of any other
provider that says the same still gets its tools.

The catalogue is an in-memory SQLite database (``helpers_prd285_w1_own_server``); a model server is an
httpx mock transport behind the real SDK; runs go through the real ``execute_with_prompt``. No network.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import logging
from datetime import datetime, timezone
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import httpx
import openai
import pytest

import api.board_tasks as bt
import core.database.database as database
from config import config
from consumers.chatbot.service import StreamingChatService
from consumers.chatbot.turn_errors import TurnFailed
from core import context_guard as cg
from core.llm import own_server_models as own
from core.llm import tool_use
from core.llm.clients import openai_compatible_client as oc
from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.manager import LLMManager
from core.llm.model_size import call_output_budget, route_of
from core.llm.providers import NO_KEY_PLACEHOLDER
from core.llm.request_fit import (
    CANNOT_FIT_SENTENCE,
    RUN_STOPPED_SENTENCE,
    TOOLS_LEFT_OUT_NOTICE,
    RequestDoesNotFit,
    fit_limit,
)
from core.models.core import LLMModel
from tests.helpers_prd285_w1_own_server import (
    INSTALL_ADDRESS,
    add_install_model,
    add_priced_model,
    forget_every_check,
    keys_read_as_stored,
    sqlite_sessions,
)

MODEL = "qwen3-32b"
SMALL = 32_767
WORKSPACE = "11111111-1111-1111-1111-111111111111"
CHAT = [{"role": "system", "content": "You are Auto."}, {"role": "user", "content": "What is on the board today?"}]
COMPLETION = {
    "id": "c-1", "object": "chat.completion", "created": 0, "model": MODEL,
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


def _tools(words: int) -> list:
    return [{"type": "function", "function": {"name": "lookup", "description": "look " * words,
                                               "parameters": {"type": "object", "properties": {}}}}]


SMALL_TOOLS = _tools(10)
BIG_TOOLS = _tools(30_000)  # about 30,000 tokens: more than a 32,767 model has room for beside a chat


@pytest.fixture
def sessions(monkeypatch):
    """The install's own server, its catalogue in SQLite, the margin at its default, no kept windows."""
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "CONTEXT_FIT_MARGIN", 0.05)
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", INSTALL_ADDRESS)
    monkeypatch.setattr(config, "OWN_MODEL_API_KEY", None)
    monkeypatch.setattr(config, "LLM_FAILOVER_MODEL", "")
    keys_read_as_stored(monkeypatch)
    forget_every_check(monkeypatch)
    monkeypatch.setattr(cg, "_context_windows", type(cg._context_windows)())
    factory = sqlite_sessions()
    monkeypatch.setattr(own, "_open_session", factory)
    monkeypatch.setattr(database, "SessionLocal", factory)
    return factory


@pytest.fixture
def db(sessions):
    session = sessions()
    yield session
    session.close()


@pytest.fixture
def no_summary(monkeypatch):
    """Compaction's summary, recorded: a stop must come before any model call, this one included."""
    asked = []

    async def _summary(_self, text, _manager):
        asked.append(text)
        return "earlier turns, summarised"

    monkeypatch.setattr(cg.ContextGuard, "_summarize", _summary)
    return asked


def _manager(provider=LLMProvider.OWN_SERVER, model=MODEL, max_tokens=4_096) -> LLMManager:
    return LLMManager(config=LLMConfig(provider=provider, model=model, api_key=NO_KEY_PLACEHOLDER,
                                       max_tokens=max_tokens))


def _limit(manager, window=SMALL) -> int:
    return fit_limit(window, call_output_budget(manager))


def _one_message(words: int) -> list:
    return [{"role": "user", "content": "word " * words}]


def _tools_off(db, provider="own_server"):
    row = db.query(LLMModel).filter(LLMModel.model_id == MODEL, LLMModel.serving_provider == provider).one()
    row.supports_functions = False
    db.commit()


def _guard(messages, manager, db, tools):
    guard = cg.ContextGuard()
    result = asyncio.run(guard.check_and_compact(messages=messages, model_name=manager.config.model,
                                                 llm_manager=manager, db_session=db, tools=tools))
    return guard, result


def _notice(tools: int, model: str = MODEL, window: int = SMALL) -> str:
    return TOOLS_LEFT_OUT_NOTICE.format(tools=tools, model=model, window=window)


# ── a chat reply written without its tools says so ─────────────────────────


def _chat_service(db) -> StreamingChatService:
    service = StreamingChatService.__new__(StreamingChatService)
    service.db, service.workspace_id = db, None
    return service


def _final_round(text="Here is the board."):
    return NS(content=text, tool_calls=None, finish_reason="stop", usage=None, streamed=True, reasoning=None,
              model=MODEL)


def _chat_turn(db, manager, tools, *, also=None):
    """One chat turn's guard, then the additions its reply ends with, in the same turn."""
    service = _chat_service(db)
    runtime = NS(llm_manager=manager, agent_id=7)

    async def turn():
        messages, kept = await service._guard_context([dict(m) for m in CHAT], runtime, tools)
        extra = await also(service, messages, kept, runtime) if also else None
        return kept, StreamingChatService._answer_additions(None, _final_round()), extra

    return asyncio.run(turn())


def test_a_chat_reply_written_without_its_tools_says_so_with_both_numbers(db):
    add_install_model(db, MODEL, window=SMALL)
    manager = _manager()
    tool_tokens = cg.count_tool_tokens(BIG_TOOLS)
    assert cg.count_message_tokens(CHAT) <= _limit(manager) < cg.count_message_tokens(CHAT) + tool_tokens

    kept, additions, _extra = _chat_turn(db, manager, BIG_TOOLS)

    assert kept is None
    assert additions[-1] == f"\n\n{_notice(tool_tokens)}"
    assert f"{tool_tokens:,} tokens" in additions[-1] and f"reads {SMALL:,}" in additions[-1]


def test_a_chat_turn_whose_tools_were_left_out_gains_no_app_tools_after_the_guard(db, monkeypatch):
    add_install_model(db, MODEL, window=SMALL)

    def _never(*_a, **_k):
        raise AssertionError("no app search on a turn whose tools did not fit")

    monkeypatch.setattr("consumers.chatbot.app_lookup.asks_the_apps", _never)

    async def composio(service, messages, kept, runtime):
        return await service._inject_composio_tools(messages, kept, "email the team", 7, runtime, False, None)

    kept, _additions, injected = _chat_turn(db, _manager(), BIG_TOOLS, also=composio)
    assert kept is None and injected == (None, None)


def test_a_chat_turn_whose_tools_fit_says_nothing_more(db):
    add_install_model(db, MODEL, window=SMALL)
    kept, additions, _extra = _chat_turn(db, _manager(), SMALL_TOOLS)
    assert kept == SMALL_TOOLS
    assert additions == []


def test_a_chat_request_that_cannot_fit_stops_the_turn_with_its_own_sentence(db, no_summary):
    add_install_model(db, MODEL, window=SMALL)
    service, runtime = _chat_service(db), NS(llm_manager=_manager(), agent_id=7)
    messages = _one_message(30_000)

    with pytest.raises(TurnFailed) as failed:
        asyncio.run(service._guard_context(messages, runtime, SMALL_TOOLS))

    record = failed.value.__cause__.record
    assert str(failed.value) == CANNOT_FIT_SENTENCE.format(model=MODEL, window=SMALL, needed=record.needed)
    assert record.message_tokens == cg.count_message_tokens(messages) and no_summary == []


# ── 32,767: fits only without its tools, or not at all ─────────────────────


def test_a_32767_request_that_fits_only_without_its_tools_goes_without_them_and_says_so(db):
    add_install_model(db, MODEL, window=SMALL)
    manager = _manager()

    guard, (messages, compacted, tools) = _guard(CHAT, manager, db, BIG_TOOLS)

    record = guard.last_fit
    assert tools is None and messages == CHAT and compacted is False
    assert record.tools_left_out and record.fits_without_tools
    assert (record.model, record.context_window, record.limit) == (MODEL, SMALL, _limit(manager))
    assert record.tool_tokens == cg.count_tool_tokens(BIG_TOOLS)
    assert _notice(record.tool_tokens) == ("This reply was written without its tools: their definitions take "
                                           f"{record.tool_tokens:,} tokens, and {MODEL} reads 32,767, too few "
                                           "for them and this conversation.")


def test_a_32767_request_that_cannot_fit_is_stopped_before_any_client_call(db, monkeypatch, no_summary):
    add_install_model(db, MODEL, window=SMALL)
    built = []
    monkeypatch.setattr(LLMManager, "_create_provider", staticmethod(lambda llm_config: built.append(llm_config)))
    manager = _manager()
    messages = _one_message(30_000)
    assert cg.count_message_tokens(messages) > _limit(manager)

    with pytest.raises(RequestDoesNotFit) as refused:
        _guard(messages, manager, db, SMALL_TOOLS)

    record = refused.value.record
    assert record.needed == record.message_tokens + SMALL - _limit(manager)
    assert str(refused.value) == (f"{MODEL} reads 32,767 tokens, and this request needs {record.needed:,} with "
                                  "room for its answer, so it was not sent. Shorten the request or use a model "
                                  "that reads more.")
    assert built == [] and manager.provider is None and no_summary == []


def test_a_32767_request_that_fits_with_its_tools_is_unchanged(db):
    add_install_model(db, MODEL, window=SMALL)
    guard, (messages, compacted, tools) = _guard(CHAT, _manager(), db, SMALL_TOOLS)
    assert (messages, compacted, tools) == (CHAT, False, SMALL_TOOLS)
    assert guard.last_fit.tools_left_out is False and guard.last_fit.fits_without_tools


# ── a board run whose tools were left out is stopped ───────────────────────


class _LLM:
    """A model that answers "Done."; ``offered`` holds the tools of each call it was sent."""

    def __init__(self, model="stub-model", provider=None):
        self.offered = []
        self.config = NS(model=model, provider=provider, max_tokens=4_096)

    async def generate_response(self, messages, tools=None, **kwargs):
        self.offered.append(tools)
        return NS(content="Done.", tool_calls=[], finish_reason="stop", model=self.config.model, provider="stub",
                  usage={"total_tokens": 3, "prompt_tokens": 2, "completion_tokens": 1})


def _run(monkeypatch, llm, offered, db_session=None, prompt="Draft the reply.") -> dict:
    """One task through the real ``execute_with_prompt`` with ``offered`` as the agent's tools."""
    import modules.agents.factory.agent_factory as af

    async def _no_hints(self, *_a, **_k):
        return None

    monkeypatch.setattr(af, "get_monitoring_service", lambda: NS(record_agent_execution=lambda **kw: None))
    monkeypatch.setattr("modules.tools.tool_router.get_tools_for_agent_async",
                        AsyncMock(side_effect=lambda **kw: [dict(schema) for schema in offered]))
    monkeypatch.setattr(af.AgentFactory, "_inject_composio_hints", _no_hints)
    monkeypatch.setattr(af.AgentFactory, "_platform_unfunded", lambda self, _workspace: None)
    factory = af.AgentFactory.__new__(af.AgentFactory)
    factory.db_session, factory.active_agents, factory.logger = db_session, {}, logging.getLogger("prd285")
    factory.active_agents[101] = af.AgentRuntime(
        agent_id=101, metadata=af.AgentMetadata(name="Scribe", agent_type="worker"), llm_manager=llm,
        lifecycle_state=af.AgentLifecycle.ACTIVE, created_at=datetime.now(timezone.utc), tools=[],
        tool_executor=NS(execute_tool=AsyncMock(return_value={"ok": True})), workspace_id=WORKSPACE)
    return asyncio.run(factory.execute_with_prompt(agent=101, prompt=prompt,
                                                   system_prompt="You are Scribe.", use_memory=False, max_retries=1))


class _Task:
    def __init__(self):
        self.id, self.status, self.result, self.error_message = 1532, "in_progress", None, None
        self.completed_at = self.lease_until = None
        self.runtime_ref = None


class _Session:
    def __init__(self, task):
        self.task = task

    def get(self, *_a, **_k):
        return self.task

    def commit(self):
        pass


def _finalize(monkeypatch, result) -> _Task:
    async def _noop(*_a, **_k):
        return None

    for name in ("_dispatch_task_complete", "_dispatch_task_failed", "_auto_create_task_report"):
        monkeypatch.setattr(bt, name, _noop)
    monkeypatch.setattr("services.result_files.check_named_files", _noop)
    task = _Task()
    asyncio.run(bt.finalize_board_task_run(_Session(task), task_id=task.id, workspace_id=WORKSPACE, agent_id=101,
                                           exec_result=result))
    return task


def _window_is(monkeypatch, window):
    monkeypatch.setattr(cg, "get_context_window", lambda *_a, **_k: window)


def test_a_board_run_whose_tools_were_left_out_is_stopped_and_its_ticket_says_so(monkeypatch):
    monkeypatch.setattr(config, "CONTEXT_FIT_MARGIN", 0.05)
    _window_is(monkeypatch, SMALL)
    llm = _LLM(provider="own_server")
    tool_tokens = cg.count_tool_tokens(BIG_TOOLS)

    result = _run(monkeypatch, llm, BIG_TOOLS)

    sentence = RUN_STOPPED_SENTENCE.format(tools=tool_tokens, model="stub-model", window=SMALL)
    assert result["status"] == "error" and result["error"] == sentence
    assert llm.offered == []  # never called
    task = _finalize(monkeypatch, result)
    assert task.status == "failed" and task.error_message == sentence
    assert f"its tools take {tool_tokens:,} tokens" in task.error_message and "reads 32,767" in task.error_message


def test_a_board_run_that_cannot_fit_is_stopped_before_any_call(monkeypatch, no_summary):
    monkeypatch.setattr(config, "CONTEXT_FIT_MARGIN", 0.05)
    _window_is(monkeypatch, SMALL)
    llm = _LLM(provider="own_server")

    result = _run(monkeypatch, llm, SMALL_TOOLS, prompt="word " * 30_000)  # the prompt alone is too long

    assert result["status"] == "error" and result["error"].startswith("stub-model reads 32,767 tokens, and this")
    assert result["error"].endswith("so it was not sent. Shorten the request or use a model that reads more.")
    assert llm.offered == [] and no_summary == []
    task = _finalize(monkeypatch, result)
    assert task.status == "failed" and task.error_message == result["error"]


def test_a_board_run_whose_tools_fit_runs_with_them(monkeypatch):
    monkeypatch.setattr(config, "CONTEXT_FIT_MARGIN", 0.05)
    _window_is(monkeypatch, SMALL)
    llm = _LLM(provider="own_server")
    result = _run(monkeypatch, llm, SMALL_TOOLS)
    assert result["status"] == "success"
    assert [schema["function"]["name"] for schema in llm.offered[0]] == ["lookup"]


# ── 128,000 and 200,000: as today ──────────────────────────────────────────


@pytest.mark.parametrize("window", [128_000, 200_000])
def test_a_large_window_with_tools_that_fit_is_as_today(db, window):
    add_install_model(db, MODEL, window=window)
    guard, result = _guard(CHAT, _manager(), db, BIG_TOOLS)
    assert result == (CHAT, False, BIG_TOOLS)
    assert guard.last_fit is None


@pytest.mark.parametrize("window", [128_000, 200_000])
def test_a_large_window_still_drops_tools_over_60_percent_and_says_nothing(db, window):
    add_install_model(db, MODEL, window=window)
    tools = _tools(int(window * 0.65))
    assert cg.count_tool_tokens(tools) > int(window * 0.6)

    guard, (messages, compacted, kept) = _guard(CHAT, _manager(), db, tools)

    assert (messages, compacted, kept) == (CHAT, False, None)
    assert guard.last_fit is None


@pytest.mark.parametrize("window", [128_000, 200_000])
def test_a_large_window_never_stops_a_request_that_does_not_fit(db, window, no_summary):
    add_install_model(db, MODEL, window=window)
    messages = _one_message(int(window * 0.97))  # one message: compaction keeps it as it is

    guard, (kept_messages, compacted, tools) = _guard(messages, _manager(), db, SMALL_TOOLS)

    assert (kept_messages, compacted, tools) == (messages, True, SMALL_TOOLS)
    assert guard.last_fit is None


@pytest.mark.parametrize("window", [128_000, 200_000])
def test_a_large_window_chat_reply_and_board_run_are_as_today(db, monkeypatch, window):
    add_install_model(db, MODEL, window=window)
    kept, additions, _extra = _chat_turn(db, _manager(), BIG_TOOLS)
    assert kept == BIG_TOOLS and additions == []

    _window_is(monkeypatch, window)
    llm = _LLM()
    result = _run(monkeypatch, llm, _tools(int(window * 0.65)))
    assert result["status"] == "success" and llm.offered[0] == []  # dropped over 60%, as today; not stopped


# ── what the turn adds after its guard is measured before the first call ───


def _text(tokens: int, word: str = "hello ") -> str:
    """About ``tokens`` tokens of ``word``, whatever the tokenizer counts a word as."""
    per_word = cg.count_tokens(word * 1_000) / 1_000
    return word * int(tokens / per_word)


def _conversation(turns: int, tokens_each: int) -> list:
    body = _text(tokens_each)
    return [CHAT[0]] + [{"role": "user" if i % 2 == 0 else "assistant", "content": body} for i in range(turns)]


def _passages(tokens: int) -> dict:
    """The retrieval-first message: the cited passages, a system message added after the guard."""
    return {"role": "system", "content": "## Passages from your documents\n" + _text(tokens, "passage ")}


def _turn_with_passages(db, manager, conversation, tools, passages):
    """One turn: its guard (``_prepare_messages``), the passages added after it (``_retrieval_first``),
    the measure right before the first call, and the additions its reply ends with."""
    from consumers.chatbot.tools_left_out import guard_the_first_call

    service, runtime = _chat_service(db), NS(llm_manager=manager, agent_id=7)

    async def turn():
        guarded, kept = await service._guard_context([dict(m) for m in conversation], runtime, tools)
        first_measure = (list(guarded), kept)
        sent, sent_tools = await guard_the_first_call(guarded + [passages], kept, runtime, workspace_id=None, db=db)
        return first_measure, (sent, sent_tools), StreamingChatService._answer_additions(None, _final_round())

    return asyncio.run(turn())


def test_passages_that_push_a_32767_request_over_are_brought_back_inside_by_compaction(db, no_summary):
    add_install_model(db, MODEL, window=SMALL)
    manager = _manager()
    conversation, passages = _conversation(10, 2_000), _passages(7_000)
    threshold = cg._guard_sizes(MODEL, db, manager)[1]
    assert cg.count_message_tokens(conversation) + cg.count_tool_tokens(SMALL_TOOLS) <= threshold
    assert cg.count_message_tokens(conversation + [passages]) > threshold

    (first, _kept), (sent, sent_tools), additions = _turn_with_passages(db, manager, conversation, SMALL_TOOLS,
                                                                        passages)

    assert first == conversation  # the first measure saw no passages and changed nothing
    assert passages in sent and len(sent) < len(first) + 1  # the older turns were compacted, the passages kept
    assert cg.count_message_tokens(sent) + cg.count_tool_tokens(SMALL_TOOLS) <= _limit(manager)
    assert sent_tools == SMALL_TOOLS and additions == [] and len(no_summary) == 1


def test_passages_that_leave_no_room_for_the_tools_send_the_32767_request_without_them(db, no_summary):
    add_install_model(db, MODEL, window=SMALL)
    manager = _manager()
    tools, passages = _tools(15_000), _passages(14_000)
    tool_tokens, limit = cg.count_tool_tokens(tools), _limit(manager)
    assert cg.count_message_tokens(CHAT) + tool_tokens <= limit < cg.count_message_tokens(CHAT + [passages]) + tool_tokens

    (_first, kept), (sent, sent_tools), additions = _turn_with_passages(db, manager, CHAT, tools, passages)

    assert kept == tools  # they fitted at the first measure
    assert sent_tools is None and passages in sent and cg.count_message_tokens(sent) <= limit
    assert additions == [f"\n\n{_notice(tool_tokens)}"]


def test_passages_a_32767_model_cannot_read_stop_the_turn_before_the_call(db, monkeypatch, no_summary):
    add_install_model(db, MODEL, window=SMALL)
    built = []
    monkeypatch.setattr(LLMManager, "_create_provider", staticmethod(lambda llm_config: built.append(llm_config)))
    manager, passages = _manager(), _passages(30_000)

    with pytest.raises(TurnFailed) as failed:
        _turn_with_passages(db, manager, CHAT, SMALL_TOOLS, passages)

    record = failed.value.__cause__.record
    assert str(failed.value) == CANNOT_FIT_SENTENCE.format(model=MODEL, window=SMALL, needed=record.needed)
    assert record.message_tokens >= cg.count_message_tokens([passages])
    assert built == [] and manager.provider is None and no_summary == []


@pytest.mark.parametrize("window", [128_000, 200_000])
@pytest.mark.parametrize("turns, tokens_each, tools, passage_tokens", [
    (10, 2_000, SMALL_TOOLS, 7_000), (0, 0, _tools(15_000), 14_000), (0, 0, SMALL_TOOLS, 30_000),
])
def test_the_same_turns_on_a_large_window_send_todays_request(db, no_summary, window, turns, tokens_each, tools,
                                                              passage_tokens):
    from consumers.chatbot.tools_left_out import guard_the_first_call

    add_install_model(db, MODEL, window=window)
    service, runtime = _chat_service(db), NS(llm_manager=_manager(), agent_id=7)
    conversation = _conversation(turns, tokens_each) if turns else CHAT

    async def turn():
        guarded, kept = await service._guard_context([dict(m) for m in conversation], runtime, tools)
        messages = guarded + [_passages(passage_tokens)]
        return (messages, kept), await guard_the_first_call(messages, kept, runtime, workspace_id=None, db=db)

    (messages, kept), (sent, sent_tools) = asyncio.run(turn())

    assert sent is messages and sent_tools is kept and kept == tools  # today's request, untouched
    assert no_summary == []


def test_the_turn_measures_again_after_its_additions_and_before_its_first_call():
    import consumers.chatbot.service as chat_service

    source = inspect.getsource(chat_service)
    added = [source.index(marker) for marker in (
        "self._inject_pinned_documents(llm_messages, chat_id)", "+ _mission_directive", "+ _assign_directive",
        "await self._inject_composio_tools(", "narrowed_actions_prompt_line()",
        "self._retrieval_first(latest_text, llm_messages")]
    measured = source.index("await guard_the_first_call(")
    first_call = source.index("self._stream_llm_call(agent_runtime.llm_manager, llm_messages, use_tools)")
    assert max(added) < measured < first_call


# ── a model on your own server that cannot use tools ───────────────────────


def _server(monkeypatch):
    """The real SDK, every address answered with one completion; returns the request bodies seen."""
    seen = []

    def handle(request):
        seen.append(json.loads(request.content or b"{}"))
        return httpx.Response(200, json=COMPLETION)

    def build(**kwargs):
        return openai.OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(handle)), max_retries=0)

    monkeypatch.setattr(oc, "OpenAI", build)
    monkeypatch.setattr(LLMManager, "_track_usage", lambda self, *_a, **_k: None)
    monkeypatch.setattr("services.credits.gate.before_platform_call", lambda **_kw: None)
    return seen


@pytest.mark.parametrize("can_use_tools", [False, True])
def test_your_own_servers_model_that_cannot_use_tools_is_sent_none(db, monkeypatch, can_use_tools):
    add_install_model(db, MODEL, window=SMALL)
    if not can_use_tools:
        _tools_off(db)
    seen = _server(monkeypatch)
    manager = LLMManager(config=LLMConfig(provider=LLMProvider.OWN_SERVER, model=MODEL, api_key="install-example"))

    asyncio.run(manager.generate_response([{"role": "user", "content": "hi"}], SMALL_TOOLS))

    assert len(seen) == 1
    assert ("tools" in seen[0]) is can_use_tools


def test_tools_switched_off_are_not_counted_noticed_or_stopped(db, monkeypatch):
    add_install_model(db, MODEL, window=SMALL)
    _tools_off(db)

    guard, (messages, compacted, tools) = _guard(CHAT, _manager(), db, BIG_TOOLS)

    assert (messages, compacted, tools) == (CHAT, False, None)
    assert guard.last_fit.tool_tokens == 0 and guard.last_fit.tools_left_out is False
    assert asyncio.run(tool_use.tools_the_route_takes(BIG_TOOLS, db, route_of(_manager()))) is None
    kept, additions, _extra = _chat_turn(db, _manager(), BIG_TOOLS)
    assert kept is None and additions == []

    llm = _LLM(model=MODEL, provider="own_server")
    result = _run(monkeypatch, llm, BIG_TOOLS, db_session=db)
    assert result["status"] == "success"
    assert not llm.offered[0]


def test_another_providers_row_that_says_no_tools_still_gets_them(db):
    add_priced_model(db, MODEL, provider="openrouter")
    _tools_off(db, provider="openrouter")
    manager = _manager(provider=LLMProvider.OPENROUTER)

    assert tool_use.tools_switched_off(db, route_of(manager)) is False
    assert asyncio.run(tool_use.tools_for_the_call(manager, SMALL_TOOLS)) is SMALL_TOOLS
    assert asyncio.run(tool_use.tools_the_route_takes(SMALL_TOOLS, db, route_of(manager))) is SMALL_TOOLS
    _unused, (_messages, _compacted, tools) = _guard(CHAT, manager, db, SMALL_TOOLS)
    assert tools == SMALL_TOOLS


# ── another provider's small window: guarded as before (the size rules are your own server's) ──


def _another_providers_row(db, window: int) -> None:
    row = add_priced_model(db, MODEL, provider="openrouter")
    row.context_window = window
    db.commit()


@pytest.mark.parametrize("window", [SMALL, 8_192])
def test_another_providers_small_window_is_guarded_as_before(db, no_summary, window):
    _another_providers_row(db, window)
    manager = _manager(provider=LLMProvider.OPENROUTER)
    share, _turns = cg._thresholds_for_model(window)
    assert cg._guard_sizes(MODEL, db, manager)[1] == int(window * share)  # the tier's, never lowered

    guard, result = _guard(CHAT, manager, db, BIG_TOOLS)
    assert result == (CHAT, False, None) and guard.last_fit is None  # dropped over 60%, as before

    messages = _one_message(int(window * 0.97))  # one message: compaction keeps it; never refused
    guard, result = _guard(messages, manager, db, SMALL_TOOLS)
    assert result == (messages, True, SMALL_TOOLS) and guard.last_fit is None

    kept, additions, _extra = _chat_turn(db, manager, BIG_TOOLS)
    assert kept is None and additions == []  # no notice


@pytest.mark.parametrize("window", [SMALL, 8_192])
def test_another_providers_small_window_run_is_never_stopped(monkeypatch, no_summary, window):
    monkeypatch.setattr(config, "CONTEXT_FIT_MARGIN", 0.05)
    _window_is(monkeypatch, window)
    llm = _LLM(model=MODEL, provider="openrouter")
    result = _run(monkeypatch, llm, BIG_TOOLS)
    assert result["status"] == "success" and llm.offered[0] == []  # dropped over 60%, as before; not stopped

    llm = _LLM(model=MODEL, provider="openrouter")
    result = _run(monkeypatch, llm, SMALL_TOOLS, prompt="word " * 30_000)
    assert result["status"] == "success" and len(llm.offered) == 1  # sent, never refused before the call


# ── your own server under 128,000: tools too big to ever fit go first; compaction is said only when real ──


def test_tools_that_alone_pass_the_limit_are_left_out_before_any_summary(db, no_summary):
    add_install_model(db, MODEL, window=SMALL)
    manager = _manager()
    conversation, tool_tokens = _conversation(12, 500), cg.count_tool_tokens(BIG_TOOLS)
    threshold = cg._guard_sizes(MODEL, db, manager)[1]
    assert tool_tokens > _limit(manager)
    assert cg.count_message_tokens(conversation) <= threshold < cg.count_message_tokens(conversation) + tool_tokens
    service, runtime = _chat_service(db), NS(llm_manager=manager, agent_id=7)

    async def turn():
        guarded, kept = await service._guard_context([dict(m) for m in conversation], runtime, BIG_TOOLS)
        return guarded, kept, StreamingChatService._answer_additions(None, _final_round())

    guarded, kept, additions = asyncio.run(turn())

    assert no_summary == [] and kept is None and guarded == conversation
    assert additions == [f"\n\n{_notice(tool_tokens)}"]
    guard, result = _guard(conversation, manager, db, BIG_TOOLS)  # every measure takes the same order
    assert result == (conversation, False, None) and no_summary == []
    assert guard.last_fit.tools_left_out and guard.last_fit.fits_without_tools


def test_a_compaction_that_changes_nothing_is_not_reported_as_one(db, no_summary):
    add_install_model(db, MODEL, window=SMALL)
    manager = _manager()
    messages = [{"role": "user", "content": _text(26_600)}]  # one message: compaction keeps it as it is
    threshold, tokens = cg._guard_sizes(MODEL, db, manager)[1], cg.count_message_tokens(messages)
    assert threshold < tokens and tokens + cg.count_tool_tokens(SMALL_TOOLS) <= _limit(manager)

    guard, result = _guard(messages, manager, db, SMALL_TOOLS)

    assert result == (messages, False, SMALL_TOOLS)
    assert guard.last_fit.tools_left_out is False
