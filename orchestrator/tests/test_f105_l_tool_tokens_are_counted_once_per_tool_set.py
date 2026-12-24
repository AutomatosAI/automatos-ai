"""F105 (4 Nov): a long text, such as a turn's tool list, is encoded once, and never on the event loop.

The loop watchdog caught the context guard encoding ``json.dumps(tools)`` with tiktoken on
every chat turn, on the event loop: 3.6 s inside ``check_and_compact`` (the chat's
``_prepare_messages``). The tool list and the prompt's sections are nearly the same every turn,
so a long text's count is kept (a bounded LRU keyed by the text's hash, shared by every
thread), and ``check_and_compact`` counts the payload in a worker thread. A text that quotes a
control token of the tokenizer is counted like any other.

No model or database; but for the last test, the encoding is one that records what it is given.
"""
from __future__ import annotations

import asyncio
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest

# core.context_fit binds the guard's message counter when it is first imported, so it is imported here,
# before any test below patches that counter.
from core import context_fit, context_guard
from core.context_guard import ContextGuard, count_tokens, count_tool_tokens, truncate_to_token_budget


def _tools(name: str = "") -> list:
    """A tool set no other test uses (the cache is process-wide), long enough for its count to be kept."""
    name = name or f"platform_probe_{uuid.uuid4().hex}"
    return [{"type": "function", "function": {"name": name, "description": "Reads the board. " * 10,
                                               "parameters": {"type": "object", "properties": {}}}}]


@pytest.fixture
def encoded(monkeypatch):
    """Every text the guard encodes; each character counts as one token."""
    texts = []

    class _Encoding:
        def encode(self, text, *, disallowed_special=()):
            texts.append(text)
            return list(text)

        def decode(self, tokens):
            return "".join(tokens)

    encoding = _Encoding()
    monkeypatch.setattr(context_guard, "get_tokenizer", lambda: encoding)
    return texts


def _long(words: str = "The board was read. ") -> str:
    """A text no other test uses, long enough for its count to be kept."""
    return f"{uuid.uuid4().hex} {words * 20}"


def test_a_repeated_tool_set_is_encoded_once(encoded):
    tools = _tools()

    first = count_tool_tokens(tools)
    again = count_tool_tokens([dict(tool) for tool in tools])  # an equal list, built afresh

    assert first == again == len(encoded[0])
    assert len(encoded) == 1


def test_another_tool_set_is_counted_on_its_own(encoded):
    first, second = _tools(), _tools()

    assert count_tool_tokens(first) == len(encoded[0])
    assert count_tool_tokens(second) == len(encoded[1])
    assert len(encoded) == 2


def test_no_tools_count_nothing(encoded):
    assert count_tool_tokens(None) == 0
    assert count_tool_tokens([]) == 0
    assert encoded == []


def test_the_cache_is_bounded_and_drops_the_least_recently_used(encoded, monkeypatch):
    monkeypatch.setattr(context_guard, "TOKEN_COUNT_CACHE_SIZE", 3)
    oldest, *rest = [_tools() for _ in range(4)]
    for tools in [oldest, *rest]:
        count_tool_tokens(tools)

    assert len(context_guard._token_counts) <= 3
    count_tool_tokens(rest[-1])  # still kept: not encoded again
    assert len(encoded) == 4
    count_tool_tokens(oldest)  # dropped: encoded again
    assert len(encoded) == 5


def test_a_section_measured_again_is_not_encoded_again(encoded):
    """A turn measures a section, fits it to its cap, and counts it in the whole."""
    section = _long()

    assert count_tokens(section) == len(section)
    assert truncate_to_token_budget(section, len(section)) == section
    assert count_tokens(section) == len(section)
    assert encoded == [section]
    assert truncate_to_token_budget(section, 32, suffix="…") == section[:32] + "…"  # cutting it needs its tokens
    assert encoded == [section] * 2


def test_a_text_first_met_by_the_cut_is_counted_from_it(encoded):
    section = _long()

    assert truncate_to_token_budget(section, len(section)) == section
    assert count_tokens(section) == len(section)
    assert encoded == [section]


def test_threads_counting_one_tool_set_agree(encoded):
    tools = _tools()

    with ThreadPoolExecutor(max_workers=8) as pool:
        counts = list(pool.map(lambda _: count_tool_tokens(tools), range(64)))

    assert set(counts) == {len(encoded[0])}


def test_the_guard_counts_the_payload_off_the_event_loop(monkeypatch):
    counted_on = []

    def _tool_count(tools):
        counted_on.append(threading.get_ident())
        return 10

    def _message_count(messages):
        counted_on.append(threading.get_ident())
        return 20

    monkeypatch.setattr(context_guard, "count_tool_tokens", _tool_count)
    monkeypatch.setattr(context_guard, "count_message_tokens", _message_count)
    messages, tools = [{"role": "user", "content": "What needs me?"}], _tools()

    async def guard():
        result = await ContextGuard().check_and_compact(messages=messages, model_name="", llm_manager=None,
                                                        tools=tools)
        return threading.get_ident(), result

    loop_thread, result = asyncio.run(guard())

    assert result == (messages, False, tools)  # well under the window: passed through unchanged
    assert len(counted_on) == 2 and loop_thread not in counted_on
    # The fit (core.context_fit, which the guard imports on its first call) keeps the real counter: this
    # file imports it before any patch, so the patch above ends with this test.
    assert context_fit.count_message_tokens is not _message_count


@pytest.mark.parametrize("words", ["What does <|endoftext|> do?", "<|endoftext|> " * 30], ids=["a-question", "a-long-text"])
def test_a_text_that_quotes_a_control_token_is_counted_as_text(words):
    """tiktoken refuses such a text unless told otherwise; one such message would stop its chat for good."""
    if context_guard.get_tokenizer() is None:
        pytest.skip("no tokenizer here")

    assert count_tokens(words) > 1
    assert truncate_to_token_budget(words, 3, suffix="") and words.startswith(truncate_to_token_budget(words, 3, suffix=""))
