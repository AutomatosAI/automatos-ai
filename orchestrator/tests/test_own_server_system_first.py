"""Your own model server gets system text only at the start of a request.

A chat turn and an agent's run add system messages after the conversation has started. Many models
run on a person's own server (vLLM with a Qwen chat template, for one) refuse a request with a system
message after a user message: one such server answered 200 and then ``invalid_request_error`` in the
stream, so every full chat turn on it failed. What is pinned here:

- a later system message's text moves into the leading system message, in order, and the rest of the
  conversation keeps its order;
- the text stays system text, never a user message;
- a conversation with no leading system message gets one; content given as parts keeps its text;
- a request that is already in order is unchanged, and the input is never changed;
- the own-server request is folded, and every other provider's request is sent as it was built.

No network: the request builder is called directly.
"""
from __future__ import annotations

import copy
from types import SimpleNamespace

from core.llm import providers as registry
from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.clients.openai_compatible_client import OpenAICompatibleProvider
from core.llm.own_server_messages import system_first

LATE = [
    {"role": "system", "content": "You are the test agent."},
    {"role": "user", "content": "What is 17 x 23?"},
    {"role": "assistant", "content": "391."},
    {"role": "system", "content": "Knowledge: nothing relevant."},
    {"role": "user", "content": "And 18 x 23?"},
    {"role": "system", "content": "Answer in one line."},
]


def test_later_system_text_moves_to_the_start_in_order() -> None:
    sent = system_first(LATE)
    assert sent[0] == {"role": "system", "content":
                       "You are the test agent.\n\nKnowledge: nothing relevant.\n\nAnswer in one line."}
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "user"]
    assert [m["content"] for m in sent[1:]] == ["What is 17 x 23?", "391.", "And 18 x 23?"]


def test_the_input_is_never_changed() -> None:
    before = copy.deepcopy(LATE)
    system_first(LATE)
    assert LATE == before


def test_no_leading_system_message_gets_one_and_parts_keep_their_text() -> None:
    messages = [{"role": "user", "content": "Hi"},
                {"role": "system", "content": [{"type": "text", "text": "Be brief."}, {"type": "image_url"}]}]
    assert system_first(messages) == [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]


def test_a_request_already_in_order_is_unchanged() -> None:
    ordered = [{"role": "system", "content": "A"}, {"role": "user", "content": "B"}]
    assert system_first(ordered) == ordered
    assert system_first([{"role": "user", "content": "B"}]) == [{"role": "user", "content": "B"}]


def _built(kind: str, provider: LLMProvider) -> list:
    client = SimpleNamespace(spec=SimpleNamespace(kind=kind), config=LLMConfig(provider=provider, model="qwen3.8-27b"))
    return OpenAICompatibleProvider._base_kwargs(client, LATE)["messages"]


def test_the_own_server_request_is_folded() -> None:
    roles = [m["role"] for m in _built(registry.KIND_OWN, LLMProvider.OWN_SERVER)]
    assert roles == ["system", "user", "assistant", "user"]


def test_every_other_provider_is_sent_as_built() -> None:
    roles = [m["role"] for m in _built(registry.KIND_AGGREGATOR, LLMProvider.OPENROUTER)]
    assert roles == [m["role"] for m in LATE]
