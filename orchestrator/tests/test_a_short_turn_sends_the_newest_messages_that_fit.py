"""A short (ATOM) chat turn sends the newest messages that fit the chat's message budget.

It sent the whole conversation, however long. The oldest go first; the last message always stays;
a tool result never loses the call it answers; parts and attachments are handed on as they were.
A token is a word here, and a message costs four more. No model, no database.
"""
from __future__ import annotations

import asyncio
import copy
from types import SimpleNamespace as NS

import pytest

from consumers.chatbot import atom_history, service as svc
from consumers.chatbot.atom_history import newest_that_fit
from modules.context.budget import DEFAULT_BUDGETS, TokenBudget
from modules.context.modes import ContextMode


@pytest.fixture(autouse=True)
def budget(monkeypatch):
    """Sets how many tokens the chat's messages may take."""
    def allow(tokens):
        monkeypatch.setitem(DEFAULT_BUDGETS, ContextMode.CHATBOT,
                            TokenBudget(total=1000, reserved_for_response=1, reserved_for_messages=tokens))

    monkeypatch.setattr(atom_history, "count_tokens", lambda text: len(text.split()))
    allow(30)
    return allow


def _said(role, words, **more):
    """A message of ``words`` words: ``words`` + 4 tokens."""
    return {"role": role, "parts": [{"type": "text", "text": " ".join(["word"] * words)}], **more}


def test_a_conversation_that_fits_is_sent_whole():
    messages = [_said("user", 6), _said("assistant", 6), _said("user", 6)]          # exactly 30
    assert newest_that_fit(messages) == messages


def test_the_oldest_are_left_out_first_and_the_rest_is_untouched():
    messages = [_said("user", 6), _said("assistant", 6), _said("user", 6), _said("assistant", 5),
                _said("user", 5, attachment_ids=["a-1"])]
    given = copy.deepcopy(messages)

    kept = newest_that_fit(messages)

    assert kept == given[2:] and all(a is b for a, b in zip(kept, messages[2:]))
    assert messages == given                                                          # the caller's list as it was


def test_the_last_message_stays_however_long_it_is():
    messages = [_said("user", 1), _said("assistant", 1), _said("user", 500)]
    assert newest_that_fit(messages) == messages[-1:]


def test_what_remains_starts_at_a_persons_message():
    messages = [_said("user", 20), _said("assistant", 6), _said("user", 6)]          # the reply alone would fit
    assert newest_that_fit(messages) == messages[-1:]


def test_a_tool_result_never_loses_the_call_it_answers():
    call, result = _said("assistant", 6, tool_calls=[{"id": "c-1"}]), _said("tool", 6, tool_call_id="c-1")

    assert newest_that_fit([_said("user", 1), call, result, _said("user", 9)])[0]["role"] == "user"
    assert newest_that_fit([_said("user", 40), call, result]) == [call, result]       # the newest is the result
    assert newest_that_fit([_said("user", 40), _said("assistant", 1), call, {**result, **_said("tool", 90)}])[0] is call


def test_plain_content_is_counted_too_and_nothing_stays_nothing():
    assert newest_that_fit([{"role": "user", "content": "word " * 40}, {"role": "user", "content": "now"}]) == [
        {"role": "user", "content": "now"}]
    assert newest_that_fit([]) == []


def test_the_short_path_hands_the_model_the_trimmed_conversation(monkeypatch):
    async def nothing(*_args, **_given):
        return ""

    monkeypatch.setattr(svc, "atom_memory_block", nothing)
    monkeypatch.setattr(svc, "todays_line_off_loop", nothing)
    monkeypatch.setattr("modules.context.sections.product_facts.product_facts_off_loop", nothing)
    monkeypatch.setattr(svc, "atom_system_prompt", lambda metadata, **_given: "PROMPT")
    chat = NS(workspace_id="ws", db=None, widget_mode=False, prompt_analyzer=NS(
        convert_to_llm_messages=lambda messages, **_given: messages))
    messages = [_said("user", 40), _said("assistant", 3), _said("user", 3)]

    sent, _tools, _none = asyncio.run(svc.StreamingChatService._prepare_atom_path(
        chat, messages, NS(agent_id=7, metadata=NS(name="Auto")), NS(orchestrator=None, get_user_name=lambda: None)))

    assert sent == messages[-1:]
