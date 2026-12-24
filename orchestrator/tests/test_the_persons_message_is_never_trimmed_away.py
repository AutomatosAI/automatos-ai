"""Trimming a long conversation to its budget keeps the message that was just sent.

A message longer than the whole budget was dropped with the history before it, and the model was
asked to answer a system prompt alone.
"""
from __future__ import annotations

from core.context_guard import count_tokens
from modules.context.sections.conversation import ConversationSection

BUDGET = 200
PASTED = "a line of the pasted report\n" * 200
HISTORY = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "Hello! What can I do?"}]


def test_a_message_longer_than_the_budget_is_kept_and_the_history_goes():
    assert count_tokens(PASTED) > BUDGET
    kept = ConversationSection().format_messages([*HISTORY, {"role": "user", "content": PASTED}], BUDGET)
    assert kept == [{"role": "user", "content": PASTED}]


def test_a_conversation_over_the_budget_still_loses_its_oldest_messages_first():
    long_ago = {"role": "user", "content": PASTED}
    now = {"role": "user", "content": "and in short?"}
    assert ConversationSection().format_messages([long_ago, *HISTORY, now], BUDGET) == [*HISTORY, now]


def test_a_conversation_within_the_budget_is_as_it_was():
    assert ConversationSection().format_messages(HISTORY, BUDGET) == HISTORY
