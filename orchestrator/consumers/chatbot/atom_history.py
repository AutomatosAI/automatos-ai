"""The conversation a short (ATOM) chat turn sends: the newest messages that fit the chat's budget.

The full path trims its history to the chat mode's message budget (``ConversationSection``). The
short path builds its prompt without the sections, so it trims here, by the same count.
"""
from __future__ import annotations

from typing import Any, Dict, List

from consumers.chatbot.prompt_analyzer import get_prompt_analyzer
from core.context_guard import count_tokens
from modules.context.budget import DEFAULT_BUDGETS
from modules.context.modes import ContextMode

Message = Dict[str, Any]

MESSAGE_OVERHEAD_TOKENS = 4  # a message's role and framing, as ConversationSection counts it
TOOL_ROLE = "tool"
USER_ROLE = "user"


def _tokens(message: Message) -> int:
    text = get_prompt_analyzer()._extract_message_content(message)
    return count_tokens(str(text or "")) + MESSAGE_OVERHEAD_TOKENS


def _with_their_results(messages: List[Message]) -> List[List[Message]]:
    """``messages`` in groups that stay together: a message and the tool results that follow it."""
    starts = [index for index, message in enumerate(messages) if index == 0 or message.get("role") != TOOL_ROLE]
    return [messages[start:end] for start, end in zip(starts, [*starts[1:], len(messages)])]


def newest_that_fit(messages: List[Message]) -> List[Message]:
    """``messages`` with the oldest left out until the rest fits the chat's message budget: a new
    list of the same messages, their parts and attachments untouched.

    The last message always stays, whatever its size: it is what the person has just asked. A tool
    result never loses the call it answers. When something is left out, what remains starts at a
    person's message where there is one, so no reply stands without its question."""
    left = DEFAULT_BUDGETS[ContextMode.CHATBOT].reserved_for_messages
    groups = _with_their_results(messages)
    first = len(groups)
    while first > 0:
        left -= sum(_tokens(message) for message in groups[first - 1])
        if left < 0 and first < len(groups):
            break
        first -= 1
    kept = groups[first:]
    if first > 0:
        asked = next((index for index, group in enumerate(kept) if group[0].get("role") == USER_ROLE), 0)
        kept = kept[asked:]
    return [message for group in kept for message in group]


__all__ = ["newest_that_fit"]
