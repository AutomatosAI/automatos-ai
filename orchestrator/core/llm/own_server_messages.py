"""System messages first, for your own model server.

A chat turn and an agent's run add system messages after the conversation has started: the
knowledge prefetch, a narrowing line, a hint for the current step. Many models that people run on
their own server (vLLM with a Qwen, Llama or Mistral chat template) take system text only at the
start, and refuse any request with a system message after a user message. One such server answers
HTTP 200 and then sends ``invalid_request_error`` in the stream, so every full chat turn on it failed.

``system_first`` keeps the conversation as it is and moves every later system message's text into
the leading system message, in the order it appeared. The text stays system text: it is never
turned into a user message, which a model would read as the person's own words.
"""
from __future__ import annotations

from typing import Any, Dict, List

SYSTEM = "system"
JOIN = "\n\n"


def _text(content: Any) -> str:
    """A message's text: the string itself, or the text parts of a content list joined."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return JOIN.join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return "" if content is None else str(content)


def system_first(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """A new list in which system messages come only at the start, as one message.

    Messages that already lead with system text and have none later are returned as an equal
    list. The input list and its messages are never changed.
    """
    leading = 0
    while leading < len(messages) and messages[leading].get("role") == SYSTEM:
        leading += 1
    later = [m for m in messages[leading:] if m.get("role") == SYSTEM]
    if not later and leading <= 1:
        return list(messages)
    texts = [_text(m.get("content")) for m in [*messages[:leading], *later]]
    head = {"role": SYSTEM, "content": JOIN.join(t for t in texts if t.strip())}
    return [head, *(m for m in messages[leading:] if m.get("role") != SYSTEM)]
