"""The cache markers in an Anthropic request's conversation: at its end, and where a chat's history ends.

``core.llm.prompt_cache.build_cached_system`` marks the stable part of the system prompt, which
caches the tools and that prompt. A tool loop also sends the whole conversation again on every
round, with every earlier tool result. A marker on the last block of the last message lets the
next round read all of that from the cache, and pay the full price only for what is new.

A chat turn sends what changes from turn to turn (the action list, the memories) just before the
person's last message (``modules.context.prompt_order``). The end marker comes after that text, so
what it caches is no use to the next turn, whose text there is another. One more marker, on the last
block before it, lets the next turn read the whole history from the cache.

Writing to the cache costs a quarter more than plain input, so only a request with tools is
marked (``anthropic_client``): a one-shot call has no next round to read it back.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

from core.llm.prompt_cache import EPHEMERAL

CACHE_CONTROL = "cache_control"
# The Messages API answers 400 to a request with more markers than this.
MAX_MARKERS = 4
# The blocks the API takes a marker on, of those this client sends. It refuses one on a thinking block.
_MARKABLE = frozenset({"text", "image", "document", "tool_use", "tool_result"})


def settled_messages(messages: List[Dict[str, Any]]) -> int:
    """How many of ``messages`` (as the caller sent them, the system prompt first) come before the
    system text that stands just before the last user message; 0 when there is no such text, or only
    system text before it."""
    last = max((at for at, message in enumerate(messages) if message.get("role") == "user"), default=0)
    settled = last
    while settled and messages[settled - 1].get("role") == "system":
        settled -= 1
    return settled if settled < last else 0


def _blocks(value: Any) -> Iterable[Any]:
    return value if isinstance(value, list) else ()


def _markers(request: Dict[str, Any]) -> int:
    """How many cache markers the request already carries: in its system prompt, tools and messages."""
    messages = [block for message in _blocks(request.get("messages")) for block in _blocks(message.get("content"))]
    blocks = [*_blocks(request.get("system")), *_blocks(request.get("tools")), *messages]
    return sum(1 for block in blocks if isinstance(block, dict) and CACHE_CONTROL in block)


def _marked_content(content: Any) -> Optional[List[Any]]:
    """``content`` as a new list of blocks with the marker on the last one; None when the last one
    takes none (blank text, a thinking block, one that is marked already)."""
    blocks = [{"type": "text", "text": content}] if isinstance(content, str) else list(_blocks(content))
    last = blocks[-1] if blocks else None
    if not isinstance(last, dict) or last.get("type") not in _MARKABLE or CACHE_CONTROL in last:
        return None
    if last["type"] == "text" and not str(last.get("text") or "").strip():
        return None
    return [*blocks[:-1], {**last, CACHE_CONTROL: EPHEMERAL}]


def _with_marker_at(request: Dict[str, Any], at: int) -> Dict[str, Any]:
    """``request`` with a cache marker on the last block of its message ``at``: a new dict, whose
    other messages are the caller's own. ``request`` itself when that block takes no marker, or the
    request has all the markers the API takes."""
    messages = request["messages"]
    content = _marked_content(messages[at].get("content"))
    if content is None or _markers(request) >= MAX_MARKERS:
        return request
    return {**request, "messages": [*messages[:at], {**messages[at], "content": content}, *messages[at + 1:]]}


def with_cached_conversation(request: Dict[str, Any], settled: int = 0) -> Dict[str, Any]:
    """``request`` with a cache marker on its last message, and one on the last block that takes one
    among its first ``settled`` messages: those that come before what changes from turn to turn.
    The end comes first when the request has room for one marker only. ``request`` is not changed."""
    messages = request.get("messages") or []
    if not messages:
        return request
    marked = _with_marker_at(request, len(messages) - 1)
    for at in range(min(settled, len(messages) - 1) - 1, -1, -1):
        with_history = _with_marker_at(marked, at)
        if with_history is not marked:
            return with_history
    return marked


__all__ = ["MAX_MARKERS", "settled_messages", "with_cached_conversation"]
