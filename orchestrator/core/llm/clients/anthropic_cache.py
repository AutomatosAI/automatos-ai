"""The second cache marker of an Anthropic request: the end of the conversation.

``core.llm.prompt_cache.build_cached_system`` marks the stable part of the system prompt, which
caches the tools and that prompt. A tool loop also sends the whole conversation again on every
round, with every earlier tool result. A marker on the last block of the last message lets the
next round read all of that from the cache, and pay the full price only for what is new.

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


def with_cached_tail(request: Dict[str, Any]) -> Dict[str, Any]:
    """``request`` with a cache marker on its last message's last block: a new dict, whose other
    messages are the caller's own. ``request`` itself when it has all the markers the API takes, or
    nothing at its end that takes one."""
    messages = request.get("messages") or []
    if not messages or _markers(request) >= MAX_MARKERS:
        return request
    content = _marked_content(messages[-1].get("content"))
    if content is None:
        return request
    return {**request, "messages": [*messages[:-1], {**messages[-1], "content": content}]}


__all__ = ["MAX_MARKERS", "with_cached_tail"]
