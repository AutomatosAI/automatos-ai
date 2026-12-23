"""Auto's thinking level on the Messages API (PRD-293 US-206): the request, and the answer's
thinking blocks sent back on each tool round.

The request: ``reasoning_claude.thinking_fields`` for the model in hand, with the sampling
parameters left out while thinking is on (Claude refuses ``temperature`` and ``top_k`` with
thinking on, and ``top_p`` outside 0.95 to 1).

The answer: a thinking model's reply carries ``thinking`` blocks (with a ``signature``, and empty
text where the model's ``display`` is ``"omitted"``) and may carry ``redacted_thinking`` blocks
(``data``). They are never the answer's text. Within a tool-use turn the API needs them back
"complete and unmodified" and in their original order, ``redacted_thinking`` included (Anthropic's
thinking guide, "Preserving thinking blocks"); a block moved, edited or dropped is a 400. So a reply
that thought keeps its whole block sequence in the Messages API's request shape
(``answer_blocks``), the tool loop carries it as the assistant message's ``reasoning_blocks``, and
the next round sends that sequence back as it came (``replayed_answer``).
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

from core.llm.reasoning_claude import thinking_fields

THINKING_TYPES = frozenset({"thinking", "redacted_thinking"})
# The blocks an answer is sent back with: thinking, its text and its tool calls.
_ANSWER_TYPES = THINKING_TYPES | {"text", "tool_use"}
# What a request leaves out while thinking is on.
_SAMPLING = frozenset({"temperature", "top_p", "top_k"})


def thinking_request(kwargs: Dict[str, Any], effort: Optional[str]) -> Dict[str, Any]:
    """``kwargs`` asking the model to think at ``effort``, without the sampling parameters. With
    no setting to send (no level, or a model that takes none), ``kwargs`` with no thinking blocks
    in its messages: the request as it was before the dial existed."""
    fields = thinking_fields(kwargs.get("model"), effort, int(kwargs.get("max_tokens") or 0)) if effort else None
    if fields is None:
        messages = kwargs.get("messages") or []
        kept = without_thinking(messages)
        return kwargs if kept is messages else {**kwargs, "messages": kept}
    return {**{key: value for key, value in kwargs.items() if key not in _SAMPLING}, **fields}


def _param(block: Any) -> Optional[Dict[str, Any]]:
    """One reply block in the request shape it goes back in; None for a blank text block (the
    API refuses one) and for any block type the answer is not sent back with."""
    kind = getattr(block, "type", None)
    if kind == "thinking":
        return {"type": "thinking", "thinking": block.thinking, "signature": block.signature}
    if kind == "redacted_thinking":
        return {"type": "redacted_thinking", "data": block.data}
    if kind == "text":
        return {"type": "text", "text": block.text} if str(block.text or "").strip() else None
    if kind == "tool_use":
        return {"type": "tool_use", "id": block.id, "name": block.name, "input": dict(block.input or {})}
    return None


def answer_blocks(content: Iterable[Any]) -> Optional[List[Dict[str, Any]]]:
    """A reply's blocks in order, in the request shape, when it thought; None when it has no
    thinking block (nothing needs sending back)."""
    blocks = [param for param in (_param(block) for block in content) if param is not None]
    return blocks if any(block["type"] in THINKING_TYPES for block in blocks) else None


def _anthropic_blocks(raw: Any) -> List[Dict[str, Any]]:
    """The Messages API blocks among a message's ``reasoning_blocks`` (another provider's, such
    as Bedrock's ``reasoningContent``, have no ``type`` and are left out)."""
    if not isinstance(raw, list):
        return []
    return [block for block in raw if isinstance(block, dict) and block.get("type") in _ANSWER_TYPES]


def thinking_of(raw: Any) -> List[Dict[str, Any]]:
    """The thinking blocks among a message's ``reasoning_blocks``, unchanged and in order."""
    return [block for block in _anthropic_blocks(raw) if block["type"] in THINKING_TYPES]


def replayed_answer(raw: Any, tool_calls: List[Dict[str, Any]]) -> Optional[List[Dict[str, Any]]]:
    """The answer to send back as the model wrote it: its kept blocks, when they hold thinking and
    call the same tools, in the same order, as the message. None otherwise (the caller rebuilds the
    turn from the message, thinking first)."""
    blocks = _anthropic_blocks(raw)
    if not any(block["type"] in THINKING_TYPES for block in blocks):
        return None
    called = [block.get("id") for block in blocks if block["type"] == "tool_use"]
    return blocks if called == [call.get("id") for call in tool_calls] else None


def _has_thinking(turn: Dict[str, Any]) -> bool:
    content = turn.get("content")
    return isinstance(content, list) and any(
        isinstance(block, dict) and block.get("type") in THINKING_TYPES for block in content)


def without_thinking(turns: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """``turns`` with no thinking blocks, for a request that asks for no thinking (the API refuses
    them in a tool round with thinking off); ``turns`` itself when none has any. A turn left with
    nothing is left out."""
    if not any(_has_thinking(turn) for turn in turns):
        return turns
    kept: List[Dict[str, Any]] = []
    for turn in turns:
        if not _has_thinking(turn):
            kept.append(turn)
            continue
        blocks = [block for block in turn["content"]
                  if not (isinstance(block, dict) and block.get("type") in THINKING_TYPES)]
        if blocks:
            kept.append({**turn, "content": blocks})
    return kept


__all__ = ["THINKING_TYPES", "answer_blocks", "replayed_answer", "thinking_of", "thinking_request",
           "without_thinking"]
