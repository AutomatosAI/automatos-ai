"""What a model call may cost, before it is made (PRD-307 §10.3, item 4).

The whole prompt and the most the call may write, at the price the ledger books it at. It is meant to be high, so
that calls made side by side cannot together pass a limit by more than one of them. Text is counted by length: a
tokenizer takes seconds on a long chat, and this runs before every call of a workspace with a limit. Pictures and
files sent as data are not counted.
"""
from __future__ import annotations

import json
from decimal import Decimal
from typing import Any, Mapping, Optional, Sequence
from uuid import UUID

from sqlalchemy.orm import Session

# English runs at about four characters a token; three keeps the count on the high side.
CHARS_PER_TOKEN = 3
# For a call whose configuration names no ceiling on what the model may write.
DEFAULT_OUTPUT_TOKENS = 4096


def call_cost_usd(db: Session, workspace_id: UUID, manager: Any, messages: Optional[Sequence[Any]],
                  tools: Optional[Sequence[Any]]) -> Decimal:
    """The most ``manager``'s next call should cost. 0 for a free route and for a model with no known price."""
    from core.llm.usage_tracker import price_call, resolve_price

    config = getattr(manager, "config", None)
    model = getattr(config, "model", None)
    if not model:
        return Decimal("0")
    provider = getattr(getattr(config, "provider", None), "value", None)
    own_key = bool((getattr(manager, "_tracking_ctx", None) or {}).get("is_byok"))
    costs = price_call(resolve_price(db, model, provider, workspace_id, own_key), provider=provider,
                       input_tokens=prompt_tokens(messages, tools), output_tokens=_output_tokens(manager, config))
    return Decimal(str(round(sum(costs), 8)))


def _output_tokens(manager: Any, config: Any) -> int:
    return int(manager._call_budget() or getattr(config, "max_tokens", None) or DEFAULT_OUTPUT_TOKENS)


def prompt_tokens(messages: Optional[Sequence[Any]], tools: Optional[Sequence[Any]]) -> int:
    """About how many tokens the messages and the tools are."""
    characters = sum(_characters(message) for message in messages or ())
    if tools:
        characters += len(json.dumps(list(tools), default=str))
    return characters // CHARS_PER_TOKEN


def _characters(message: Any) -> int:
    if not isinstance(message, Mapping):
        return len(str(getattr(message, "content", "") or ""))
    content = message.get("content")
    parts = content if isinstance(content, list) else [{"text": content}]
    written = sum(len(part["text"]) for part in parts
                  if isinstance(part, Mapping) and isinstance(part.get("text"), str))
    calls = message.get("tool_calls")
    return written + (len(json.dumps(calls, default=str)) if calls else 0)
