"""The context guard on a window under 128,000: compact, then measure the request (PRD-285 §5.5 rule 3).

``core.context_guard.ContextGuard.check_and_compact`` sizes each call (its window, compaction threshold
and recent turns kept) and counts its messages and tools. On a window under
``core.llm.request_fit.FIT_CHECKED_BELOW`` it hands the call here:

- the messages are compacted when they and the tools pass the threshold, as before;
- the request is then measured (``request_fit.measure``) against the window less the call's output
  budget and the margin;
- tools that do not fit beside the messages are left out (None), and the record says so;
- a request that does not fit even without them raises ``RequestDoesNotFit``: it is never sent.

A larger window never comes here. :func:`compact_logged` is the compaction both paths share.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from core.context_guard import count_message_tokens
from core.llm.request_fit import FitRecord, RequestDoesNotFit, measure

logger = logging.getLogger("core.context_guard")

Messages = List[Dict[str, Any]]
Tools = Optional[List[Dict[str, Any]]]
Compact = Callable[..., Awaitable[Messages]]
Guarded = Tuple[Messages, bool, Tools]


@dataclass(frozen=True)
class GuardedCall:
    """One guard call: its model, the manager that compacts, and the sizes it is held to."""

    model_name: str
    llm_manager: Any
    workspace_id: Optional[str]
    agent_id: Optional[int]
    output_budget: Optional[int]
    context_window: int
    threshold: int
    keep_recent_turns: int


async def compact_logged(compact: Compact, messages: Messages, call: GuardedCall, total_tokens: int,
                         current_tokens: int) -> Tuple[Messages, int]:
    """The messages compacted for ``call`` (``compact`` is the guard's ``_compact``), and their tokens
    after, both logged as the guard always logged them."""
    context_window = call.context_window
    logger.info(
        "[ContextGuard] Context at %d/%d tokens (%.0f%%) — compacting",
        total_tokens, context_window,
        (total_tokens / context_window) * 100,
    )
    compacted = await compact(
        messages=messages,
        llm_manager=call.llm_manager,
        workspace_id=call.workspace_id,
        agent_id=call.agent_id,
        keep_recent_turns=call.keep_recent_turns,
    )
    new_tokens = count_message_tokens(compacted)
    logger.info(
        "[ContextGuard] Compacted: %d → %d tokens (saved %d)",
        current_tokens, new_tokens, current_tokens - new_tokens,
    )
    return compacted, new_tokens


async def fit_small_window(compact: Compact, messages: Messages, tools: Tools, tool_tokens: int,
                           current_tokens: int, call: GuardedCall) -> Tuple[FitRecord, Guarded]:
    """The call's fit record and the guard's answer (messages, was_compacted, tools) on a small window.

    Raises ``RequestDoesNotFit`` (carrying the record) when the messages alone pass the limit.
    """
    compacted, was_compacted, message_tokens = messages, False, current_tokens
    if current_tokens + tool_tokens > call.threshold:
        compacted, message_tokens = await compact_logged(
            compact, messages, call, current_tokens + tool_tokens, current_tokens)
        was_compacted = True
    record = measure(call.model_name, call.context_window, call.output_budget, message_tokens,
                     tool_tokens if tools else 0)
    if not record.fits_without_tools:
        logger.warning("[ContextGuard] %s: the request takes %d tokens with its answer and margin, over "
                       "the %d-token window; not sent", record.model, record.needed, record.context_window)
        raise RequestDoesNotFit(record)
    if record.tools_left_out:
        logger.warning("[ContextGuard] %s: tools of %d tokens do not fit beside %d tokens of messages "
                       "(limit %d of a %d window); left out", record.model, record.tool_tokens,
                       record.message_tokens, record.limit, record.context_window)
        return record, (compacted, was_compacted, None)
    return record, (compacted, was_compacted, tools)


__all__ = ["GuardedCall", "compact_logged", "fit_small_window"]
