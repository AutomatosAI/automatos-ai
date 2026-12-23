"""Renderers for the summaries and memory (PRD-294 §4.2, rows 27-29 and 32).

* ``workspace-digest``: ``digest_service._build_messages`` with the given text, over the case's snapshot (JSON),
  which it writes compactly as the digest does.
* ``conversation-summary``: ``context_guard.summary_messages``: the given text, then the conversation, cut where
  the guard cuts it.
* ``thread-checkpoint``: one user message, ``checkpoint_prompt``: the given text filled with the case's prior block
  and answer keys, then the transcript and the closing line.
* ``memory-distill``: one user message, ``SmartMemoryManager._build_distill_prompt`` with the given text and the
  case's profile block, then the counted-figures rule, the answer format and the exchange, as that code adds them.
"""
from __future__ import annotations

import json
from typing import Any, Mapping

from core.services.prompt_renderers.call import RenderedCall, user_only


async def render_workspace_digest(text: str, case: Mapping[str, str], workspace_id: Any) -> RenderedCall:
    """Auto's read of the workspace: ``text``, then the snapshot."""
    from services.digest_service import _build_messages

    return RenderedCall(messages=tuple(_build_messages(json.loads(case["snapshot"]), text)))


async def render_conversation_summary(text: str, case: Mapping[str, str], workspace_id: Any) -> RenderedCall:
    """The chat summary: ``text``, then the conversation."""
    from core.context_guard import summary_messages

    return RenderedCall(messages=tuple(summary_messages(text, case["conversation"])))


async def render_thread_checkpoint(text: str, case: Mapping[str, str], workspace_id: Any) -> RenderedCall:
    """"Where we left off": ``text`` filled in, then the transcript."""
    from modules.memory.thread_checkpoint import checkpoint_prompt

    prompt = checkpoint_prompt(text, case["transcript"], prior_block=case["prior_block"],
                               answer_format=case["answer_format"])
    return RenderedCall(messages=user_only(prompt))


async def render_memory_distill(text: str, case: Mapping[str, str], workspace_id: Any) -> RenderedCall:
    """Memory from a turn: ``text`` with the profile block, then the code's rules and the exchange."""
    from consumers.chatbot.smart_memory import SmartMemoryManager

    prompt = SmartMemoryManager._build_distill_prompt(
        case["user_message"], case["assistant_response"], text=text, memory_profile=case["memory_profile"])
    return RenderedCall(messages=user_only(prompt))
