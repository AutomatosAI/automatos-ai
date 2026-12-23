"""Plan mode's system message on a chat turn (``StreamingChatService._prepare_messages``).

Plan mode researches and plans, and takes no action: the turn is sent the stored prompt "auto-plan-mode"
(PRD-294 §4.2) as a second system message, exactly as stored, and no tools. The AI-identity rule is not added
here: it already ends Auto's own system prompt, the first message, where no edit of this prompt can reach it
(D7). With the code's default stored, the message is byte for byte the one plan mode sent before the store held
it. A prompt test builds Auto's turn through this same function (PRD-294 §4.5). Kept out of
consumers/chatbot/service.py, which is over 800 lines and does not grow.
"""
from __future__ import annotations

import asyncio
from typing import Any, Dict, List

from core.services.prompt_registry import live_prompt

PLAN_MODE_SLUG = "auto-plan-mode"


async def with_plan_mode(llm_messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """``llm_messages`` with plan mode's system message second, read off the event loop; a new list."""
    plan_prompt = await asyncio.to_thread(live_prompt, PLAN_MODE_SLUG)
    plan = {"role": "system", "content": plan_prompt.text}
    return [*llm_messages[:1], plan, *llm_messages[1:]]
