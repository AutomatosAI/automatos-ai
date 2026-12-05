"""Plan mode's system message on a chat turn (``StreamingChatService._prepare_messages``).

Plan mode researches and plans, and takes no action: the turn is sent the stored prompt "auto-plan-mode"
(PRD-294 §4.2) as a second system message, the AI-identity rule last in it, and no tools. A prompt test builds
Auto's turn through this same function (PRD-294 §4.5). Kept out of consumers/chatbot/service.py, which is over
800 lines and does not grow.
"""
from __future__ import annotations

import asyncio
from typing import Any, Dict, List

from core.services.prompt_registry import live_prompt
from modules.context.ai_identity_rule import with_ai_identity_rule


async def with_plan_mode(llm_messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """``llm_messages`` with plan mode's system message second, read off the event loop; a new list."""
    plan_prompt = await asyncio.to_thread(live_prompt, "auto-plan-mode")
    plan = {"role": "system", "content": with_ai_identity_rule(plan_prompt.text, None)}
    return [*llm_messages[:1], plan, *llm_messages[1:]]
