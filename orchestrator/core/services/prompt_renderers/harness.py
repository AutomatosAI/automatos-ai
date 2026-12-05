"""The renderer of HARNESS's own stored prompt (PRD-294 §4.7, US-304).

``harness-prompt-draft`` has no placeholders: the given text is the system message, with the answer shape the
call site appends, and the user message is the call site's own builder over the case's five values
(``services.harness_prompt_draft.draft_messages``), so a test case is the call HARNESS makes.
"""
from __future__ import annotations

from typing import Any, Mapping

from core.services.prompt_renderers.call import RenderedCall


async def render_harness_prompt_draft(text: str, case: Mapping[str, str], workspace_id: Any) -> RenderedCall:
    """HARNESS's drafting call: ``text`` and the answer shape, then the prompt to improve and its failing cases."""
    from services.harness_prompt_draft import draft_messages

    return RenderedCall(messages=draft_messages(text, case))
