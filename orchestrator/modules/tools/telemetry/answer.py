"""PRD-311 Wave 3: LLM formatter seam for native telemetry tools (``reads_a_telemetry_answer_whole``).

Mirrors ``modules/tools/partner/answer.py``: ``ToolResultFormatter.format_for_llm`` expects a
``results`` list for generic tools and would otherwise collapse telemetry payloads (``metrics``,
``labels``, ``data``) into ``"Results: 0 items"``. Stacking this decorator inside
``@fences_external_tool_output`` ensures the full bounded JSON payload reaches the model while
``untrusted_output._wrap_within_budget`` keeps the trusted header outside the fence and wraps the
entire external telemetry payload inside ``[BEGIN UNTRUSTED EXTERNAL DATA ...]``.
"""
from __future__ import annotations

import functools
import json
from typing import Any, Callable, Dict

from modules.tools.partner.answer import CUT_NOTE, DEFAULT_LLM_CHARS
from modules.tools.telemetry.actions import TELEMETRY_TOOL_NAMES
from modules.tools.untrusted_output import EXTERNAL_SOURCE_KEY


def telemetry_answer_text(result: Dict[str, Any], tool_name: str) -> str:
    """Format a native telemetry tool result for LLM context (excluding internal framing keys)."""
    if not result.get("success"):
        return f"Tool {tool_name} failed: {result.get('error', 'Unknown error')}"
    payload = {k: v for k, v in result.items() if k not in ("success", EXTERNAL_SOURCE_KEY)}
    body = json.dumps(payload, default=str, ensure_ascii=False)
    return f"Tool: {tool_name}\nStatus: success\n\n{body}"


def reads_a_telemetry_answer_whole(format_for_llm: Callable[..., str]) -> Callable[..., str]:
    """Wrap ``ToolResultFormatter.format_for_llm`` so native telemetry tool outputs are serialized whole."""

    @functools.wraps(format_for_llm)
    def wrapped(result: Dict[str, Any], tool_name: str, max_chars: int = DEFAULT_LLM_CHARS) -> str:
        if not isinstance(result, dict) or tool_name not in TELEMETRY_TOOL_NAMES:
            return format_for_llm(result, tool_name, max_chars)
        text = telemetry_answer_text(result, tool_name)
        return text if len(text) <= max_chars else text[: max(0, max_chars - len(CUT_NOTE))] + CUT_NOTE

    return wrapped


__all__ = ["reads_a_telemetry_answer_whole", "telemetry_answer_text"]
