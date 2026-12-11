"""PRD-300 §5.13 (US-206): the draft Auto hands over reaches the person's screen, and not the model.

``platform_draft_dashboard`` answers ``frontend_data: {"dashboard_draft": {title, described_as, document,
dashboard_id}}`` beside its sentence. Two wrappers on ``ToolResultFormatter`` carry it:

* ``hands_over_the_dashboard_draft`` (on ``format_for_frontend``): a successful platform tool's answer that holds a
  ``dashboard_draft`` puts it on the frontend data, so the chat turn's ``tool-data`` frame carries it beside
  whatever else the frame carries. Only the draft handler writes that key.
* ``keeps_the_draft_from_the_model`` (on ``format_for_llm``): the model reads the answer without its
  ``frontend_data``: it wrote the document itself, and the screen, not the model, draws it with its figures.
"""
from __future__ import annotations

import functools
from typing import Any, Callable, Dict, Mapping

DRAFT_KEY = "dashboard_draft"
FRONTEND_DATA_KEY = "frontend_data"
PLATFORM_PREFIX = "platform_"


def draft_of(result: Any, tool_name: str) -> Any:
    """The ``dashboard_draft`` a successful platform tool's answer hands over, or None."""
    if not (isinstance(result, Mapping) and str(tool_name or "").startswith(PLATFORM_PREFIX)):
        return None
    if not result.get("success"):
        return None
    frontend = result.get(FRONTEND_DATA_KEY)
    draft = frontend.get(DRAFT_KEY) if isinstance(frontend, Mapping) else None
    return draft if isinstance(draft, Mapping) else None


def hands_over_the_dashboard_draft(format_for_frontend: Callable[..., Dict[str, Any]]) -> Callable[..., Dict[str, Any]]:
    """Wrap ``format_for_frontend``: the draft goes on the frontend data (module docstring)."""
    @functools.wraps(format_for_frontend)
    def wrapped(result: Dict[str, Any], tool_name: str) -> Dict[str, Any]:
        data = format_for_frontend(result, tool_name)
        draft = draft_of(result, tool_name)
        if draft is None or not isinstance(data, dict):
            return data
        return {**data, DRAFT_KEY: dict(draft)}
    return wrapped


def keeps_the_draft_from_the_model(format_for_llm: Callable[..., str]) -> Callable[..., str]:
    """Wrap ``format_for_llm``: a platform tool's answer reaches the model without its ``frontend_data``."""
    @functools.wraps(format_for_llm)
    def wrapped(result: Dict[str, Any], tool_name: str, *args: Any, **kwargs: Any) -> str:
        if isinstance(result, Mapping) and FRONTEND_DATA_KEY in result and draft_of(result, tool_name) is not None:
            result = {key: value for key, value in result.items() if key != FRONTEND_DATA_KEY}
        return format_for_llm(result, tool_name, *args, **kwargs)
    return wrapped


__all__ = ["DRAFT_KEY", "draft_of", "hands_over_the_dashboard_draft", "keeps_the_draft_from_the_model"]
