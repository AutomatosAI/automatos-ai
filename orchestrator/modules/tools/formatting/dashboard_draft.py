"""PRD-300 §5.13 (US-206): the draft Auto hands over reaches the person's screen, and not the model.

``platform_draft_dashboard`` answers ``frontend_data: {"dashboard_draft": {title, described_as, document,
dashboard_id}}`` beside its sentence. Two wrappers on ``ToolResultFormatter`` carry it:

* ``hands_over_the_dashboard_draft`` (on ``format_for_frontend``): a successful platform tool's answer that holds a
  ``dashboard_draft`` puts it on the frontend data, so the chat turn's ``tool-data`` frame carries it beside
  whatever else the frame carries. Only the draft handler writes that key.
* ``keeps_the_draft_from_the_model`` (on ``format_for_llm``): the model reads the answer without its
  ``frontend_data``: it wrote the document itself, and the screen, not the model, draws it with its figures.

The dashboard card (13 Dec 2026): ``platform_show_dashboard_tile`` answers ``frontend_data: {"dashboard_card":
{title, described_as, document}}``, the one-tile document the server laid out. The model reads the answer without it
too (it never wrote that document, and it must not copy it back). The card does not ride the ``tool-data`` frame
here: it is a part of the reply (``consumers/chatbot/turn_parts.py``), sent live once on the ``turn_parts`` frame and
saved with the message.

The interview card (PRD-306) goes the same way: ``platform_ask_interview`` answers ``frontend_data: {"grill_me_card":
{...}}``, a part of the reply, and the model reads the answer without it.
"""
from __future__ import annotations

import functools
from typing import Any, Callable, Dict, Mapping

DRAFT_KEY = "dashboard_draft"
CARD_KEY = "dashboard_card"
INTERVIEW_KEY = "grill_me_card"  # modules.tools.execution.grill_me_card.CARD_KEY
WORKFLOW_KEY = "workflow_card"  # modules.tools.execution.workflow_card.CARD_KEY
FOR_THE_SCREEN = (DRAFT_KEY, CARD_KEY, INTERVIEW_KEY, WORKFLOW_KEY)
FRONTEND_DATA_KEY = "frontend_data"
PLATFORM_PREFIX = "platform_"


def handed_over(result: Any, tool_name: str, key: str) -> Any:
    """What a successful platform tool's answer hands the screen under ``frontend_data[key]``, or None."""
    if not (isinstance(result, Mapping) and str(tool_name or "").startswith(PLATFORM_PREFIX)):
        return None
    if not result.get("success"):
        return None
    frontend = result.get(FRONTEND_DATA_KEY)
    handed = frontend.get(key) if isinstance(frontend, Mapping) else None
    return handed if isinstance(handed, Mapping) else None


def draft_of(result: Any, tool_name: str) -> Any:
    """The ``dashboard_draft`` a successful platform tool's answer hands over, or None."""
    return handed_over(result, tool_name, DRAFT_KEY)


def card_of(result: Any, tool_name: str) -> Any:
    """The ``dashboard_card`` a successful platform tool's answer hands over, or None."""
    return handed_over(result, tool_name, CARD_KEY)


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
    """Wrap ``format_for_llm``: a platform tool's answer that hands the screen a draft or a card reaches the model
    without its ``frontend_data``."""
    @functools.wraps(format_for_llm)
    def wrapped(result: Dict[str, Any], tool_name: str, *args: Any, **kwargs: Any) -> str:
        for_the_screen = any(handed_over(result, tool_name, key) is not None for key in FOR_THE_SCREEN)
        if for_the_screen and FRONTEND_DATA_KEY in result:
            result = {key: value for key, value in result.items() if key != FRONTEND_DATA_KEY}
        return format_for_llm(result, tool_name, *args, **kwargs)
    return wrapped


__all__ = ["CARD_KEY", "DRAFT_KEY", "card_of", "draft_of", "handed_over", "hands_over_the_dashboard_draft",
           "keeps_the_draft_from_the_model"]
