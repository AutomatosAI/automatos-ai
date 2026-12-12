"""PRD-300 (12 Dec 2026): the change waiting unsaved on the person's screen, carried by one chat turn.

The Tell Auto bar holds a change to the open dashboard until the person presses Save: a draft Auto handed over, or
a change made by hand in Edit. Auto's read returned only the saved version, so on the next sentence Auto worked
from the saved one, dropped what was waiting and told the owner its draft "never reached your screen".

The page now sends the waiting document with the sentence (``POST /api/chat`` ``heldDashboard: {"id", "document"}``).
It is read at the boundary (``clean_held_dashboard``): the id a dashboard id (a UUID), the document an object whose
compact JSON is at most ``HELD_DOCUMENT_MAX_BYTES``; anything else is dropped with a logged warning and the turn
carries on without it. It is never part of the page context, the prompt or the saved message: it rides the turn's
tool caller context under ``HELD_DASHBOARD_KEY`` as a ``HeldDashboard``, whose ``repr`` names only the id, so a log
line that prints the context never prints the document. Nothing here is stored.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional

from services.a2ui_pages.catalogue import DOCUMENT_MAX_BYTES
from services.dashboards.access import as_uuid

logger = logging.getLogger(__name__)

# The key of the turn's tool caller context that carries it (``build_tool_caller_context``).
HELD_DASHBOARD_KEY = "held_dashboard"
# The request body's two keys.
HELD_ID_KEY, HELD_DOCUMENT_KEY = "id", "document"
# The most the waiting document's compact JSON may be: a dashboard document's own cap.
HELD_DOCUMENT_MAX_BYTES = DOCUMENT_MAX_BYTES
COMPACT = (",", ":")
DROPPED = "[dashboards] the waiting dashboard sent with the turn was dropped: %s"


@dataclass(frozen=True)
class HeldDashboard:
    """The dashboard a change waits on (its id as text) and the waiting document. Its ``repr`` leaves the document
    out."""

    id: str
    document: Mapping[str, Any] = field(repr=False)

    def holds(self, dashboard_id: Any) -> bool:
        """Whether ``dashboard_id`` names this dashboard (compared as ids, so the case of its letters does not
        matter)."""
        named = as_uuid(dashboard_id)
        return named is not None and named == as_uuid(self.id)


def _byte_size(document: Any) -> Optional[int]:
    """The size of ``document``'s compact JSON in UTF-8 bytes, or None when it is not JSON."""
    try:
        return len(json.dumps(document, separators=COMPACT, ensure_ascii=False, allow_nan=False).encode("utf-8"))
    except (TypeError, ValueError, RecursionError):
        return None


def _why_not(value: Any) -> Optional[str]:
    """Why ``value`` is not a waiting dashboard the turn may carry, or None when it is one."""
    if not isinstance(value, Mapping):
        return "it is not an object"
    if not isinstance(value.get(HELD_ID_KEY), str) or as_uuid(value.get(HELD_ID_KEY)) is None:
        return "its id is not a dashboard id"
    document = value.get(HELD_DOCUMENT_KEY)
    if not isinstance(document, Mapping):
        return "its document is not an object"
    size = _byte_size(document)
    if size is None:
        return "its document is not JSON"
    if size > HELD_DOCUMENT_MAX_BYTES:
        return f"its document is {size} bytes, over {HELD_DOCUMENT_MAX_BYTES}"
    return None


def clean_held_dashboard(value: Any) -> Optional[Dict[str, Any]]:
    """``{"id": <the id as text>, "document": <the document>}`` as a new dict when ``value`` is a waiting dashboard
    the turn may carry; None when it is absent, or (logged) when it is anything else."""
    if value is None:
        return None
    why = _why_not(value)
    if why is not None:
        logger.warning(DROPPED, why)
        return None
    document = json.loads(json.dumps(value[HELD_DOCUMENT_KEY], allow_nan=False))  # a copy, never the caller's
    return {HELD_ID_KEY: str(as_uuid(value[HELD_ID_KEY])), HELD_DOCUMENT_KEY: document}


def held_dashboard_of(cleaned: Optional[Mapping[str, Any]]) -> Optional[HeldDashboard]:
    """The ``HeldDashboard`` of a request's cleaned ``heldDashboard`` (``clean_held_dashboard``), or None."""
    if not isinstance(cleaned, Mapping):
        return None
    return HeldDashboard(id=str(cleaned[HELD_ID_KEY]), document=cleaned[HELD_DOCUMENT_KEY])


def held_in(caller_context: Any) -> Optional[HeldDashboard]:
    """The waiting dashboard a turn's tool caller context carries, or None."""
    held = caller_context.get(HELD_DASHBOARD_KEY) if isinstance(caller_context, Mapping) else None
    return held if isinstance(held, HeldDashboard) else None


__all__ = [
    "HELD_DASHBOARD_KEY", "HELD_DOCUMENT_KEY", "HELD_DOCUMENT_MAX_BYTES", "HELD_ID_KEY", "HeldDashboard",
    "clean_held_dashboard", "held_dashboard_of", "held_in",
]
