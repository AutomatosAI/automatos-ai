"""PRD-300 (12 Dec 2026): Auto reads the change waiting unsaved on the person's screen.

On a real model the owner said "change to pie chart" in the Tell Auto bar; Auto handed over the draft, which waited
on the page unsaved. On the next sentence ("make it a bar chart, in different colours") ``platform_read_dashboard``
answered the SAVED version, a bar chart, and Auto told the owner its pie draft "never reached your screen". Any
draft it made from there started from the saved version and dropped what was waiting, changes made by hand too.

The page now sends the waiting document with the sentence; it rides the turn's tool caller context
(``services.dashboards.held``). For that turn:

* **The executor carries it to the read only.** ``held_for_the_call`` strips ``HELD_PARAM`` from every call's
  params (a model never sets it) and puts the turn's ``HeldDashboard`` back for ``platform_read_dashboard`` alone
  (``PlatformActionExecutor._server_params``).
* **The read of THAT dashboard answers it** (``held_or_saved``). The saved read runs first, as it always does, so
  the dashboard must be one of the caller's workspace that they may open. The waiting document then goes through
  the draft's own checks (``check_draft``: a manager, a dashboard of their workspace they may change, the page and
  the feeds' checks); it is answered in the saved read's form and paged the same way (``dashboard_reads``), with
  ``unsaved: true`` and ``UNSAVED_SAYS``. A waiting document the checks refuse is logged, and the saved version is
  answered with ``unsaved: false`` and ``HELD_NOT_READ``. A read of another dashboard, the list and the guide's
  parts are as before.

Nothing is stored: the document lives in the turn's memory only.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Mapping, Optional

from sqlalchemy.orm import Session

from modules.tools.discovery.dashboard_reads import dashboard_answer
from modules.tools.discovery.fitted_answers import Answer
from services.dashboards.draft import check_draft
from services.dashboards.held import HeldDashboard, held_in
from services.module_host.module_pages import PageCaller, PageProblem

logger = logging.getLogger(__name__)

# The server's param that hands the read the turn's waiting change: never the model's.
HELD_PARAM = "_held_dashboard"
READ_ACTION = "platform_read_dashboard"
UNSAVED_KEY, ABOUT_UNSAVED_KEY = "unsaved", "about_unsaved"
DOCUMENT_KEY = "document"
UNSAVED_SAYS = ("This is the change waiting unsaved on the person's screen, not the saved version: build on it, and "
                "start any draft or save from this document. The saved version differs until they press Save.")
HELD_NOT_READ = ("A change waits unsaved on the person's screen, but it could not be read, so this is the saved "
                 "version: it may not be what they see. Ask them to save or discard the waiting change, or say what "
                 "it is.")
NOT_CHECKED = "[dashboards] the change waiting on dashboard %s could not be read: %s"


def held_for_the_call(action_name: str, params: Any, caller_context: Any) -> Any:
    """``params`` without any ``HELD_PARAM`` a caller sent, and with the turn's waiting change for the read alone.
    A new dict; params that are not a dict as they came."""
    if not isinstance(params, Mapping):
        return params
    kept = {key: value for key, value in params.items() if key != HELD_PARAM}
    held = held_in(caller_context) if action_name == READ_ACTION else None
    return kept if held is None else {**kept, HELD_PARAM: held}


def held_of(params: Mapping[str, Any], dashboard_id: Any) -> Optional[HeldDashboard]:
    """The waiting change the read was handed, when it is for ``dashboard_id``; else None."""
    held = params.get(HELD_PARAM)
    return held if isinstance(held, HeldDashboard) and held.holds(dashboard_id) else None


def held_or_saved(db: Session, caller: PageCaller, read: Mapping[str, Any], held: HeldDashboard,
                  offset: int) -> Answer:
    """The dashboard ``read`` (the saved read, already allowed) answered with the waiting change when it passes a
    draft's checks, marked unsaved; else the saved version with the sentence that the change could not be read."""
    try:
        checked = check_draft(db, caller, held.document, held.id)
    except PageProblem as problem:
        logger.warning(NOT_CHECKED, held.id, problem.message)
        return dashboard_answer(read, offset, {UNSAVED_KEY: False, ABOUT_UNSAVED_KEY: HELD_NOT_READ})
    unsaved: Dict[str, Any] = {**read, DOCUMENT_KEY: checked.document}
    return dashboard_answer(unsaved, offset, {UNSAVED_KEY: True, ABOUT_UNSAVED_KEY: UNSAVED_SAYS})


__all__ = [
    "ABOUT_UNSAVED_KEY", "HELD_NOT_READ", "HELD_PARAM", "READ_ACTION", "UNSAVED_KEY", "UNSAVED_SAYS",
    "held_for_the_call", "held_of", "held_or_saved",
]
