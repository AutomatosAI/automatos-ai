"""PRD-300 D7: what a server key or an agent is told of how a feed's run went, where a person is told more.

Since 23 Dec 2026:

* a run that is ``partial`` is told as ``ok``, with no sentence. Every reason a run is partial comes from its answer
  (``partial_said``: as many rows as a limit asked for, a usual page's worth, rows not counted or dated ahead, a count
  that stops at its limit), so whether a run was partial tells how many rows came back, which is a figure. A
  person's tile still says it;
* how long a trial took (``took_ms``) is not told: it grows with the answer;
* a trial's outline is the one its source declares (``FeedOutcome.declared_outline``: an action's output schema, a
  module type's fields, core's own outlines), never one read off the answer, which differs when a list is empty, a
  field is left out or null. A source that declares none (an action with no stored output schema) is outlined as
  what its answer is at the top, a list or an object, with nothing inside (``told_outline``).

``told_by_a_maker`` is used for a trial's answer (``trial.answer_of``) and for each feed's entry
(``figureless.feed_said``), so a try, a draft, a compose and a read all say the same. Pure.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple

from services.dashboards.feed_run import STATUS_OK, STATUS_PARTIAL
from services.dashboards.shapes.outline import CUT, FIRST_KEY, LIST_KEY, MAP_KEY

TOOK_KEY = "took_ms"
STATUS_KEY, ERROR_KEY = "status", "error"


def told_status(status: Any, error: Optional[str]) -> Tuple[Any, Optional[str]]:
    """The status and sentence a key or an agent is told: ``partial`` is ``ok`` with no sentence."""
    if status == STATUS_PARTIAL:
        return STATUS_OK, None
    return status, error


def told_by_a_maker(said: Mapping[str, Any]) -> Dict[str, Any]:
    """``said`` (a trial's answer or a feed's entry) as a key or an agent is told it (module docstring); a new dict."""
    kept = {key: value for key, value in said.items() if key != TOOK_KEY}
    if STATUS_KEY not in said:
        return kept
    status, error = told_status(said.get(STATUS_KEY), said.get(ERROR_KEY))
    return {**kept, STATUS_KEY: status, ERROR_KEY: error}


def told_outline(outline: Any, declared: Any) -> Any:
    """The outline of a trial's answer a key or an agent is given (module docstring): ``declared`` when the source
    declares one, else ``outline`` cut to what the answer is at the top."""
    if declared is not None:
        return declared
    if outline is None:
        return None
    if isinstance(outline, Mapping) and set(outline) <= {LIST_KEY, FIRST_KEY} and LIST_KEY in outline:
        return {LIST_KEY: CUT}
    return {MAP_KEY: CUT} if isinstance(outline, Mapping) else CUT


__all__ = ["told_by_a_maker", "told_outline", "told_status"]
