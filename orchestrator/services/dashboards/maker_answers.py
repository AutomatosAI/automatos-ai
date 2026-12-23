"""PRD-300 D7: what a server key or an agent is told of how a feed's run went, where a person is told more.

Since 23 Dec 2026:

* a run that is ``partial`` is told as ``ok``, with no sentence. Every reason a run is partial comes from its answer
  (``partial_said``: as many rows as a limit asked for, a usual page's worth, rows not counted or dated ahead, a count
  that stops at its limit), so whether a run was partial tells how many rows came back, which is a figure. A
  person's tile still says it;
* how long a trial took (``took_ms``) is not told: it grows with the answer.

``told_by_a_maker`` is used for a trial's answer (``trial.answer_of``) and for each feed's entry
(``figureless.feed_said``), so a try, a draft, a compose and a read all say the same. Pure.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple

from services.dashboards.feed_run import STATUS_OK, STATUS_PARTIAL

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


__all__ = ["told_by_a_maker", "told_status"]
