"""PRD-299 wave 4: what a server key holding ``agents:read`` reads of ``platform_list_heartbeat_results``.

The action gives each agent's latest heartbeat run as the Command Center's panel shows it
(``ActivityService.get_agent_reports``): whether it completed or failed, a one-line summary of what it found,
when, the run's id, and the path on the workspace's volume of the agent's latest Deliverable. On a server key's
turn:

- each entry is read through ``RESULT_FIELDS``, an allowlist: the path of a file on the volume is never given;
- a failed run's summary, an entry the service built when it could not read the run (status ``error``), and a
  summary that opens as the heartbeat words a failed check (``report_key_view.FAILED_SUMMARY_STARTS``) read as
  ``FAILED_TEXT`` (R1);
- a listing that fails reads as ``RESULTS_UNREAD`` (the detail is in the log); a call whose ``agent_ids`` is not
  a list of at most ``MOST_AGENTS`` whole numbers reads the handler's ``AGENT_IDS_REFUSED``.

The action is under ``agents:read``, so an agent's name is given (R2). Only the key's own workspace's agents are
read (the service's query holds it). Pure: a new answer, built from the one the handler gives. Every other turn
reads the answer as it is.
"""
from __future__ import annotations

import functools
from typing import Any, Awaitable, Callable, Dict, Mapping

from sqlalchemy.orm import Session

from modules.tools.discovery.activity_key_view import FAILED_TEXT
from modules.tools.discovery.report_key_view import FAILED_SUMMARY_STARTS

Handler = Callable[[Session, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]

RESULT_FIELDS = ("agent_id", "agent_name", "agent_icon", "status", "summary", "last_run", "execution_id")
FAILED_STATUSES = ("failed", "error")
RESULTS_UNREAD = "The agents' heartbeat runs could not be read just now. Try again later."
MOST_AGENTS = 20
AGENT_IDS_REFUSED = "agent_ids is a list of at most 20 agent ids, each a whole number. Nothing was read."


def _server_key_turn() -> bool:
    from core.security.surface import server_key_turn

    return server_key_turn()


def _failed(entry: Mapping[str, Any]) -> bool:
    """Whether the entry's summary can be a failed run's stored words."""
    return entry.get("status") in FAILED_STATUSES or str(entry.get("summary") or "").startswith(FAILED_SUMMARY_STARTS)


def result_as_a_key_reads(entry: Mapping[str, Any]) -> Dict[str, Any]:
    """One agent's latest run as a server key reads it: ``RESULT_FIELDS`` alone, a failed run's summary as
    ``FAILED_TEXT``; a new dict."""
    seen = {field: entry.get(field) for field in RESULT_FIELDS}
    return {**seen, "summary": FAILED_TEXT} if _failed(entry) else seen


def results_as_a_key_reads(answer: Mapping[str, Any]) -> Dict[str, Any]:
    """``platform_list_heartbeat_results``' answer as a server key reads it (see the module), in a new dict."""
    if not answer.get("success"):
        return {"success": False, "error": RESULTS_UNREAD}
    results = answer.get("results") if isinstance(answer.get("results"), list) else []
    seen = [result_as_a_key_reads(entry) for entry in results if isinstance(entry, Mapping)]
    return {"success": True, "results": seen, "count": len(seen)}


def reads_as_a_key(handler: Handler) -> Handler:
    """Wrap the handler: on a server key's turn its answer as ``results_as_a_key_reads`` gives it (a call refused
    for its ``agent_ids`` keeps its sentence); every other turn's answer as it is."""
    @functools.wraps(handler)
    async def wrapped(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        answer = await handler(db, workspace_id, params)
        if not _server_key_turn() or answer.get("error") == AGENT_IDS_REFUSED:
            return answer
        return results_as_a_key_reads(answer)
    return wrapped


__all__ = ["AGENT_IDS_REFUSED", "FAILED_STATUSES", "MOST_AGENTS", "RESULTS_UNREAD", "RESULT_FIELDS", "reads_as_a_key",
           "result_as_a_key_reads", "results_as_a_key_reads"]
