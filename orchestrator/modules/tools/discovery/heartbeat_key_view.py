"""PRD-299 wave 4 (agents): what a server key reads of an agent's heartbeat runs, of the workspace's heartbeats,
and of a heartbeat run it asked for.

``platform_get_agent_heartbeat_history``, ``platform_list_agent_heartbeats`` and the answer of
``platform_run_agent_heartbeat`` give what the heartbeat routes give a member. On a server key's turn:

- a run is read through a list of the fields allowed (``RUN_FIELDS``): its id, status, findings, the actions it
  took, how many findings, the error and its time;
- R1: a failed run's stored words are never given. A finding of a failed check (``error``, ``llm_error``,
  ``exec_error``) keeps its check's name and reads ``FAILED_TEXT`` as its detail, the sentence a key reads for a
  heartbeat's failed check in a report (``report_key_text``), and a run's ``error_message`` reads the same;
- the tokens and cost of a run (and of a heartbeat's last run) only for a key that also holds
  ``analytics:read``, the scope the cost and usage actions are under.

What an agent's heartbeat found and did otherwise is the agent's own text and is read as written; its settings
are ``agents:read``'s, as ``platform_get_agent_heartbeat`` gives them. Pure: new answers, built from the ones the
handlers give. Every other turn reads each answer as it is.
"""
from __future__ import annotations

import functools
from typing import Any, Awaitable, Callable, Dict, List, Mapping

from modules.tools.discovery.report_key_text import FAILED_CHECKS, FAILED_TEXT

Handler = Callable[[Any, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]
Shape = Callable[[Mapping[str, Any]], Dict[str, Any]]

RUN_FIELDS = ("id", "status", "findings", "actions_taken", "findings_count", "error_message", "created_at")
COST_FIELDS = ("tokens_used", "cost")
LAST_RUN = "last_run"


def _reads_cost() -> bool:
    from core.auth.scopes import ANALYTICS_READ
    from core.security.surface import key_reads

    return key_reads(ANALYTICS_READ)


def finding_seen(finding: Any) -> Any:
    """One finding as a key reads it: a failed check's detail as ``FAILED_TEXT``; any other as it is."""
    if isinstance(finding, Mapping) and finding.get("check") in FAILED_CHECKS:
        return {**finding, "detail": FAILED_TEXT}
    return finding


def findings_seen(findings: Any) -> Any:
    return [finding_seen(finding) for finding in findings] if isinstance(findings, list) else findings


def run_seen(run: Mapping[str, Any], with_cost: bool) -> Dict[str, Any]:
    """One run as a key reads it (see the module). A field the answer does not carry is left out."""
    fields = (*RUN_FIELDS, *(COST_FIELDS if with_cost else ()))
    seen = {field: run[field] for field in fields if field in run}
    if "findings" in seen:
        seen = {**seen, "findings": findings_seen(seen["findings"])}
    if seen.get("error_message") is not None:
        seen = {**seen, "error_message": FAILED_TEXT}
    return seen


def runs_as_a_key_reads(answer: Mapping[str, Any]) -> Dict[str, Any]:
    """``platform_get_agent_heartbeat_history``'s answer as a key reads it."""
    runs = answer.get("runs") if isinstance(answer.get("runs"), list) else []
    with_cost = _reads_cost()
    return {**answer, "runs": [run_seen(run, with_cost) for run in runs if isinstance(run, Mapping)]}


def _heartbeat_seen(entry: Any, with_cost: bool) -> Any:
    last = entry.get(LAST_RUN) if isinstance(entry, Mapping) else None
    if with_cost or not isinstance(last, Mapping):
        return entry
    return {**entry, LAST_RUN: {field: value for field, value in last.items() if field not in COST_FIELDS}}


def heartbeats_as_a_key_reads(answer: Mapping[str, Any]) -> Dict[str, Any]:
    """``platform_list_agent_heartbeats``' answer as a key reads it: a last run's tokens with ``analytics:read``."""
    entries: List[Any] = answer.get("heartbeats") if isinstance(answer.get("heartbeats"), list) else []
    with_cost = _reads_cost()
    return {**answer, "heartbeats": [_heartbeat_seen(entry, with_cost) for entry in entries]}


def run_answer_as_a_key_reads(answer: Mapping[str, Any]) -> Dict[str, Any]:
    """``platform_run_agent_heartbeat``'s answer as a key reads it: the run's findings and tokens as above."""
    seen = run_seen(answer, _reads_cost())
    return {"success": True, "agent_id": answer.get("agent_id"), "reason": answer.get("reason"), **seen}


def read_as_a_key(shape: Shape) -> Callable[[Handler], Handler]:
    """A decorator: on a server key's turn a successful answer is read through ``shape``; a refusal, and every
    other turn's answer, as it is."""
    def decorate(handler: Handler) -> Handler:
        @functools.wraps(handler)
        async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
            from core.security.surface import server_key_turn

            answer = await handler(db, workspace_id, params)
            if not server_key_turn() or not isinstance(answer, Mapping) or not answer.get("success"):
                return answer
            return shape(answer)
        return wrapped
    return decorate


__all__ = ["COST_FIELDS", "RUN_FIELDS", "finding_seen", "findings_seen", "heartbeats_as_a_key_reads",
           "read_as_a_key", "run_answer_as_a_key_reads", "run_seen", "runs_as_a_key_reads"]
