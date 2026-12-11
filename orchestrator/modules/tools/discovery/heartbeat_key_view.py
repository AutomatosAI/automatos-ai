"""PRD-299 wave 4 (agents): what a server key reads of an agent's heartbeat runs, of the workspace's heartbeats,
and of a heartbeat run it asked for.

``platform_get_agent_heartbeat_history``, ``platform_list_agent_heartbeats`` and the answer of
``platform_run_agent_heartbeat`` give what the heartbeat routes give a member. On a server key's turn:

- a run is read through a list of the fields allowed (``RUN_FIELDS``): its id, status, what it found (``findings``),
  the actions it took, how many checks it made, the error and its time;
- each check is read through an allow list: its name, and its detail only for a check whose detail the agent
  wrote (``AGENT_WRITTEN_CHECKS``); any other check gives its name alone;
- R1: a failed run's stored words are never given. A failed check (``error``, ``llm_error``, ``exec_error``), in
  any run, and every check of a failed run (status ``error``) but the agent's own, keeps its name and reads
  ``FAILED_TEXT`` as its detail, the sentence a key reads for a heartbeat's failed check in a report
  (``report_key_text``). A run's ``error_message`` reads the same, and so do a failed run's ``reason`` and, in
  each of its ``actions_taken``, everything but the action's name (``ACTION_NAMES``);
- the tokens and cost of a run (and of a heartbeat's last run) only for a key that also holds
  ``analytics:read``, the scope the cost and usage actions are under.

What an agent's heartbeat found and did in a run that did not fail is otherwise read as written; its settings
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
FAILED_STATUS = "error"
AGENT_WRITTEN_CHECKS = ("llm_analysis",)  # services.heartbeat_service: the agent's own answer
ACTION_NAMES = ("tool", "action", "task_id")  # what names an action taken, never what it said


def _reads_cost() -> bool:
    from core.auth.scopes import ANALYTICS_READ
    from core.security.surface import key_reads

    return key_reads(ANALYTICS_READ)


def check_seen(check: Any, failed: bool = False) -> Any:
    """One check of a run as a key reads it (see the module); None for an entry that is not a check, in a run
    that did not fail."""
    if not isinstance(check, Mapping):
        return FAILED_TEXT if failed else None
    name = check.get("check")
    if name in FAILED_CHECKS or (failed and name not in AGENT_WRITTEN_CHECKS):
        return {"check": name, "detail": FAILED_TEXT}
    if name in AGENT_WRITTEN_CHECKS:
        return {"check": name, "detail": check.get("detail")}
    return {"check": name}


def checks_seen(checks: Any, failed: bool = False) -> List[Any]:
    """A run's checks as a key reads them; stored findings that are not a list read as no check, or as
    ``FAILED_TEXT`` in a failed run."""
    if not isinstance(checks, list):
        return [FAILED_TEXT] if failed and checks else []
    seen = (check_seen(check, failed) for check in checks)
    return [check for check in seen if check is not None]


def action_seen(action: Any, failed: bool) -> Any:
    """One action a run took as a key reads it: as it is in a run that did not fail; in a failed run its name
    (``ACTION_NAMES``) and ``FAILED_TEXT`` for anything else it carried."""
    if not failed:
        return action
    if not isinstance(action, Mapping):
        return FAILED_TEXT
    names = {key: action[key] for key in ACTION_NAMES if key in action}
    return names if len(names) == len(action) else {**names, "detail": FAILED_TEXT}


def run_seen(run: Mapping[str, Any], with_cost: bool) -> Dict[str, Any]:
    """One run as a key reads it (see the module). A field the answer does not carry is left out."""
    failed = run.get("status") == FAILED_STATUS
    fields = (*RUN_FIELDS, *(COST_FIELDS if with_cost else ()))
    seen = {field: run[field] for field in fields if field in run}
    if "findings" in seen:
        seen = {**seen, "findings": checks_seen(seen["findings"], failed)}
    if isinstance(seen.get("actions_taken"), list):
        seen = {**seen, "actions_taken": [action_seen(action, failed) for action in seen["actions_taken"]]}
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
    """``platform_run_agent_heartbeat``'s answer as a key reads it: the run's checks and tokens as above."""
    seen = run_seen(answer, _reads_cost())
    reason = answer.get("reason")
    if reason is not None and answer.get("status") == FAILED_STATUS:
        reason = FAILED_TEXT
    return {"success": True, "agent_id": answer.get("agent_id"), "reason": reason, **seen}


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


__all__ = ["ACTION_NAMES", "AGENT_WRITTEN_CHECKS", "COST_FIELDS", "RUN_FIELDS", "action_seen", "check_seen",
           "checks_seen", "heartbeats_as_a_key_reads", "read_as_a_key", "run_answer_as_a_key_reads", "run_seen",
           "runs_as_a_key_reads"]
