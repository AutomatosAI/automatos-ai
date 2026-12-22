"""PRD-299 (the owner's decision, 11 Dec 2026): a Watch never replans or reruns, on its own, work a server key
started. That step waits for a person, whatever the Watch's policy or the workspace's approval policy says.

A Watch's corrective step is taken by the decision step (``services.watch_decider``) on the Watch's own clock,
on no one's turn. On work a person started it is decided as before. On work a server key started:

- **A Mission** (``mission_a_key_started``: its config carries ``started_by``, or ``plan_by_a_key`` because a key
  made or changed its plan, ``services.mission_key_record``). A replan, a reassign or a new agent raises the
  approval a corrective step already raises when the policy asks (``watch_actions._park_action_grant``, the
  grant ``watch_rerun``'s resume runs once a person approves): ``decided_for_the_mission`` turns the policy's
  decision into one that asks, with ``KEY_WORK_REASON`` as the card's reason.
- **A Playbook run** (``run_a_key_started``: ``triggered_by`` is ``api_key``, or its metadata names the key,
  ``core.auth.server_key_gate.KEY_RUN_METADATA``). The Watch's rerun asks too (``decided_for_the_rerun``): its
  grant is the one ``watch_rerun.request_rerun`` already parks on its ask path. A person's own rerun of the same
  run is unchanged. Every copy of such a run (``watch_rerun.create_rerun_execution``) carries the key's mark in
  its metadata (``key_mark_of``), so a Watch's rerun of a rerun asks a person too.
- **A ticket a key filed** (``created_by_type`` ``api_key``). The board's re-run has no approval of its own, so
  the Watch does not act: it reports to a person instead, by the escalation it already raises for a ticket a
  Mission runs (``ticket_a_key_filed``, read in ``watch_actions.run_board_task_action``).

Escalating, scoring and reporting are unchanged: they start no work. Stdlib at import; the rest is imported
where it is used.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

KEY_WORK_POLICY = "a_server_key_started_this_work"
KEY_WORK_REASON = ("A server key started this work, so a Watch's corrective step on it waits for a person, "
                   "whatever the Watch's policy or the workspace's approval policy says.")
KEY_TICKET_HELD = ("A server key filed this ticket, so the Watch does not run it again on its own: a person "
                   "decides whether it runs again.")


def mission_a_key_started(run: Any) -> bool:
    """Whether a server key started the Mission ``run``, or made or changed its plan."""
    from services.mission_key_record import started_by_a_key, waits_for_a_person

    config = getattr(run, "config", None)
    return started_by_a_key(config) or waits_for_a_person(config)


def run_a_key_started(execution: Any) -> bool:
    """Whether a server key started the Playbook run ``execution``."""
    from core.auth.server_key_gate import API_KEY_FILER, KEY_RUN_METADATA

    metadata = getattr(execution, "execution_metadata", None)
    named = isinstance(metadata, Mapping) and bool(metadata.get(KEY_RUN_METADATA))
    return getattr(execution, "triggered_by", None) == API_KEY_FILER or named


def key_mark_of(execution: Any) -> Dict[str, Any]:
    """The mark a copy of the Playbook run ``execution`` carries in its metadata: the key that started it
    (``KEY_RUN_METADATA``, the key's principal, or ``api_key`` for a run that does not name its key) when a
    server key started it or the run it copies; none for any other run."""
    from core.auth.server_key_gate import API_KEY_FILER, KEY_RUN_METADATA

    if not run_a_key_started(execution):
        return {}
    metadata = getattr(execution, "execution_metadata", None)
    named = metadata.get(KEY_RUN_METADATA) if isinstance(metadata, Mapping) else None
    return {KEY_RUN_METADATA: named or API_KEY_FILER}


def ticket_a_key_filed(task: Any) -> Optional[str]:
    """Why the Watch does not re-run the ticket ``task`` on its own (``KEY_TICKET_HELD``) when a server key filed
    it; None for any other ticket."""
    from core.auth.server_key_gate import API_KEY_FILER

    return KEY_TICKET_HELD if getattr(task, "created_by_type", None) == API_KEY_FILER else None


def held_for_a_person(decision: Any) -> Any:
    """``decision`` (an ``ApprovalDecision``) as one that asks a person, with no countdown, a new one."""
    from core.services.approval_policy import ApprovalDecision

    return ApprovalDecision(auto_approve=False, reason=KEY_WORK_REASON, policy=KEY_WORK_POLICY,
                            ceiling=getattr(decision, "ceiling", None),
                            estimated_cost=float(getattr(decision, "estimated_cost", 0.0) or 0.0),
                            countdown_seconds=None)


def decided_for_the_mission(run: Any, decision: Any) -> Any:
    """How a Watch's corrective step on the Mission ``run`` is decided: by ``decision`` (the workspace's policy),
    except that on a Mission a server key started it asks a person (``held_for_a_person``)."""
    return held_for_a_person(decision) if mission_a_key_started(run) else decision


def decided_for_the_rerun(original: Any, by_the_watch: bool, decision: Any) -> Any:
    """How a rerun of the Playbook run ``original`` is decided: by ``decision``, except that a Watch's own rerun
    (``by_the_watch``) of a run a server key started asks a person."""
    return held_for_a_person(decision) if by_the_watch and run_a_key_started(original) else decision


__all__ = [
    "KEY_TICKET_HELD",
    "KEY_WORK_POLICY",
    "KEY_WORK_REASON",
    "decided_for_the_mission",
    "decided_for_the_rerun",
    "held_for_a_person",
    "key_mark_of",
    "mission_a_key_started",
    "run_a_key_started",
    "ticket_a_key_filed",
]
