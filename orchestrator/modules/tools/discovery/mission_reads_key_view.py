"""PRD-299 wave 4: what a server key holding missions:read reads of a Mission's events, its archive and the
Mission numbers (``platform_list_mission_events``, ``platform_list_archived_missions``,
``platform_get_archived_mission``, ``platform_get_mission_stats``).

Built on what a key reads of a live Mission (``mission_key_view``): the goal, the plan's steps and their order,
each step's own record. What a Mission keeps about a person is not a key's (PRD 5.4 R3):

- ``created_by``, on an archived Mission's row and in its snapshot;
- the snapshot's ``run.config`` (the owner's settings, the chat it reported to and that chat's messages), a
  plan's ``user_notes``, each step's ``input_context`` (the match preview and chat context) and
  ``output_metadata``, and each event's raw ``payload``;
- an event's ``actor_id`` unless its actor is an agent, the coordinator, the scheduler, the reconciler or a key
  (``ACTORS_NAMED``): a person's actor id is their sign-in id;
- an event's ``stop_detail`` as written: its texts quote a person (who cancelled, a rejection's words) or the
  owner's budget (W2). A key reads one fixed sentence instead (R1): a step that waits for a person's check, or
  that the Mission stopped;
- an archived step's ``failure_detail`` as written: it quotes who cancelled it, a rejection's words, a path or
  a provider's error. A key reads one fixed sentence instead (R1), as for a stop detail. (A live step's error
  in ``platform_get_mission`` is wave 2's, read as stored, ``mission_key_view``.)

An agent's name in the Mission numbers' ``top_agents`` is ``agents:read``'s (R2): without it a key reads the
agent's id alone. Every other turn reads the handler's answer as it is.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

ACTORS_NAMED = frozenset({"agent", "coordinator", "scheduler", "reconciler", "api_key"})
EVENT_FIELDS = ("id", "event_type", "actor_type", "old_state", "new_state", "task_id", "created_at")
ARCHIVE_FIELDS = ("id", "original_run_id", "goal", "state", "created_at", "completed_at", "archived_at")
WAITS_FOR_A_CHECK = "A step waits for a person's check."
STOPPED = "The Mission stopped. What it said is not given to a key."
STEP_FAILED = "The step failed. What it said is not given to a key."
RESULT_CHARS = 500
STOP_DETAIL = "stop_detail"


def _stop_detail(event: Mapping[str, Any]) -> Optional[str]:
    """The stop detail an event carries: its own field, or its payload's (an archived event's)."""
    if STOP_DETAIL in event:
        return event.get(STOP_DETAIL)
    payload = event.get("payload")
    return payload.get(STOP_DETAIL) if isinstance(payload, Mapping) else None


def event_seen(event: Mapping[str, Any]) -> Dict[str, Any]:
    """One event as a key reads it (see the module)."""
    from core.services.ticket_reasons import WAITING_FOR_YOUR_CHECK

    seen = {field: event.get(field) for field in EVENT_FIELDS}
    seen["actor_id"] = event.get("actor_id") if event.get("actor_type") in ACTORS_NAMED else None
    detail = _stop_detail(event)
    if detail:
        seen[STOP_DETAIL] = WAITS_FOR_A_CHECK if str(detail).startswith(WAITING_FOR_YOUR_CHECK) else STOPPED
    else:
        seen[STOP_DETAIL] = None
    return seen


def events_seen(events: List[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    return [event_seen(event) for event in events]


def archive_listed_seen(row: Mapping[str, Any]) -> Dict[str, Any]:
    """One row of the archive list as a key reads it: never who started the Mission."""
    return {key: value for key, value in row.items() if key != "created_by"}


def _step_seen(step: Mapping[str, Any]) -> Dict[str, Any]:
    """An archived step as ``platform_get_mission`` gives a live one to a key, its error as one fixed sentence."""
    output = step.get("output")
    return {"id": step.get("id"), "title": step.get("title"), "state": step.get("state"),
            "agent_role": step.get("agent_role"), "sequence": step.get("sequence_number"),
            "result_summary": str(output)[:RESULT_CHARS] if output else None,
            "error": STEP_FAILED if step.get("failure_detail") else None, "tokens_used": step.get("tokens_used")}


def archived_seen(found: Mapping[str, Any]) -> Dict[str, Any]:
    """An archived Mission as a key reads it (see the module): its row, the plan's steps and order, each step
    as a live one reads, and its events."""
    from modules.tools.discovery.mission_key_view import plan_seen

    data = found.get("archive_data") if isinstance(found.get("archive_data"), Mapping) else {}
    run = data.get("run") if isinstance(data.get("run"), Mapping) else {}
    return {**{field: found.get(field) for field in ARCHIVE_FIELDS}, "plan": plan_seen(run.get("plan")),
            "tasks": [_step_seen(step) for step in data.get("tasks") or [] if isinstance(step, Mapping)],
            "events": events_seen([event for event in data.get("events") or [] if isinstance(event, Mapping)])}


def stats_seen(stats: Mapping[str, Any]) -> Dict[str, Any]:
    """The Mission numbers as a key reads them: an agent's name only for a key that also holds
    ``agents:read``."""
    from core.auth.scopes import AGENTS_READ
    from core.security.surface import key_reads

    if key_reads(AGENTS_READ):
        return dict(stats)
    agents = [{key: value for key, value in agent.items() if key != "agent_name"}
              for agent in stats.get("top_agents") or []]
    return {**stats, "top_agents": agents}


__all__ = ["ACTORS_NAMED", "STEP_FAILED", "STOPPED", "WAITS_FOR_A_CHECK", "archive_listed_seen", "archived_seen",
           "event_seen", "events_seen", "stats_seen"]
