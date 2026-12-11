"""PRD-299 US-103: a Mission as platform_get_mission and platform_list_missions give it to a server key
holding missions:read.

A Mission's goal, plan, steps and results are the workspace's, and a key reads them as the owner does. What
a Mission keeps about a person is not a key's:

- ``created_by``: the person who started it (their sign-in id, or on the local edition their email);
- ``config``: the owner's settings for it (auto-approve, check each step with me, the staffing they named),
  the chat it reports to and that chat's recent messages, and where it was started from;
- a replan's ``user_notes`` in ``plan``: the person's own words. The key reads the plan's current steps and
  their order (``tasks``, ``dependencies``), the shape every replan keeps.

A step's result and error are the step's own record, and the key reads them as stored. A step parked on a
question to the owner (PRD-229's ladder) can carry that question there. Studio shows a Mission's steps to
every member of the workspace, and every workspace role reads Questions (PRD-292), so the question is not
kept by a person. Reading it is not answering it: no key answers a question (PRD-299 D3).

A Mission's cards are the board's (tasks:read): ``card_numbers`` numbers them only for a key that holds it.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping

PLAN_KEYS = ("tasks", "dependencies")


def plan_seen(plan: Any) -> Dict[str, Any]:
    """The plan's steps and their order, without anything a person wrote into it."""
    return {key: plan[key] for key in PLAN_KEYS if isinstance(plan, Mapping) and key in plan}


def mission_seen(run: Any, task_details: List[Mapping[str, Any]]) -> Dict[str, Any]:
    """The Mission as a key holding missions:read reads it (see the module)."""
    return {
        "id": run.id,
        "goal": run.goal,
        "state": run.state,
        "plan": plan_seen(run.plan),
        "created_at": str(run.created_at) if run.created_at else None,
        "completed_at": str(run.completed_at) if run.completed_at else None,
        "tasks": [dict(detail) for detail in task_details],
    }


def listed_seen(row: Mapping[str, Any]) -> Dict[str, Any]:
    """One row of platform_list_missions as a key reads it: never who started the Mission."""
    return {key: value for key, value in row.items() if key != "created_by"}


__all__ = ["listed_seen", "mission_seen", "plan_seen"]
