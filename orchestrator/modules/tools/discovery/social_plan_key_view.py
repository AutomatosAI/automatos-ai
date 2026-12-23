"""PRD-299 Wave 4 (socials): what a server key reads of a Socials plan and its content bank (rules R1, R3, R5).

A plan row records people: ``created_by`` and ``approved_by`` hold a member's sign-in id or email (R3). Its
``sources``, ``make`` and ``research`` are stored JSON whose settings are documented (``modules/socials/plans.py``
``validate_*``), and ``make`` also keeps what the make tick recorded (its notices and batches). So, on a server
key's turn:

- a plan (``platform_list_social_plans``, and the plan a create, update or status change answers) is its row with
  no ``created_by`` and no ``approved_by``, its ``sources``, ``make`` and ``research`` read by their documented names
  (R5): the switches, notes and never-say list; the make settings without the tick's records; the research
  settings and its last run's time and id;
- a bank topic (``platform_get_social_plan``'s bank, the topic an update answers) gives no ``created_by``, and says
  whether this key added it (``added_by_this_key``): what the key's own topic writes need;
- a research run that cannot start reads as one fixed sentence (R1), never the stored reason.

Every other turn reads each as the handler gives it, and a bank row as ``bank_row`` gives it.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Mapping

PERSON_FIELDS = ("created_by", "approved_by")
ADDED_BY_THIS_KEY = "added_by_this_key"
RESEARCH_NOT_STARTED = ("Research could not start in this workspace now, so nothing ran. A person sets research up "
                        "on the plan's page in Studio.")


def _key_turn() -> bool:
    from core.security.surface import server_key_turn

    return server_key_turn()


def _the_keys_principal() -> Any:
    from core.security.surface import server_key_principal

    return server_key_principal()


def _read(check: Callable[[Any], Dict[str, Any]], value: Any) -> Dict[str, Any]:
    """``value`` as ``check`` reads it; its defaults when what is stored cannot be read."""
    from modules.socials.plans import InvalidPlan

    try:
        return check(value)
    except InvalidPlan:
        return check(None)


def _documented(row: Mapping[str, Any]) -> Dict[str, Any]:
    """A plan row's three settings blobs by their documented names (R5)."""
    from modules.socials import plans

    make = _read(plans.validate_make, row.get("make"))
    return {
        "sources": _read(plans.validate_sources, row.get("sources")),
        "make": {key: value for key, value in make.items() if key not in plans.MAKE_RECORD_KEYS},
        "research": _read(plans.validate_research, row.get("research")),
    }


def plan_as_a_key_reads(row: Mapping[str, Any]) -> Dict[str, Any]:
    """A plan row (a new dict) as a key reads it: no person, its settings by their documented names."""
    kept = {key: value for key, value in row.items() if key not in PERSON_FIELDS}
    return {**kept, **_documented(row)}


def plan_for_this_turn(row: Mapping[str, Any]) -> Dict[str, Any]:
    """A plan row as this turn reads it: a key's as ``plan_as_a_key_reads``; every other turn's whole."""
    return plan_as_a_key_reads(row) if _key_turn() else dict(row)


def plans_for_this_turn(rows: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    return [plan_for_this_turn(row) for row in rows]


def bank_row(topic: Any) -> Dict[str, Any]:
    """One topic of a plan's bank as ``platform_get_social_plan`` gives it: its id, title, angle, formats, whether a
    post used it (and which), how many facts it holds and the day it is pinned to; on a key's turn also whether
    this key added it. Never who added it."""
    row = {
        "id": str(topic.id), "title": topic.title, "angle": topic.angle, "formats": list(topic.formats or []),
        "used": topic.used_at is not None, "used_post_id": str(topic.used_post_id) if topic.used_post_id else None,
        "facts": len(topic.facts or []), "pinned_on": topic.pinned_on.isoformat() if topic.pinned_on else None,
    }
    if _key_turn():
        row[ADDED_BY_THIS_KEY] = bool(topic.created_by) and topic.created_by == _the_keys_principal()
    return row


def topic_for_this_turn(row: Mapping[str, Any]) -> Dict[str, Any]:
    """A topic's whole row (``SocialTopic.to_dict``) as this turn reads it: on a key's turn with no ``created_by``
    and with ``added_by_this_key``; every other turn's whole."""
    if not _key_turn():
        return dict(row)
    kept = {key: value for key, value in row.items() if key != "created_by"}
    return {**kept, ADDED_BY_THIS_KEY: bool(row.get("created_by")) and row.get("created_by") == _the_keys_principal()}


def research_refusal_for_this_turn(reason: str) -> str:
    """Why research could not start, as this turn reads it: one fixed sentence to a key (R1)."""
    return RESEARCH_NOT_STARTED if _key_turn() else reason


__all__ = ["ADDED_BY_THIS_KEY", "PERSON_FIELDS", "RESEARCH_NOT_STARTED", "bank_row", "plan_as_a_key_reads",
           "plan_for_this_turn", "plans_for_this_turn", "research_refusal_for_this_turn", "topic_for_this_turn"]
