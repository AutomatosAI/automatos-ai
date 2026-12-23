"""PRD-299 Wave 4 (socials): what the card for a Socials plan action's call names, and what it says will happen.

A card names what a call acts on (F091) from the ids it carries (``subject_targets.resolve_targets``); a plan's
and a topic's ids are not rows it looks up, so the plan actions' cards are given their names here:

- ``platform_create_social_plan``: the new plan by the name the call gives it, its dates and timezone, each
  cadence row (format, channels, days and time, and the row's own visual source and toolkit), how it makes its
  posts (its rhythm, its visual mix and its daily cap) and when its weekly research runs;
- ``platform_update_social_plan``: the stored plan by its name and id, each field the call changes with its new
  value (cut to ``CHANGE_SHOWN`` characters), and that the save sets research up in a workspace that never had it;
- ``platform_set_social_plan_status``: the plan, and whether it is paused, resumed (its timed posts and research
  start again) or ended for good;
- ``platform_delete_social_plan``: the plan, how many topics its bank loses and how many posts stay, unlinked;
- ``platform_run_social_plan_research``: the plan, and that one research run starts now on the workspace's model;
- ``platform_delete_social_topic``: the topic by its title, its plan, and whether a post used it.

A plan or topic the call names that is not the workspace's is missing: nobody is asked about it.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from modules.tools.discovery.social_plan_refs import plan_and_topic, plan_named

logger = logging.getLogger(__name__)

Targets = Tuple[List[Any], List[Any]]

CREATE, UPDATE = "platform_create_social_plan", "platform_update_social_plan"
STATUS, DELETE = "platform_set_social_plan_status", "platform_delete_social_plan"
RESEARCH, DELETE_TOPIC = "platform_run_social_plan_research", "platform_delete_social_topic"
PLAN_ID, TOPIC_ID = "plan_id", "topic_id"
PLAN, NEW_PLAN, TOPIC = "Socials plan", "new Socials plan", "topic"
SHOWN = 80  # characters of a name or a said value on the card (subject_targets.NAME_CHARS)
WHAT_HAPPENS = {
    "paused": "pauses it: no posts are made and no research runs until it is resumed",
    "active": "resumes it: its timed posts and weekly research start again",
    "ended": "ends it for good: it makes nothing more and cannot be resumed",
}
RESEARCH_NOW = "starts one research run now, which uses the workspace's model"
NO_RESEARCH = "no weekly research"
WEEKLY_RESEARCH = "researches weekly on {day} at {time}"
DATES = "runs {starts} to {ends}, {zone}"
ROW = "{format} to {channels} on {days} at {time}"
ROW_VISUAL = ", its visuals from {source}"
ROW_TOOLKIT = " made with {toolkit}"
MAKES = "makes its posts {rhythm}, visuals from {mix}"
PER_DAY = ", at most {most} a day"
CHANGE = "changes {field} to {value}"
CHANGE_SHOWN = 240  # characters of one changed field and its new value on the card
NOTHING_CHANGES = "changes nothing"
SETS_UP_RESEARCH = ("sets research up in this workspace, which never had it: installs the research Playbook and its "
                    "weekly timer")
DELETED = "deletes it and the {topics} topics of its bank; its {posts} posts stay as ordinary posts, unlinked"
USED, UNUSED = "a post was made from it", "no post was made from it"
COULD_NOT_NAME = "What this call acts on could not be read, so nothing was asked or done. Try again."


def _target(param: str, ident: Any, noun: str, name: Optional[str] = None, label: Optional[str] = None,
            why: Optional[str] = None) -> Any:
    from modules.tools.execution.subject_targets import Target

    return Target(param, ident, noun, str(name)[:SHOWN] if name is not None else None, label, why)


def _said(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return ", ".join(str(item)[:SHOWN] for item in value)
    return str(value)[:SHOWN]


def _scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _value(value: Any) -> str:
    """A value the call sends, as the card says it: an object's keys with their values, a list's items."""
    if isinstance(value, Mapping):
        return ", ".join(f"{key} {_inner(item)}" for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return ", ".join(_inner(item) for item in value)
    return _scalar(value)


def _inner(value: Any) -> str:
    return f"({_value(value)})" if isinstance(value, (Mapping, list, tuple)) else _scalar(value)


def _plan(db: Any, ws: Any, params: Mapping[str, Any]) -> Tuple[Any, Targets]:
    plan, problem = plan_named(db, ws, params.get(PLAN_ID))
    if problem:
        return None, ([], [_target(PLAN_ID, params.get(PLAN_ID), PLAN, why=problem)])
    return plan, ([_target(PLAN_ID, plan.id, PLAN, plan.name, f"{PLAN} {plan.id}")], [])


def _with(found: Targets, label: str, param: str) -> Targets:
    return [*found[0], _target(param, None, param, label=label)], found[1]


def _new_make(params: Mapping[str, Any]) -> Dict[str, Any]:
    """A new plan's make settings: what the call sends over what the plan store gives a new plan."""
    from modules.socials import plans

    sent = params.get("make") if isinstance(params.get("make"), Mapping) else {}
    base = {"rhythm": plans.DAILY} if sent.get("rhythm") == plans.DAILY else plans.NEW_PLAN_MAKE
    return plans.validate_make({**base, **sent})


def _make_line(params: Mapping[str, Any]) -> str:
    """How a new plan makes its posts: its rhythm, where its visuals come from (AI images and footage spend
    credits) and its daily cap."""
    make = _new_make(params)
    mix = ", ".join(f"{source} {share}%" for source, share in make["visual_mix"].items())
    most = make["max_per_day"]
    return MAKES.format(rhythm=make["rhythm"], mix=mix) + (PER_DAY.format(most=most) if most else "")


def _research_line(params: Mapping[str, Any]) -> str:
    """When a new plan's weekly research runs: what the call says, else what the plan store gives a new plan (a
    weekly plan researches the day before its batch day)."""
    from modules.socials import plans

    sent = params.get("research") if isinstance(params.get("research"), Mapping) else {}
    make = _new_make(params)
    research = plans.validate_research(sent)
    if not research["enabled"]:
        return NO_RESEARCH
    day = sent.get("day") or (plans.day_before(make["batch_day"]) if make["rhythm"] == plans.WEEKLY else research["day"])
    return WEEKLY_RESEARCH.format(day=day, time=research["time"])


def _row_line(row: Any) -> str:
    """A cadence row as the card says it, with the row's own visual source and toolkit when it names one."""
    row = row if isinstance(row, Mapping) else {}
    line = ROW.format(format=_said(row.get("format")), channels=_said(row.get("channels") or []),
                      days=_said(row.get("days") or []), time=_said(row.get("time")))
    visual = row.get("visual") if isinstance(row.get("visual"), Mapping) else {}
    if visual.get("source"):
        line += ROW_VISUAL.format(source=_said(visual["source"]))
        line += ROW_TOOLKIT.format(toolkit=_said(visual["toolkit"])) if visual.get("toolkit") else ""
    return line


def _change_line(field: str, value: Any) -> str:
    """One field a change sends and its new value, cut to ``CHANGE_SHOWN`` characters."""
    rows = field == "cadence" and isinstance(value, list)
    said = "; ".join(f"posts {_row_line(row)}" for row in value) if rows else _value(value)
    return CHANGE.format(field=field, value=said)[:CHANGE_SHOWN]


def _create(db: Any, ws: Any, params: Mapping[str, Any]) -> Targets:
    name = str(params.get("name") or "").strip()
    found = [_target("name", None, NEW_PLAN, name, NEW_PLAN),
             _target("dates", None, "dates", label=DATES.format(starts=_said(params.get("starts_on")),
                                                                ends=_said(params.get("ends_on")),
                                                                zone=_said(params.get("timezone"))))]
    rows = params.get("cadence") if isinstance(params.get("cadence"), list) else []
    found += [_target("cadence", n, "cadence row", label=f"posts {_row_line(row)}") for n, row in enumerate(rows)]
    return [*found, _target("make", None, "make", label=_make_line(params)),
            _target("research", None, "research", label=_research_line(params))], []


def _update(db: Any, ws: Any, params: Mapping[str, Any]) -> Targets:
    from modules.tools.discovery.social_plan_key_writes import plan_fields, sets_up_research

    plan, named = _plan(db, ws, params)
    if plan is None:
        return named
    changed = sorted(plan_fields(params).items())
    found = [_target(field, None, field, label=_change_line(field, value)) for field, value in changed] or [
        _target("changes", None, "changes", label=NOTHING_CHANGES)]
    setup = [_target("research_setup", None, "research", label=SETS_UP_RESEARCH)] if sets_up_research(db, ws) else []
    return [*named[0], *found, *setup], named[1]


def _status(db: Any, ws: Any, params: Mapping[str, Any]) -> Targets:
    plan, named = _plan(db, ws, params)
    what = WHAT_HAPPENS.get(str(params.get("status")))
    return _with(named, what, "status") if plan and what else named


def _delete(db: Any, ws: Any, params: Mapping[str, Any]) -> Targets:
    from sqlalchemy import func

    from core.models.socials import SocialPost
    from modules.socials import plan_store

    plan, named = _plan(db, ws, params)
    if plan is None:
        return named
    topics = plan_store.bank_counts(db, [plan.id]).get(plan.id, {}).get("topics", 0)
    posts = db.query(func.count(SocialPost.id)).filter(SocialPost.campaign_id == plan.id).scalar() or 0
    return _with(named, DELETED.format(topics=topics, posts=posts), "deletes")


def _research(db: Any, ws: Any, params: Mapping[str, Any]) -> Targets:
    plan, named = _plan(db, ws, params)
    return _with(named, RESEARCH_NOW, "research") if plan else named


def _delete_topic(db: Any, ws: Any, params: Mapping[str, Any]) -> Targets:
    plan, topic, problem = plan_and_topic(db, ws, dict(params))
    if problem:
        param = TOPIC_ID if plan is not None else PLAN_ID
        return [], [_target(param, params.get(param), TOPIC if plan is not None else PLAN, why=problem)]
    return [_target(TOPIC_ID, topic.id, TOPIC, topic.title, f"{TOPIC} {topic.id}"),
            _target(PLAN_ID, plan.id, PLAN, plan.name, f"{PLAN} {plan.id}"),
            _target("used", None, "used", label=USED if topic.used_at is not None else UNUSED)], []


NAMERS: Dict[str, Callable[[Any, Any, Mapping[str, Any]], Targets]] = {
    CREATE: _create, UPDATE: _update, STATUS: _status, DELETE: _delete, RESEARCH: _research,
    DELETE_TOPIC: _delete_topic,
}


def plan_card_targets(db: Any, workspace_id: Any, action: Optional[str], params: Any) -> Targets:
    """``(found, missing)`` for the card of ``action``'s call (the module); ([], []) for every other action and
    for a call whose parameters are not an object. A card that cannot name what it asks about is not raised."""
    namer = NAMERS.get(action or "")
    if namer is None or not isinstance(params, Mapping):
        return [], []
    try:
        return namer(db, workspace_id, params)
    except Exception:  # noqa: BLE001 — logged; a card that cannot name what it asks about is not raised
        logger.exception("[social-plan-cards] could not name what a %s call acts on; nothing asked", action)
        return [], [_target("", None, "item", why=COULD_NOT_NAME)]


__all__ = ["CHANGE_SHOWN", "COULD_NOT_NAME", "NAMERS", "SETS_UP_RESEARCH", "plan_card_targets"]
