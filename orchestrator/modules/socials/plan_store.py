"""PRD-251B Wave 2 (US-B202, US-B208): plans in the database.

Create, update, pause, resume and end a plan (a ``social_campaigns`` row of kind
``plan``); read its slots in a window with what was made for each; move or skip a
planned slot (``slot_overrides``). Every read is scoped to the workspace. Nothing here
commits: the caller (the api, the make tick) owns the transaction.

P256-FIX-SOC-5 (F436): a slot also says why it is empty (``slot_phases``): its phase, why, and
the batch that makes it. :func:`slot_facts` reads what a phase needs once per request.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence
from uuid import UUID

from sqlalchemy import func

from core.models.socials import SocialCampaign, SocialPost, SocialTopic
from core.models.workspaces import Workspace
from modules.socials import batches, campaigns, plans, slot_phases, topics
from modules.socials.service import SocialsError
from modules.socials.settings import socials_off_reason
from modules.socials.template_gallery import gallery

# PRD-299 Wave 4: the longest slot key a move names, and why a made slot is not moved here.
SLOT_KEY_MAX_CHARS = 160
SLOT_KEY_TOO_LONG = "slot_key is too long"
SLOT_POST_MADE = "This slot's post is made: move the post instead"
# What a status change may come from (B6): an ended plan stays ended.
STATUS_FROM = {
    plans.PAUSED: (plans.ACTIVE,),
    plans.ACTIVE: (plans.PAUSED,),
    plans.ENDED: (plans.ACTIVE, plans.PAUSED),
}


class SlotKeyTooLong(plans.InvalidPlan):
    """A slot key longer than any slot's (422)."""


class SlotPostMade(SocialsError):
    """The slot's post is made already: it moves with the post (409)."""


def templates_of(db: Any, workspace_id: UUID) -> Dict[str, plans.TemplateInfo]:
    """The workspace's social templates a cadence row may name: format and declared lengths."""
    return {entry["id"]: (entry["format"], list(entry["durations"])) for entry in gallery(db, workspace_id)}


def get_plan(db: Any, workspace_id: UUID, plan_id: UUID) -> Optional[SocialCampaign]:
    return (
        db.query(SocialCampaign)
        .filter(SocialCampaign.id == plan_id, SocialCampaign.workspace_id == workspace_id, SocialCampaign.kind == plans.PLAN)
        .first()
    )


def require_plan(db: Any, workspace_id: UUID, plan_id: UUID) -> SocialCampaign:
    plan = get_plan(db, workspace_id, plan_id)
    if plan is None:
        raise plans.PlanNotFound(str(plan_id))
    return plan


def list_plans(db: Any, workspace_id: UUID) -> List[SocialCampaign]:
    return (
        db.query(SocialCampaign)
        .filter(SocialCampaign.workspace_id == workspace_id, SocialCampaign.kind == plans.PLAN)
        .order_by(SocialCampaign.created_at.desc())
        .all()
    )


def plans_with_counts(db: Any, workspace_id: UUID) -> List[Dict[str, Any]]:
    """The workspace's plans, newest first, each as its row gives it with ``bank`` ({topics, unused}):
    what ``GET /api/socials/plans`` and ``platform_list_social_plans`` answer (PRD-299 Wave 4)."""
    rows = list_plans(db, workspace_id)
    counts = bank_counts(db, [plan.id for plan in rows])
    return [{**plan.to_dict(), "bank": counts.get(plan.id, {"topics": 0, "unused": 0})} for plan in rows]


def active_plans(db: Any) -> List[SocialCampaign]:
    """Every active plan of every workspace: the make tick's list."""
    return db.query(SocialCampaign).filter(SocialCampaign.kind == plans.PLAN, SocialCampaign.status == plans.ACTIVE).all()


def _apply(plan: SocialCampaign, fields: Mapping[str, Any], templates: Mapping[str, plans.TemplateInfo]) -> None:
    for key in ("research", "make", "sources"):  # a save changes what it sends; the rest, and the records, stay
        if isinstance(fields.get(key), Mapping):
            fields = {**fields, key: {**(getattr(plan, key) or {}), **fields[key]}}
    clean = plans.validate_fields(fields, templates)
    starts = fields.get("starts_on", plan.starts_on)
    ends = fields.get("ends_on", plan.ends_on)
    if "starts_on" in fields or "ends_on" in fields:
        clean["starts_on"], clean["ends_on"] = plans.validate_dates(starts, ends)
    if "name" in fields:
        clean["name"] = campaigns.validate_name(fields["name"])
    if "approval_mode" in fields:
        clean["approval_mode"] = campaigns.validate_mode(fields["approval_mode"])
    for key, value in clean.items():
        setattr(plan, key, value)


def create_plan(db: Any, *, workspace_id: UUID, created_by: str, fields: Mapping[str, Any]) -> SocialCampaign:
    """A new active plan from ``fields`` (name, dates, timezone and cadence required); not committed."""
    missing = [key for key in ("name", "starts_on", "ends_on", "timezone", "cadence") if fields.get(key) in (None, "", [])]
    if missing:
        raise plans.InvalidPlan(f"a plan needs {', '.join(missing)}")
    plan = SocialCampaign(
        workspace_id=workspace_id, created_by=created_by, name="", kind=plans.PLAN, status=plans.ACTIVE,
        approval_mode=campaigns.PER_POST, approved_hash_set=[],
        sources=plans.validate_sources(None), make=_new_make(fields),
        research=plans.validate_research(None),
        late_policy=plans.SKIP, slot_overrides={},
    )
    _apply(plan, fields, templates_of(db, workspace_id))
    make = plans.make_settings(plan)
    if make["rhythm"] == plans.WEEKLY and "day" not in _sent(fields, "research"):  # PRD-251C US-C207
        plan.research = {**(plan.research or {}), "day": plans.day_before(make["batch_day"])}
    db.add(plan)
    db.flush()
    return plan


def _sent(fields: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = fields.get(key)
    return value if isinstance(value, Mapping) else {}


def _new_make(fields: Mapping[str, Any]) -> Dict[str, Any]:
    """A new plan's ``make`` before what it sends: the week's batch on Sunday at 17:00 (O1, O3),
    or PRD-251B's defaults (made each morning) when it asks to be daily."""
    daily = _sent(fields, "make").get("rhythm") == plans.DAILY
    return plans.validate_make({"rhythm": plans.DAILY} if daily else plans.NEW_PLAN_MAKE)


def _research_follows(plan: SocialCampaign, fields: Mapping[str, Any], batch_day: str, research_day: str) -> None:
    """PRD-251C (C4, US-C207): a weekly plan whose research ran the day before its batch day
    keeps doing so when the batch day moves, unless this save chose another research day."""
    make = plans.make_settings(plan)
    if make["rhythm"] != plans.WEEKLY or make["batch_day"] == batch_day or research_day != plans.day_before(batch_day):
        return
    if _sent(fields, "research").get("day", research_day) == research_day:
        plan.research = {**(plan.research or {}), "day": plans.day_before(make["batch_day"])}


def update_plan(db: Any, plan: SocialCampaign, fields: Mapping[str, Any]) -> SocialCampaign:
    """``plan`` with ``fields`` changed, each checked; an ended plan is read-only."""
    if plan.status == plans.ENDED:
        raise plans.InvalidPlan("an ended plan cannot change")
    batch_day, research_day = plans.make_settings(plan)["batch_day"], plans.validate_research(plan.research)["day"]
    _apply(plan, fields, templates_of(db, plan.workspace_id))
    _research_follows(plan, fields, batch_day, research_day)
    return plan


def set_status(plan: SocialCampaign, status: str) -> SocialCampaign:
    """Pause, resume or end (B6). A move the plan cannot make is refused (422)."""
    if plan.status not in STATUS_FROM.get(status, ()):
        raise plans.InvalidPlan(f"a {plan.status} plan cannot become {status}")
    plan.status = status
    return plan


def delete_plan(db: Any, plan: SocialCampaign) -> int:
    """Delete ``plan`` and its content bank (3 Oct 2026, Gerard: "no way to delete plans").
    The posts it made stay as ordinary posts, unlinked from it (no plan, no slot) and each
    deleted on its own, as the posts of a deleted campaign stay. How many posts it kept."""
    kept = (
        db.query(SocialPost)
        .filter(SocialPost.campaign_id == plan.id)
        .update({SocialPost.campaign_id: None, SocialPost.slot_key: None}, synchronize_session=False)
    )
    db.query(SocialTopic).filter(SocialTopic.campaign_id == plan.id).delete(synchronize_session=False)
    db.delete(plan)
    return int(kept or 0)


def made_posts(db: Any, plan: SocialCampaign, keys: Optional[Sequence[str]] = None) -> Dict[str, SocialPost]:
    """The plan's posts made for a slot, by slot key (``keys`` narrows the read)."""
    query = db.query(SocialPost).filter(SocialPost.campaign_id == plan.id, SocialPost.slot_key.isnot(None))
    if keys is not None:
        if not keys:
            return {}
        query = query.filter(SocialPost.slot_key.in_(list(keys)))
    return {post.slot_key: post for post in query.all()}


def taken_keys(db: Any, plan: SocialCampaign) -> set:
    return {key for (key,) in db.query(SocialPost.slot_key).filter(SocialPost.campaign_id == plan.id, SocialPost.slot_key.isnot(None))}


def pinned_topics(db: Any, plan: SocialCampaign) -> Dict[str, SocialTopic]:
    """The plan's unused topics pinned to a day, by that day (ISO)."""
    rows = (
        db.query(SocialTopic)
        .filter(SocialTopic.campaign_id == plan.id, SocialTopic.pinned_on.isnot(None), SocialTopic.used_at.is_(None))
        .order_by(SocialTopic.created_at)
        .all()
    )
    pinned: Dict[str, SocialTopic] = {}
    for topic in rows:
        pinned.setdefault(topic.pinned_on.isoformat(), topic)
    return pinned


def _post_summary(post: SocialPost) -> Dict[str, Any]:
    moment = post.scheduled_for or post.planned_for
    return {"id": str(post.id), "title": post.title, "status": post.status, "at": moment.isoformat() if moment else None}


def _last_made(db: Any, plan: SocialCampaign) -> Dict[Optional[str], datetime]:
    """When the plan last made a post of each batch (a daily plan's under ``None``), as UTC."""
    rows = (
        db.query(SocialPost.batch_key, func.max(SocialPost.created_at))
        .filter(SocialPost.campaign_id == plan.id, SocialPost.slot_key.isnot(None))
        .group_by(SocialPost.batch_key)
        .all()
    )
    return {key: batches.as_utc(at) for key, at in rows if at is not None}


def slot_facts(db: Any, plan: SocialCampaign) -> slot_phases.SlotFacts:
    """What the plan's slot phases read, once: whether Socials is on, the slots its posts hold, its
    unused topics and when each batch last made a post (P256-FIX-SOC-5)."""
    return slot_phases.SlotFacts(
        socials_off=socials_off_reason(db.get(Workspace, plan.workspace_id)),
        taken=frozenset(taken_keys(db, plan)),
        unused=tuple(topics.unused_topics(db, plan)),
        last_made=_last_made(db, plan),
    )


def plan_slots(db: Any, plan: SocialCampaign, start: datetime, end: datetime, now: datetime,
               facts: Optional[slot_phases.SlotFacts] = None,
               read_history: slot_phases.HistoryReader = None) -> List[Dict[str, Any]]:
    """The plan's slots in [start, end): each ``planned`` (no post yet, with the topic
    pinned to its day, if any) or ``made`` (with its post), and (P256-FIX-SOC-5) its ``phase``,
    ``why`` and ``batch`` at ``now`` (``slot_phases.slot_phase``; ``facts`` when the caller read
    them already; ``read_history``, PRD-299, how this turn reads a made post's history, as stored
    when None). ``state`` stays made or planned."""
    slots = plans.expand_slots(plan, start, end)
    made = made_posts(db, plan, [slot.key for slot in slots])
    pinned = pinned_topics(db, plan)
    facts = facts if facts is not None else slot_facts(db, plan)
    rows = []
    for slot in slots:
        post = made.get(slot.key)
        topic = pinned.get(slot.local_date.isoformat())
        phase, why, batch = slot_phases.slot_phase(plan, slot, now, post, facts, read_history)
        rows.append({
            **slot.to_dict(),
            "state": "made" if post is not None else "planned",
            "post": _post_summary(post) if post is not None else None,
            "topic": {"id": str(topic.id), "title": topic.title} if topic is not None and post is None else None,
            "phase": phase, "why": why, "batch": batch,
        })
    return rows


def move_slot(plan: SocialCampaign, key: str, *, to: Optional[datetime], skip: bool) -> Dict[str, Any]:
    """Move a planned slot to ``to`` or skip it (B208): ``slot_overrides`` holds it; the
    cadence is untouched. A move stays within MAX_MOVE_DAYS of the slot's own time."""
    slot = plans.slot_for_key(plan, key)
    if slot is None and not (plan.slot_overrides or {}).get(key, {}).get("skip"):
        raise plans.InvalidPlan("no planned slot has that key")
    overrides = dict(plan.slot_overrides or {})
    if skip:
        overrides[key] = {"skip": True}
    elif to is None:
        overrides.pop(key, None)
    else:
        if to.tzinfo is None:
            raise plans.InvalidPlan("to must carry a timezone")
        original = plans.local_to_utc(*_key_day_clock(key), plans.zone_of(plan))
        if abs(to.astimezone(timezone.utc) - original).days > plans.MAX_MOVE_DAYS:
            raise plans.InvalidPlan(f"a slot moves at most {plans.MAX_MOVE_DAYS} days")
        overrides[key] = {"to": to.astimezone(timezone.utc).isoformat()}
    plan.slot_overrides = overrides
    moved = plans.slot_for_key(plan, key)
    return {"key": key, "skipped": moved is None, "slot": moved.to_dict() if moved else None}


def move_planned_slot(db: Any, plan: SocialCampaign, key: str, *, to: Optional[datetime], skip: bool) -> Dict[str, Any]:
    """Move, put back or skip the planned slot ``key`` (:func:`move_slot`), after the two checks the slot
    route and ``platform_move_social_plan_slot`` both make: a key no slot has the length of
    (:class:`SlotKeyTooLong`), and a slot whose post is made, which moves with its post
    (:class:`SlotPostMade`). Not committed."""
    if len(key) > SLOT_KEY_MAX_CHARS:
        raise SlotKeyTooLong(SLOT_KEY_TOO_LONG)
    if made_posts(db, plan, [key]):
        raise SlotPostMade(SLOT_POST_MADE)
    return move_slot(plan, key, to=to, skip=skip)


def _key_day_clock(key: str):
    _row, day, clock = plans.parse_slot_key(key)
    return day, clock


def bank_counts(db: Any, plan_ids: Sequence[UUID]) -> Dict[UUID, Dict[str, int]]:
    """Per plan: its topics and how many are unused."""
    if not plan_ids:
        return {}
    rows = (
        db.query(SocialTopic.campaign_id, func.count(SocialTopic.id), func.count(SocialTopic.used_at))
        .filter(SocialTopic.campaign_id.in_(list(plan_ids)))
        .group_by(SocialTopic.campaign_id)
        .all()
    )
    return {plan_id: {"topics": total, "unused": total - used} for plan_id, total, used in rows}
