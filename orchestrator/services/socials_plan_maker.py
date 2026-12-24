"""PRD-251B Wave 2 (B7; US-B205): a plan's posts are made on their day.

The scheduler leader runs :func:`run_tick` every ``SOCIALS_PLAN_TICK_SECONDS``
(:func:`register`, called by ``services/schedule_reconcile.start_schedule_reconcile``).
For each active plan of a workspace with Socials on, each due slot
(``plans.due_slots``: its make time has come, its time has not, no post holds its key)
is made, at most ``make.max_per_day`` a local day and ``SOCIALS_PLAN_MAX_SLOTS_PER_TICK``
posts a tick, for every workspace together. A slot nothing can be made for (no channel, no
topic) takes none of the tick's places, so it never holds another workspace's posts back:

1. A channel it names must be connected and post its format, and the render it needs
   must fit the workspace's render minutes. Otherwise the slot is skipped and the
   workspace told: never half-made.
2. The next unused topic that suits its format, one pinned to its day first. An empty
   bank skips the slot and tells the workspace, once a day.
3. The claim: a draft with the slot's key (unique per plan), its planned time and the
   plan as its campaign, the topic marked used, committed. A tick that loses the race
   for the slot moves on.
4. The composer writes it, the topic's facts as its claims' sources; the draft takes
   the proposal and the row's channels, then renders (a template) or goes for approval
   (text). Either way it ends in ``needs_approval`` and approvers are told.
   P256-FIX-SOC-2 (F433): a render the template refuses (a field the topic gave no figure
   for, a required photo, a chart not from its report) leaves the post a draft that waits
   for the owner (``service.waits_for_input``): its history says what to fill in, the owner
   is told, linked to the post, and the slot stays its own. Never a silent failed draft.
   P256-FIX-SOC-5 (F437): anything else that stops it is kept and said too (``_held``,
   ``modules/socials/plan_refusals.py``): a render the platform refused fails the draft with
   the reason, any other refusal or a composer failure leaves it waiting for the owner, and a
   post another writer has is left alone; the batch's notice counts both apart.
   19 Nov 2026: before a refused post waits, Auto picks another template of the format and the
   post is rendered with it once (``_another_template``); and no slot of a plan is made while
   the plan's research run is unfinished (``services/socials_research_outcome.py``).
5. Once per plan and day: "Today's posts are ready".

PRD-251C (C1, US-C203): a weekly or monthly plan makes its whole batch once its moment
comes (``modules/socials/batches.py``), each post carrying the batch's key. A slot it cannot
make is skipped and recorded on the plan, so the batch can end; once every slot of a batch
is made or skipped, "Your week is ready" (or month) goes out once, linked to the Queue,
instead of the daily notice.

A slot's work runs in a worker thread on its own session; the composer and the render
start run on the event loop from there, as the routes do (F105).

The plan's visual mix (US-B305, ``modules/socials/plan_visuals.py``): each slot draws its
visual from the mix. AI images or AI footage ask the template's slots for it, each with the
composer's prompt (the render makes them through the workspace's default toolkit, capped and
booked); the library makes a fitting image or video Deliverable the post's media, as the
editor's Library does, and the post goes for approval with no render.
"""
from __future__ import annotations

import functools
import logging
from dataclasses import replace
from datetime import date, datetime, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set, Tuple
from uuid import UUID

import anyio
import sqlalchemy as sa
from sqlalchemy.exc import IntegrityError

from config import config
from core import media_render_quota as render_quota
from core.models.core import DocumentTemplate
from core.models.socials import SocialCampaign, SocialPost, SocialTopic
from core.models.workspaces import Workspace
from core.social_cuts import cut_to_length
from modules.socials import batches, compose, compose_facts, plan_notify, plan_store, plan_visuals, plans, render, service, topics
from modules.socials import plan_refusals, slot_phases, upload_crops
from modules.socials.capabilities import social_channels
from modules.socials.settings import socials_off_reason
from modules.socials.targets import kind_for  # P256-FIX-SOC-4: one choice of kind, an agent's channels too

logger = logging.getLogger(__name__)

PLAN_TICK_JOB_ID = "socials_plan_tick"
PLAN_AGENT = "the plan"
MADE, TAKEN, GONE, NO_TOPIC, SKIPPED, FAILED = "made", "taken", "gone", "no_topic", "skipped", "failed"
WAITS = "waits_for_input"  # P256-FIX-SOC-2: the render refused the post; it waits for the owner as a draft
# P256-FIX-SOC-5: the outcomes after which the slot's batch may be complete, so its notice is checked.
TOUCHES_A_BATCH = (MADE, SKIPPED, WAITS, FAILED)
# The outcomes that took a post's work, so they fill the tick (``SOCIALS_PLAN_MAX_SLOTS_PER_TICK``).
FILLS_THE_TICK = (MADE, WAITS, FAILED)
FILL_IN_NOTE = "Fill in {fields} before rendering."
READY_NOTE = "Made from the plan's content bank: {topic}."
# PRD-299: a topic a server key added (its created_by the key's sdk:<id>) is said in the post's first history line.
KEY_PREFIX = "sdk:"
KEYS_TOPIC_NOTE = "Its topic was added by a server key ({key}), not by a person."
# A fact's source kind (B8) → the post source kind a claim binds to (D7). A note backs no claim.
FACT_SOURCE_KINDS = {"knowledge": "document", "deliverable": "deliverable", "web": "url", "github": "url"}
STILL_FORMATS = ("image", "carousel", "fact_card", "infographic")
# The library's newest Deliverables of the kind a post needs, which a library visual picks from.
LIBRARY_CANDIDATES = 50
_LIBRARY = sa.text(
    """
    SELECT id, title, summary FROM deliverables
     WHERE workspace_id = :workspace_id AND deleted_at IS NULL AND artifact_type = :kind
     ORDER BY created_at DESC LIMIT :limit
    """
)


def _session() -> Any:
    from core.database.database import SessionLocal

    return SessionLocal()


def _posts_api() -> Any:
    from api import socials

    return socials


def _local_today(plan: SocialCampaign, now: datetime) -> date:
    return now.astimezone(plans.zone_of(plan)).date()


def _tell_once(db: Any, plan: SocialCampaign, event: tuple, title: str, now: datetime) -> None:
    """A per-day plan notice, once (the plan remembers the day); committed first."""
    if plan_notify.once_today(plan, event[0], _local_today(plan, now)):
        db.commit()
        plan_notify.notify_plan(plan.workspace_id, plan.id, event, title)


# ── which slots ────────────────────────────────────────────────────────────


def _with_topics(db: Any, plan: SocialCampaign, slots: List[plans.Slot]) -> List[plans.Slot]:
    """``slots`` without those no unused topic of the plan suits, but for the first of each format,
    whose turn tells the workspace so (``_tell_no_topic``): a dry bank costs a tick one slot's
    work, not a month's."""
    unused = topics.unused_topics(db, plan) if slots else []
    kept: List[plans.Slot] = []
    dry: Set[str] = set()
    for slot in slots:
        if not topics.fitting(unused, slot.format, slot.local_date):
            if slot.format in dry:
                continue
            dry.add(slot.format)
        kept.append(slot)
    return kept


def _plan_due(db: Any, plan: SocialCampaign, now: datetime) -> Tuple[List[plans.Slot], List[str]]:
    """The plan's slots to make now, within its daily cap, and (P256-FIX-SOC-5) the taken keys of its
    latest batch when that batch's moment has come and it is not announced yet (``batches.unannounced``),
    from the one read of the plan's taken keys."""
    from services import socials_research_outcome

    workspace = db.get(Workspace, plan.workspace_id)
    if workspace is None or socials_off_reason(workspace) is not None:
        return [], []
    if socials_research_outcome.in_flight(db, plan, now):  # 19 Nov 2026: posts are made from what research finds
        return [], []
    taken = plan_store.taken_keys(db, plan)
    if not batches.is_batched(plan):
        return _with_topics(db, plan, plans.within_daily_cap(plan, plans.due_slots(plan, now, taken), taken)), []
    due = plans.within_daily_cap(plan, batches.due_slots(plan, now, taken), taken)
    return _with_topics(db, plan, due), batches.unannounced(plan, now, taken)


def collect_tick(now: datetime) -> Tuple[List[Tuple[UUID, str]], Dict[UUID, Set[str]]]:
    """Every (plan, slot key) pair due now, earliest first (``run_tick`` stops at a tick's worth); and, per plan,
    the made keys of a batch whose moment came while nothing announced it (P256-FIX-SOC-5): a week
    whose only posts were made early is announced at its own moment."""
    db = _session()
    try:
        due: List[Tuple[datetime, UUID, str]] = []
        unannounced: Dict[UUID, Set[str]] = {}
        for plan in plan_store.active_plans(db):
            slots, made_early = _plan_due(db, plan, now)
            due += [(slot.at, plan.id, slot.key) for slot in slots]
            if made_early:
                unannounced[plan.id] = set(made_early)
        return [(plan_id, key) for _at, plan_id, key in sorted(due)], unannounced
    finally:
        db.close()


def collect_due(now: datetime) -> List[Tuple[UUID, str]]:
    """Every (plan, slot key) pair due now, earliest first."""
    return collect_tick(now)[0]


# ── one slot ───────────────────────────────────────────────────────────────


def slot_targets(db: Any, workspace_id: UUID, slot: plans.Slot) -> List[Dict[str, Any]]:
    """The slot's channels that are connected and post its format (or its row's kind), each with its kind."""
    channels = {channel.toolkit: channel for channel in social_channels(db, workspace_id)}
    found = [(toolkit, kind_for(channels[toolkit], slot.format, slot.kind)) for toolkit in slot.channels if toolkit in channels]
    return [{"toolkit": toolkit, "post_kind": kind, "options": {}} for toolkit, kind in found if kind]


def render_seconds(db: Any, workspace_id: UUID, slot: plans.Slot) -> int:
    """The render minutes the slot's post needs, in seconds: a video's length; stills and text none."""
    if slot.format != "video":
        return 0
    template = db.get(DocumentTemplate, UUID(slot.template_id)) if slot.template_id else None
    if template is None or template.workspace_id != workspace_id or not isinstance(template.blocks, dict):
        return int(slot.length_seconds or config.SOCIALS_RENDER_MAX_DURATION_SECONDS)
    blocks = cut_to_length(template.blocks, slot.length_seconds) if slot.length_seconds else template.blocks
    return render_quota.declared_seconds(blocks, template.format)


def fits_quota(db: Any, workspace: Workspace, seconds: int) -> bool:
    if seconds <= 0:
        return True
    quota = render_quota.render_quota(db, workspace)
    if quota.quota_minutes is None:
        return True
    reserved = render_quota.render_seconds_reserved(db, workspace.id)
    return quota.used_seconds + reserved + seconds <= quota.quota_minutes * 60


def _refusal(db: Any, workspace: Workspace, slot: plans.Slot) -> Optional[str]:
    if not slot_targets(db, workspace.id, slot):
        return f"no connected channel posts a {slot.kind or slot.format} for {', '.join(slot.channels)}"
    if not fits_quota(db, workspace, render_seconds(db, workspace.id, slot)):
        return "this month's render minutes are used up"
    return None


def topic_brief(topic: SocialTopic) -> str:
    lines = [topic.title]
    if topic.angle:
        lines.append(topic.angle)
    lines += [f"- {fact['text']} ({fact['source']['label']})" for fact in topic.facts or [] if isinstance(fact, dict)]
    return "\n".join(lines)


def fact_candidates(topic: SocialTopic, now: datetime) -> List[Dict[str, Any]]:
    """The topic's facts as sources a claim may bind to (a note backs none)."""
    found = []
    for fact in topic.facts or []:
        source = fact.get("source") or {}
        kind = FACT_SOURCE_KINDS.get(source.get("kind"))
        if kind:
            found.append({"kind": kind, "ref": source.get("ref"), "title": source.get("label"), "detail": fact.get("text"), "as_of": now.isoformat()})
    return found


def keys_topic_log(log: Any, topic: SocialTopic) -> Any:
    """The post's history with its first line saying, when a server key added the topic, which key did (a new
    list); as it is for a topic a person or research added."""
    maker = str(topic.created_by or "")
    if not maker.startswith(KEY_PREFIX) or not log:
        return log
    first, *rest = log
    said = " ".join(part for part in (first.get("comment"), KEYS_TOPIC_NOTE.format(key=maker)) if part)
    return [{**first, "comment": said}, *rest]


def claim(db: Any, plan: SocialCampaign, slot: plans.Slot, topic: SocialTopic, now: datetime) -> Optional[SocialPost]:
    """The slot's draft, committed with the topic marked used; ``None`` when another tick holds the slot."""
    post = service.create_draft(
        db, workspace_id=plan.workspace_id, created_by=plan.created_by, title=topic.title, brief=topic_brief(topic),
        format=slot.format, template_id=slot.template_id, length_seconds=slot.length_seconds, agent=PLAN_AGENT,
    )
    post.review_log = keys_topic_log(post.review_log, topic)  # PRD-299: the owner reads a key's topic as one
    post.campaign_id, post.slot_key = plan.id, slot.key
    post.batch_key = batches.batch_key(plan, slot.local_date)  # PRD-251C: None for a daily plan
    service.set_planned_for(post, slot.at, plan.timezone)
    topics.mark_used(topic, post, now)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        return None
    return post


def _propose(db: Any, plan: SocialCampaign, slot: plans.Slot, topic: SocialTopic, now: datetime,
             visual_slots: List[Dict[str, str]], *, instead_of: Optional[str] = None) -> Dict[str, Any]:
    """The composer's proposal for the slot. ``instead_of`` (19 Nov 2026): a template whose render was
    refused; Auto picks another of the format's templates instead (``_another_template``)."""
    from api import socials_compose as compose_api

    chosen = None if instead_of else (UUID(slot.template_id) if slot.template_id else None)
    request = compose_api.ComposeRequest(
        brief=topic_brief(topic)[: compose_api.BRIEF_MAX_CHARS], channels=list(slot.channels), format=slot.format,
        template_id=chosen, length_seconds=None if instead_of else slot.length_seconds,
    )
    context = compose_api.compose_context(db, plan.workspace_id, request)
    if instead_of:
        context = replace(context, templates=tuple(t for t in context.templates if str(t.get("id")) != instead_of))
    context = replace(context, candidates=[*fact_candidates(topic, now), *context.candidates], visual_slots=tuple(visual_slots))
    timeout = float(config.SOCIALS_COMPOSE_TIMEOUT_SECONDS)
    return anyio.from_thread.run(compose.propose, context, compose.llm_factory(plan.workspace_id), timeout)


def _changes(proposal: Mapping[str, Any], slot: plans.Slot) -> Dict[str, Any]:
    changes = {
        "title": proposal.get("title") or None,
        "copy": dict(proposal.get("copy") or {}),  # the composer's shape is the one a save takes (F378)
        "variables": dict(proposal.get("variables") or {}),
        "sources": dict(proposal.get("sources") or {}),
    }
    if slot.template_id is None and proposal.get("template_id"):
        changes["template_id"] = proposal["template_id"]
    return {key: value for key, value in changes.items() if value is not None}


def template_blocks(db: Any, workspace_id: UUID, template_id: Any) -> Optional[Mapping[str, Any]]:
    """The composition of the workspace's template ``template_id``; ``None`` for anything else."""
    template = db.get(DocumentTemplate, UUID(str(template_id))) if template_id else None
    return render.composition_of(template) if template is not None and template.workspace_id == workspace_id else None


def library_media(db: Any, workspace_id: UUID, post_format: str, topic: SocialTopic) -> Optional[Dict[str, Any]]:
    """The edit that makes a library Deliverable fitting the topic the post's media, as the
    editor's Library does; ``None`` when nothing in the library fits."""
    kind = "video" if post_format == "video" else "image"
    rows = db.execute(_LIBRARY, {"workspace_id": workspace_id, "kind": kind, "limit": LIBRARY_CANDIDATES}).mappings().all()
    found = plan_visuals.best_fit(rows, topic.title, topic.angle)
    if found is None:
        return None
    return {"media": {"original": [str(found["id"])]}, "template_id": None, "length_seconds": None, "format": kind}


def _visual_changes(db: Any, plan: SocialCampaign, slot: plans.Slot, topic: SocialTopic, proposal: Mapping[str, Any],
                    visual: str) -> Dict[str, Any]:
    """The edit the slot's visual adds to the composer's: AI-made slots, or a library file."""
    if visual == plan_visuals.TEMPLATES:
        return {}
    if visual == plan_visuals.LIBRARY:
        return library_media(db, plan.workspace_id, slot.format, topic) or {}
    asked = plan_visuals.ai_slots(template_blocks(db, plan.workspace_id, proposal.get("template_id")), visual)
    if not asked:
        return {}
    fallback = plan_visuals.topic_prompt(topic.title, topic.angle)
    return {"footage": plan_visuals.footage_asks(asked, proposal.get("visual_prompts") or {}, fallback, slot.visual_toolkit)}


def _field_labels(db: Any, workspace_id: UUID, post: SocialPost, names: Iterable[str]) -> List[str]:
    """The template fields ``names`` in the owner's words (their labels)."""
    blocks = template_blocks(db, workspace_id, post.template_id) or {}
    schema = blocks.get("variables_schema") if isinstance(blocks.get("variables_schema"), Mapping) else {}
    return [compose_facts.field_label(name, schema.get(name)) for name in names]


def _wait(db: Any, plan: SocialCampaign, post: SocialPost, actor: str, proposal: Mapping[str, Any],
          refused: render.NotRenderable) -> str:
    """The post the render refused, kept a draft that waits for the owner (P256-FIX-SOC-2): the
    history names what to fill in and the composer's questions, and the owner is told. The
    render refuses before it changes anything, so only the history entry is written."""
    fields = _field_labels(db, plan.workspace_id, post, refused.missing)
    labels = fields + ([refused.photo] if refused.photo else [])
    comment = FILL_IN_NOTE.format(fields=", ".join(fields)) if fields else str(refused)
    status, content_hash = post.status, post.content_hash
    service.ask_for_input(post, actor, comment, fields=labels, questions=list(proposal.get("questions") or []),
                          warnings=list(proposal.get("warnings") or []))
    _posts_api()._commit_unchanged(db, post, status=status, content_hash=content_hash)
    plan_notify.notify_post_waiting(plan.workspace_id, post.id, post.title, labels, str(refused))
    return WAITS


def write(db: Any, workspace: Workspace, plan: SocialCampaign, slot: plans.Slot, topic: SocialTopic, post: SocialPost, now: datetime) -> str:
    """The claimed draft written by the composer with the slot's visual, given its channels,
    then rendered or submitted: ``MADE``, or ``WAITS`` when the render refused it (``_wait``)."""
    from api import socials_targets

    posts_api, actor = _posts_api(), plan.created_by
    visual = slot.visual_source or plan_visuals.visual_for(plans.make_settings(plan)["visual_mix"], slot.key)  # PRD-251C US-C302
    known = plan_visuals.ai_slots(template_blocks(db, plan.workspace_id, slot.template_id), visual) if visual in plan_visuals.SLOT_KIND else []
    proposal = _propose(db, plan, slot, topic, now, known)
    changes = {**_changes(proposal, slot), **_visual_changes(db, plan, slot, topic, proposal, visual)}
    anyio.from_thread.run(functools.partial(posts_api.edit_post, db, post, actor, changes, agent=PLAN_AGENT))
    socials_targets.set_post_targets(db, post, actor, slot_targets(db, plan.workspace_id, slot), agent=PLAN_AGENT)
    if post.template_id is None and upload_crops.own_still(post) is None:  # PRD-251C US-C303: a still is cropped
        posts_api.submit_post(db, post, actor, note=READY_NOTE.format(topic=topic.title))
        return MADE
    try:
        anyio.from_thread.run(posts_api.render_post, db, workspace, post, actor)
    except render.NotRenderable as refused:
        retried = _another_template(db, workspace, plan, slot, topic, post, now, visual)
        if retried is None:
            return _wait(db, plan, post, actor, proposal, refused)
        proposal, refused = retried
        if refused is not None:
            return _wait(db, plan, post, actor, proposal, refused)
    return MADE


def _another_template(db: Any, workspace: Workspace, plan: SocialCampaign, slot: plans.Slot, topic: SocialTopic,
                      post: SocialPost, now: datetime,
                      visual: str = plan_visuals.TEMPLATES) -> Optional[Tuple[Dict[str, Any], Optional[render.NotRenderable]]]:
    """19 Nov 2026: a render its template refused (a claim the topic has no fact for, such as a Fact
    card's figure) is tried once more with another template of the format that Auto picks, before
    the post waits for the owner, with the slot's visual asked of the new template's slots. A row
    that names its template keeps it: the owner chose it. ``None`` when no other template was
    picked; else the proposal and the second render's refusal (``None`` when it rendered)."""
    posts_api, actor, refused_id = _posts_api(), plan.created_by, str(post.template_id or "")
    if not refused_id or slot.template_id:
        return None
    proposal = _propose(db, plan, slot, topic, now, [], instead_of=refused_id)
    picked = proposal.get("template_id")
    if not picked or str(picked) == refused_id:
        return None
    asks = _visual_changes(db, plan, slot, topic, proposal, visual) if visual in plan_visuals.SLOT_KIND else {}
    changes = {**_changes(proposal, slot), **asks, "template_id": picked}
    anyio.from_thread.run(functools.partial(posts_api.edit_post, db, post, actor, changes, agent=PLAN_AGENT))
    logger.info("[Socials] plan %s: post %s moved from template %s to %s", plan.id, post.id, refused_id, picked)
    try:
        anyio.from_thread.run(posts_api.render_post, db, workspace, post, actor)
    except render.NotRenderable as again:
        return proposal, again
    return proposal, None


def _skip(db: Any, plan: SocialCampaign, slot: plans.Slot, refusal: str, now: datetime) -> None:
    """A slot the plan cannot make: told once a day. A batch also records it, so it can end."""
    key = batches.batch_key(plan, slot.local_date)
    if key is not None:
        plan.make = batches.with_skip(plan, key, slot.key, refusal, _local_today(plan, now))
        db.commit()
    _tell_once(db, plan, plan_notify.SLOT_SKIPPED, f"{plan.name}: {refusal}", now)


def _make(db: Any, plan_id: UUID, key: str, now: datetime) -> str:
    plan = db.get(SocialCampaign, plan_id)
    slot = plans.slot_for_key(plan, key) if plan is not None and plan.status == plans.ACTIVE else None
    if slot is None or slot.at <= now:
        return GONE
    workspace = db.get(Workspace, plan.workspace_id)
    refusal = _refusal(db, workspace, slot)
    if refusal is not None:
        _skip(db, plan, slot, refusal, now)
        return SKIPPED
    topic = topics.next_topic(db, plan, slot.format, slot.local_date)
    if topic is None:
        _tell_no_topic(db, plan, slot, now)
        return NO_TOPIC
    post = claim(db, plan, slot, topic, now)
    if post is None:
        return TAKEN
    try:
        return write(db, workspace, plan, slot, topic, post, now)
    except Exception as exc:  # noqa: BLE001 — the claimed draft stays for a person; logged, kept and told (_held)
        logger.exception("[Socials] plan %s: the post for slot %s could not be written", plan_id, key)
        return _held(db, plan, post, exc)


def _tell_no_topic(db: Any, plan: SocialCampaign, slot: plans.Slot, now: datetime) -> None:
    """No topic for the slot, told once a day: the bank is empty, or (P256-FIX-SOC-5) none of its
    unused topics suits the slot's format, which the notice names."""
    if topics.unused_topics(db, plan):
        why = slot_phases.NO_TOPIC_WHY.format(format=slot.format)
        _tell_once(db, plan, plan_notify.NO_FITTING_TOPIC, f"{plan.name}: {why}; research again or add one", now)
    else:
        _tell_once(db, plan, plan_notify.BANK_EMPTY, f"{plan.name}: research again or add topics", now)


def _hold(post: SocialPost, actor: str, kind: str, why: str) -> None:
    """The post as the plan leaves it (``plan_refusals``): failed with the platform's refusal, or a
    draft that waits for the owner, saying why."""
    if kind == plan_refusals.REFUSED:
        service.refuse_render(post, actor, why)
    else:
        service.ask_for_input(post, actor, why)


def _held(db: Any, plan: SocialCampaign, post: SocialPost, exc: BaseException) -> str:
    """P256-FIX-SOC-5 (F437): the claimed draft ``write`` could not finish, kept and said why
    (``plan_refusals.held_as``): ``TAKEN`` when another writer has it, ``FAILED`` when the platform
    refused its render, else ``WAITS`` for the owner. Its history says why, in words a person may
    read, and the owner is told, linked to the post. A write that lost a race writes nothing."""
    kind, why = plan_refusals.held_as(exc)
    db.rollback()
    db.refresh(post)
    if kind == plan_refusals.TAKEN or post.status != service.DRAFT:
        return TAKEN  # a draft only: a post that moved on is another writer's
    status, content_hash = post.status, post.content_hash
    _hold(post, plan.created_by, kind, why)
    if not service.claim_unchanged(db, post, status=status, content_hash=content_hash):
        db.rollback()
        return TAKEN
    # Not api.socials._commit_unchanged: its notice fires on entering needs_approval and its job sync is
    # for SCHEDULED posts, and a held post goes DRAFT→FAILED or stays a draft. Route it there if that changes.
    db.commit()
    plan_notify.notify_post_waiting(plan.workspace_id, post.id, post.title, (), why)
    return FAILED if kind == plan_refusals.REFUSED else WAITS


def make_slot(plan_id: UUID, key: str, now: datetime) -> str:
    """Make one slot's post (the module docstring), on its own session. Never raises."""
    db = _session()
    try:
        return _make(db, plan_id, key, now)
    except Exception:  # noqa: BLE001 — one slot never stops the tick; logged
        logger.exception("[Socials] plan %s: slot %s failed", plan_id, key)
        db.rollback()
        return FAILED
    finally:
        db.close()


def tell_ready(made: Mapping[UUID, int], now: datetime) -> None:
    """"Today's posts are ready", once per day for each daily plan (a batch has its own notice)."""
    db = _session()
    try:
        for plan_id, count in made.items():
            plan = db.get(SocialCampaign, plan_id)
            if plan is not None and not batches.is_batched(plan):
                _tell_once(db, plan, plan_notify.READY, f"{plan.name}: {count} waiting for approval", now)
    finally:
        db.close()


def _batch_posts(db: Any, plan: SocialCampaign, key: str) -> List[SocialPost]:
    """The batch's posts, whatever their status (a batch is a month's at most)."""
    return db.query(SocialPost).filter(SocialPost.campaign_id == plan.id, SocialPost.batch_key == key).all()


def _ready_title(plan: SocialCampaign, window: batches.Window, count: int, passed: int, waiting: int = 0,
                 failed: int = 0) -> str:
    """"Countdown: 6 posts for the week of 19 Oct; 1 passed before it could be made; 1 waits for you;
    1 could not render"."""
    title = f"{plan.name}: {count} post{'' if count == 1 else 's'} for {batches.label(plan, window)}"
    if passed:
        title = f"{title}; {passed} passed before {'it' if passed == 1 else 'they'} could be made"
    if waiting:
        title = f"{title}; {waiting} wait{'s' if waiting == 1 else ''} for you"
    if failed:
        title = f"{title}; {failed} could not render"
    return title


def _announce_if_complete(db: Any, plan: SocialCampaign, window: batches.Window, now: datetime) -> None:
    """"Your week is ready", once, when every slot of the batch is made or skipped, and never before
    the batch's moment (P256-FIX-SOC-5: a slot moved earlier is made early, and its week is announced
    at its own moment, counting it). A slot whose time came before the tick made it is recorded as
    skipped then, and the notice names it. The posts that wait for the owner (P256-FIX-SOC-2) and
    those whose render the platform refused are counted apart: the Queue does not list them."""
    if window.moment > now:
        return
    taken = plan_store.taken_keys(db, plan)
    if batches.announced(plan, window.key) or batches.pending(plan, window.key, now, taken):
        return
    passed = [slot.key for slot in batches.passed_unmade(plan, window.key, now, taken)]
    posts = _batch_posts(db, plan, window.key)
    waiting = sum(1 for post in posts if service.waits_for_input(post))
    failed = sum(1 for post in posts if post.status == service.FAILED)
    if not posts and not passed:
        return
    today = _local_today(plan, now)
    if passed:
        plan.make = batches.with_skips(plan, window.key, passed, batches.PASSED_UNMADE, today)
    plan.make = batches.with_record(plan, window.key, {batches.ANNOUNCED: now.isoformat()}, today)
    db.commit()
    event = plan_notify.MONTH_READY if batches.rhythm_of(plan) == plans.MONTHLY else plan_notify.WEEK_READY
    title = _ready_title(plan, window, len(posts) - waiting - failed, len(passed), waiting, failed)
    plan_notify.notify_review(plan.workspace_id, plan.id, event, title)


def announce_batches(touched: Mapping[UUID, Iterable[str]], now: datetime) -> None:
    """Each batch the tick made or skipped slots of, told once it is complete (C1)."""
    db = _session()
    try:
        for plan_id, keys in touched.items():
            plan = db.get(SocialCampaign, plan_id)
            if plan is None or not batches.is_batched(plan):
                continue
            days = {parsed[1] for parsed in (plans.parse_slot_key(key) for key in keys) if parsed}
            windows = {window.key: window for window in (batches.window_of(plan, day) for day in days) if window}
            for window in windows.values():
                _announce_if_complete(db, plan, window, now)
    except Exception:  # noqa: BLE001 — a notice never fails the tick; the next tick tries again
        logger.exception("[Socials] the batch notices could not be sent")
        db.rollback()
    finally:
        db.close()


async def run_tick(now: Optional[datetime] = None) -> Dict[str, int]:
    """One pass over every active plan's due slots, the batches', the evening reminders and the
    weekly notes (PRD-251C), then due research (US-B204)."""
    from services import socials_plan_reminders, socials_plan_research, socials_research_outcome, socials_weekly_notes

    now = now or datetime.now(timezone.utc)
    outcomes: Dict[str, int] = {}
    made: Dict[UUID, int] = {}
    try:
        due, touched = await anyio.to_thread.run_sync(collect_tick, now)  # P256-FIX-SOC-5: early weeks, at their moment
    except Exception:  # noqa: BLE001 — the next tick tries again
        logger.exception("[Socials] the plan tick could not read its due slots")
        return outcomes
    places = int(config.SOCIALS_PLAN_MAX_SLOTS_PER_TICK)
    for plan_id, key in due:
        if places <= 0:
            break
        outcome = await anyio.to_thread.run_sync(make_slot, plan_id, key, now)
        outcomes[outcome] = outcomes.get(outcome, 0) + 1
        if outcome in FILLS_THE_TICK:
            places -= 1
        if outcome == MADE:
            made[plan_id] = made.get(plan_id, 0) + 1
        if outcome in TOUCHES_A_BATCH:  # a post that waits, or failed, is not one waiting for approval
            touched[plan_id] = {*touched.get(plan_id, set()), key}
    if made:
        await anyio.to_thread.run_sync(tell_ready, made, now)
    if touched:
        await anyio.to_thread.run_sync(announce_batches, touched, now)
    outcomes["reminded"] = await anyio.to_thread.run_sync(socials_plan_reminders.remind_due, _session, now)
    outcomes["weekly_notes"] = await anyio.to_thread.run_sync(socials_weekly_notes.send_due, _session, now)
    outcomes["research"] = await anyio.to_thread.run_sync(socials_plan_research.launch_due, now)
    outcomes["research_empty"] = await anyio.to_thread.run_sync(socials_research_outcome.check_finished, _session)
    return outcomes


def register(scheduler: Any) -> bool:
    """The tick on the leader's scheduler; ``False`` when this worker hosts none."""
    if scheduler is None or not getattr(scheduler, "running", False):
        return False
    from apscheduler.triggers.interval import IntervalTrigger

    scheduler.add_job(
        run_tick, IntervalTrigger(seconds=int(config.SOCIALS_PLAN_TICK_SECONDS)), id=PLAN_TICK_JOB_ID,
        replace_existing=True, max_instances=1, coalesce=True,
    )
    logger.info("[Socials] the plan tick runs every %ds", int(config.SOCIALS_PLAN_TICK_SECONDS))
    return True
