"""PDLC's front page: what waits for this person, what is happening now, how each app stands, and what was finished this week.

It only reads. The number of queries does not grow with the runs or the apps, and at most ``MOST_RUNS`` open and as many ended
runs are read."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set
from uuid import UUID

from sqlalchemy import func
from sqlalchemy.orm import Session

from core.models.pdlc_apps import PdlcApp
from core.models.pdlc_environments import GUARDRAIL_LIVE, PROMOTION_STATUS_LIVE, PdlcAppEnvironment, PdlcEnvironmentPromotion
from core.models.pdlc_releases import RELEASE_STATUS_RELEASED, PdlcRelease
from core.models.sandbox_sessions import OWNER_KIND_APP_BASELINE, STATUS_ACTIVE, SandboxSession
from core.models.workflow_definitions import ENDED_STATES, OPEN_STATES, WorkflowDefinition, WorkflowRun
from services.pdlc import plain_apps, plain_words
from services.pdlc.app_check import app_tag_of, settings_changed
from services.pdlc.change_facts import at_of, facts_in
from services.pdlc.change_proof import PDLC_WORKFLOW_NAMES
from services.pdlc.change_words import Told, Viewer, apps_in, told
from services.pdlc.plain_text import plain
from services.pdlc.plain_words import APPROVAL, CANNOT_DO, CHECKING, NOT_YET, RELEASE, SAFE, TICKET, UNCLEAR, UNKNOWN

MOST_RUNS = 100
WAITING_SHOWN, CHECKING_SHOWN, FINISHED_SHOWN = 10, 5, 10
STILL_ASKED, THIS_WEEK = timedelta(days=30), timedelta(days=7)
WAITS_FOR_ANOTHER = "Waiting for someone else to approve"
# How the board says that nobody wants a ticket built any more.
_TICKET_IS_OVER = ("done", "cancelled", "closed")
_LAST_RELEASED, _LAST_CHECKED = "Last released", "Last checked"


def home(db: Session, workspace_id: UUID, viewer: Viewer, *, now: Optional[datetime] = None) -> Dict[str, Any]:
    now = now or datetime.now(timezone.utc)
    apps = apps_in(db, workspace_id)
    changes = told(db, workspace_id, _runs(db, workspace_id, now), viewer, apps=apps)
    again = _started_again(changes)
    waiting = sorted((one for one in changes if one.run.id not in again and _waits_for(one, viewer)), key=_at, reverse=True)
    waiting.sort(key=_how_urgent)
    shown = {one.run.id for one in waiting}
    going = [one for one in changes if one.run.id not in shown and (one.said.verdict == CHECKING or _waits_for_another(one, viewer))]
    going.sort(key=_at, reverse=True)
    return {
        "waiting": [one.words for one in waiting[:WAITING_SHOWN]], "waiting_total": len(waiting),
        "checking": [_going_words(one) for one in going[:CHECKING_SHOWN]], "apps": _apps(db, workspace_id, apps, viewer, now),
        "finished": _finished(changes, now),
    }


def _runs(db: Session, workspace_id: UUID, now: datetime) -> List[WorkflowRun]:
    named = db.query(WorkflowDefinition.id).filter(
        WorkflowDefinition.workspace_id == workspace_id, WorkflowDefinition.name.in_(PDLC_WORKFLOW_NAMES))
    base = db.query(WorkflowRun).filter(WorkflowRun.workspace_id == workspace_id, WorkflowRun.definition_id.in_(named))
    going = base.filter(WorkflowRun.state.in_(OPEN_STATES)).order_by(WorkflowRun.started_at.desc(), WorkflowRun.id).limit(MOST_RUNS).all()
    ended = base.filter(WorkflowRun.state.in_(ENDED_STATES), WorkflowRun.ended_at > now - STILL_ASKED).order_by(
        WorkflowRun.ended_at.desc(), WorkflowRun.id).limit(MOST_RUNS).all()
    return [*going, *ended]


def _at(one: Told) -> datetime:
    return datetime.fromisoformat(at_of(one.run))


# --- what waits for this person ------------------------------------------------------------------------------------------------

def _waits_for(one: Told, viewer: Viewer) -> bool:
    """A question that they may answer, or a change of theirs that is not safe and that nobody has dealt with."""
    if viewer.person is None or one.facts.newer_check:
        return False
    if one.reader.card is not None and one.reader.card.no is None:
        return True
    if one.facts.ended_early in (UNCLEAR, CANNOT_DO):
        return one.run.started_by == viewer.person and one.rows.ticket is not None and one.rows.ticket[1] not in _TICKET_IS_OVER
    return one.said.verdict in (NOT_YET, UNKNOWN) and _is_theirs(one, viewer.person)


def _started_again(changes: Sequence[Told]) -> Set[UUID]:
    """The runs of a ticket that a later run of the same ticket takes the place of."""
    ours = sorted((one for one in changes if one.facts.kind == TICKET), key=lambda one: one.run.started_at)
    newest = {_ticket_of(one): one.run.id for one in ours}
    return {one.run.id for one in ours if one.run.state in ENDED_STATES and newest[_ticket_of(one)] != one.run.id}


def _ticket_of(one: Told) -> str:
    return str(facts_in(one.run).get("ticket") or one.run.id)


def _waits_for_another(one: Told, viewer: Viewer) -> bool:
    """A safe change of theirs, that somebody else has to approve."""
    return viewer.person is not None and one.said.verdict == SAFE and one.reader.card is not None and _is_theirs(one, viewer.person)


def _going_words(one: Told) -> Dict[str, Any]:
    return {**one.words, "headline": WAITS_FOR_ANOTHER} if one.said.verdict == SAFE else one.words


def _is_theirs(one: Told, person: int) -> bool:
    app = one.rows.app
    return person in (one.run.started_by, one.rows.maker_id, app.owner_user_id if app is not None else None)


def _how_urgent(one: Told) -> int:
    if one.said.verdict == NOT_YET:
        return 0
    if one.reader.card is not None and one.facts.stage != APPROVAL:
        return 1
    return {UNKNOWN: 2, SAFE: 3}.get(one.said.verdict, 4)


# --- the apps ---------------------------------------------------------------------------------------------------------------------

def _apps(db: Session, workspace_id: UUID, apps: Sequence[PdlcApp], viewer: Viewer, now: datetime) -> List[Dict[str, Any]]:
    if not apps:
        return []
    released, checking = _last_released(db, workspace_id), _being_checked(db, workspace_id, now)
    return [_app(app, released.get(app.id), app_tag_of(app.id) in checking, viewer.may_edit) for app in apps]


def _app(app: PdlcApp, released: Optional[datetime], is_checking: bool, may_edit: bool) -> Dict[str, Any]:
    main = app.main_baseline if isinstance(app.main_baseline, Mapping) else None
    checked_at = str(main["checked_at"]) if main and main.get("checked_at") else None
    at, said = (released.isoformat(), _LAST_RELEASED) if released is not None else (checked_at, _LAST_CHECKED if checked_at else None)
    has_command = bool((app.check_command or "").strip())
    missing = plain_apps.fix_in_settings(main, is_checking=is_checking, has_command=has_command)
    has_changed = missing is not None and settings_changed((main or {}).get("settings"), app)
    fix = plain_apps.CHECK_IT_NOW if has_changed else plain_apps.fix(main, is_checking=is_checking, has_command=has_command)
    return {"id": str(app.id), "name": plain(app.name), "href": f"/pdlc/apps/{app.id}", **plain_apps.app_words(main, is_checking),
            "failing": plain_apps.failing(main), "fix": fix,
            "fix_in_settings": {**missing._asdict(), "changed_since": has_changed} if missing else None,
            "check_again": plain_apps.check_again(may=may_edit, is_checking=is_checking, has_command=has_command),
            "at": at, "at_text": said, "commit": None}


def _last_released(db: Session, workspace_id: UUID) -> Dict[UUID, datetime]:
    """When each app last went out: by a signed release, or to a place that is live."""
    signed = db.query(PdlcRelease.app_id, func.max(PdlcRelease.released_at)).filter(
        PdlcRelease.workspace_id == workspace_id, PdlcRelease.status == RELEASE_STATUS_RELEASED).group_by(PdlcRelease.app_id).all()
    placed = db.query(PdlcEnvironmentPromotion.app_id, func.max(PdlcEnvironmentPromotion.updated_at)).join(
        PdlcAppEnvironment, PdlcAppEnvironment.id == PdlcEnvironmentPromotion.environment_id).filter(
        PdlcEnvironmentPromotion.workspace_id == workspace_id, PdlcEnvironmentPromotion.status == PROMOTION_STATUS_LIVE,
        PdlcAppEnvironment.guardrail_mode == GUARDRAIL_LIVE).group_by(PdlcEnvironmentPromotion.app_id).all()
    found: Dict[UUID, datetime] = {}
    for app_id, at in (*signed, *placed):
        if at is not None:
            found[app_id] = max(at, found.get(app_id, at))
    return found


def _being_checked(db: Session, workspace_id: UUID, now: datetime) -> Set[str]:
    """The apps whose main version is being checked now, as their check's name begins (``app_check``)."""
    rows = db.query(SandboxSession.task_id).filter(
        SandboxSession.workspace_id == workspace_id, SandboxSession.owner_kind == OWNER_KIND_APP_BASELINE, SandboxSession.status == STATUS_ACTIVE,
        SandboxSession.active_exec_job_id.isnot(None), SandboxSession.expires_at > now).limit(MOST_RUNS).all()
    return {"-".join(str(task).split("-")[:2]) for (task,) in rows}


# --- this week -------------------------------------------------------------------------------------------------------------------------

def _finished(changes: Sequence[Told], now: datetime) -> List[Dict[str, str]]:
    """One line for each change, about the last thing that happened to it. A release and the change it releases are one line."""
    lines: Dict[UUID, Dict[str, str]] = {}
    for one in sorted(changes, key=lambda each: each.facts.kind == RELEASE):
        said = plain_words.finished_line(one.facts, plain(one.rows.app.name) if one.rows.app is not None else None)
        at = _finished_at(one)
        about = one.rows.source.id if one.rows.source is not None else one.run.id
        if said is not None and at > now - THIS_WEEK and about not in lines:
            lines[about] = {"text": said, "at": at.isoformat(), "href": one.words["href"]}
    return sorted(lines.values(), key=lambda line: datetime.fromisoformat(line["at"]), reverse=True)[:FINISHED_SHOWN]


def _finished_at(one: Told) -> datetime:
    release = one.rows.release
    if release is not None and one.facts.release in plain_words.RELEASE_WORDS:
        at = release.rolled_back_at or release.released_at
        if at is not None:
            return at
    return datetime.fromisoformat(one.facts.sent_back.at) if one.facts.sent_back is not None else _at(one)


__all__ = ["home"]
