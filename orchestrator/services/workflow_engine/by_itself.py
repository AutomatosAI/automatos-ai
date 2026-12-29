"""PRD-320 US-402 and US-403: turn on what the file says starts a workflow, and off again.

The file only says what could start it. A person turns that on, and each run starts in that person's name. So it stops when they may no
longer start runs, and neither they nor whoever saved the version counts as another person in its approvals. It goes with the version that
runs: when a later one starts at another time, that is when it starts. When a later one starts in another way, or makes changes outside that
are not those of the version it was turned on for, it has to be turned on again: nobody's name goes on what they never saw."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Mapping, Optional, Tuple
from uuid import UUID

from sqlalchemy import or_
from sqlalchemy.orm import Session

from config import config
from core import editions
from core.credentials.encryption import get_encryption_service
from core.models.core import BoardTask
from core.models.workflow_definitions import WorkflowDefinition, WorkflowStart, WorkflowVersion
from core.workspaces.audit import AuditService
from services.workflow_engine import confirm, people, store, webhook_profiles
from services.workflow_engine.checks import checks_to_read
from services.workflow_engine.format import starting, times
from services.workflow_engine.format.spec import Body
from services.workflow_engine.marks import FILED_BY, KEY, STEP_CARD
from services.workflow_engine.origin import module_is_off

MAY_START, MANAGE = "playbooks:execute", "workspace:manage"
SECRET_PREFIX, SECRET_BYTES = "whsec_", 32
LOST, LOST_KEPT = "lost", timedelta(days=7)  # in ``seen``: the tickets whose run could not start
NOT_IN_THIS_EDITION = "This edition starts no work because something came in from outside or moved on the board. A time can start it, or a person."
ALERTS_NOT_IN_THIS_EDITION = "Alert-triggered workflows are disabled on this install."
NONE_RUNS = "No version of this workflow may run yet."
HAS_LEFT = "Whoever turned it on has left, or may no longer start runs. Someone else has to turn it on."
ANOTHER_WAY = "The version that runs starts in another way than what was turned on. It has to be turned on again."
BY_HAND_NOW = "The version that runs is started only by a person now, so nothing starts it by itself. This can be turned off."
DOES_ELSE = ("Version {version} makes changes outside, and is not the one that was turned on. Its runs would be in the name of whoever turned "
             "that on, so somebody has to look at it and turn it on again.")
ONLY_WHEN = ("at", "zone")  # what a later version may say otherwise with nobody asked
Starts = Mapping[str, Any]


class CannotTurnItOn(ValueError):
    """It was not turned on. The message says why."""


class NotOn(LookupError):
    """Nothing starts this workflow by itself."""


def on(db: Session, definition_id: UUID, *, lock: bool = False) -> Optional[WorkflowStart]:
    query = db.query(WorkflowStart).filter(WorkflowStart.definition_id == definition_id, WorkflowStart.turned_off_at.is_(None))
    return (query.with_for_update().populate_existing() if lock else query).first()


def starts_of(db: Session, found: WorkflowDefinition) -> Tuple[Optional[WorkflowVersion], Starts]:
    """The version that runs, and what its file says starts it."""
    runs = store.may_run(db, found)
    return runs, store.body_of(runs)["starts"] if runs else {"by": starting.HAND}


def still_lost(row: WorkflowStart, now: datetime) -> List[Mapping[str, Any]]:
    """The tickets whose run could not start, the latest last. Their work is not done, whatever another ticket's run did since."""
    return [lost for lost in row.seen.get(LOST, []) if datetime.fromisoformat(lost["at"]) > now - LOST_KEPT]


def _not_done(db: Session, definition_id: UUID, now: datetime) -> List[Mapping[str, Any]]:
    """The tickets that the last start could not begin a run for. Turning it on again does not do their work."""
    last = db.query(WorkflowStart).filter(WorkflowStart.definition_id == definition_id).order_by(WorkflowStart.turned_on_at.desc()).first()
    return still_lost(last, now) if last else []


def forbidden(sort: str) -> bool:
    if sort == starting.ALERT:
        return not editions.current().allows_internal_alert_triggers
    return sort in starting.OUTSIDE and not editions.current().allows_autonomous_webhook_triggers


def _resolve_webhook_secret(
    starts: Starts,
    *,
    supplied_secret: Optional[str],
    signature_profile: Optional[str],
) -> Tuple[str, str, Optional[str]]:
    """Return ``(profile, secret_to_store, secret_to_show_once)``. Never echoes a supplied secret."""
    profile = signature_profile or starts.get("profile") or webhook_profiles.STANDARD_WEBHOOKS
    if profile not in webhook_profiles.ALL_PROFILES:
        raise CannotTurnItOn(f"Unknown signature profile: {profile!r}.")
    if supplied_secret is not None:
        try:
            webhook_profiles.validate_secret(profile, supplied_secret)
        except ValueError as problem:
            raise CannotTurnItOn(str(problem)) from problem
        return profile, supplied_secret, None
    generated = webhook_profiles.generate_secret(profile)
    if generated is None:
        minimum = webhook_profiles.min_secret_length(profile)
        raise CannotTurnItOn(f"Supply a signing secret of at least {minimum} characters for {profile}.")
    return profile, generated, generated


def _build_event_filter(starts: Starts) -> Optional[Dict[str, Any]]:
    if starts["by"] == starting.EVENT:
        return {
            "source": "connector" if starts["connection"] in ("github", "slack", "gitlab") else "composio",
            "connection": starts["connection"],
            "event": starts["event"],
            **({"filter": starts["filter"]} if "filter" in starts else {}),
        }
    if starts["by"] == starting.ALERT:
        return {
            "source": "alert",
            "severity": list(starts["severity"]),
            **({"alertname": list(starts["alertname"])} if "alertname" in starts else {}),
        }
    return None


def turn_on(
    db: Session,
    workspace_id: UUID,
    definition_id: UUID,
    *,
    by: int,
    secret: Optional[str] = None,
    signature_profile: Optional[str] = None,
) -> Tuple[WorkflowStart, Optional[str]]:
    """The row, and for an auto-generated webhook secret, its value shown this once."""
    found, now = store.definition(db, workspace_id, definition_id, lock=True), datetime.now(timezone.utc)
    if (why := why_not(db, found, by)) is not None:
        raise CannotTurnItOn(why)
    (runs, starts), before = starts_of(db, found), on(db, definition_id, lock=True)
    if before is not None:
        if what_stops_it(db, before, starts) is None:
            raise CannotTurnItOn("It is on already.")
        _off(db, found, before, by, now)
    profile, to_store, shown_once = (
        _resolve_webhook_secret(starts, supplied_secret=secret, signature_profile=signature_profile)
        if starts["by"] == starting.WEBHOOK
        else (webhook_profiles.STANDARD_WEBHOOKS, None, None)
    )
    before_it = {**seen(db, workspace_id, starts["column"]), LOST: _not_done(db, definition_id, now)} if starts["by"] == starting.TICKET else {}
    no_poll = starts["by"] in (starting.WEBHOOK, starting.EVENT, starting.ALERT)
    made = WorkflowStart(
        workspace_id=workspace_id, definition_id=definition_id, sort=starts["by"], version=runs.version, turned_on_by=by, turned_on_at=now, looked_at=now,
        look_again_at=None if no_poll else now, seen=before_it,
        signature_profile=profile,
        event_filter=_build_event_filter(starts),
        secret_encrypted=get_encryption_service().encrypt(to_store) if to_store else None)
    db.add(made)
    db.flush()
    _audit(db, found, made, "workflow_start:turned_on", by, starts)
    return made, shown_once


def _require_webhook_start(db: Session, workspace_id: UUID, definition_id: UUID) -> Tuple[WorkflowDefinition, WorkflowStart]:
    found = store.definition(db, workspace_id, definition_id, lock=True)
    row = on(db, definition_id, lock=True)
    if row is None or row.sort != starting.WEBHOOK:
        raise NotOn("No webhook trigger is turned on for this workflow.")
    return found, row


def set_webhook_secret(
    db: Session,
    workspace_id: UUID,
    definition_id: UUID,
    *,
    by: int,
    secret: str,
    signature_profile: Optional[str] = None,
) -> WorkflowStart:
    """Replace the webhook signing secret with a user-supplied secret and clear any grace window."""
    found, row = _require_webhook_start(db, workspace_id, definition_id)
    profile = signature_profile or row.signature_profile or webhook_profiles.STANDARD_WEBHOOKS
    try:
        webhook_profiles.validate_secret(profile, secret)
    except ValueError as problem:
        raise CannotTurnItOn(str(problem)) from problem
    row.signature_profile = profile
    row.secret_encrypted = get_encryption_service().encrypt(secret)
    row.previous_secret_encrypted = None
    row.previous_secret_expires_at = None
    db.flush()
    AuditService(db).add(
        found.workspace_id, by, "workflow_start:secret_set", resource_type="workflow", resource_id=found.id,
        resource_name=found.title, details={"start": str(row.id), "signature_profile": profile},
    )
    return row


def rotate_webhook_secret(
    db: Session,
    workspace_id: UUID,
    definition_id: UUID,
    *,
    by: int,
    secret: Optional[str] = None,
    grace_minutes: int = 0,
) -> Tuple[WorkflowStart, Optional[str]]:
    """Rotate the webhook secret with an optional grace window (0..1440 min). Returns ``(row, shown_once)``."""
    if not 0 <= int(grace_minutes) <= 1440:
        raise CannotTurnItOn("grace_minutes must be between 0 and 1440.")
    found, row = _require_webhook_start(db, workspace_id, definition_id)
    profile = row.signature_profile or webhook_profiles.STANDARD_WEBHOOKS
    _, to_store, shown_once = _resolve_webhook_secret(
        {"profile": profile}, supplied_secret=secret, signature_profile=profile,
    )
    now = datetime.now(timezone.utc)
    if grace_minutes > 0 and row.secret_encrypted:
        row.previous_secret_encrypted = row.secret_encrypted
        row.previous_secret_expires_at = now + timedelta(minutes=int(grace_minutes))
    else:
        row.previous_secret_encrypted = None
        row.previous_secret_expires_at = None
    row.secret_encrypted = get_encryption_service().encrypt(to_store)
    db.flush()
    AuditService(db).add(
        found.workspace_id, by, "workflow_start:secret_rotated", resource_type="workflow", resource_id=found.id,
        resource_name=found.title, details={"start": str(row.id), "signature_profile": profile, "grace_minutes": int(grace_minutes)},
    )
    return row, shown_once


def why_not(db: Session, found: WorkflowDefinition, person: Optional[int]) -> Optional[str]:
    """Why this person may not turn it on now, apart from its being on already."""
    runs, starts = starts_of(db, found)
    if found.archived_at is not None:
        return f"{found.title} is archived. Restore it first."
    if runs is None:
        return NONE_RUNS
    if (off := module_is_off(db, found)) is not None:
        return off
    if starts["by"] == starting.HAND:
        return "Its file says that a person starts it, so there is nothing to turn on."
    if forbidden(starts["by"]):
        return ALERTS_NOT_IN_THIS_EDITION if starts["by"] == starting.ALERT else NOT_IN_THIS_EDITION
    if not _may(db, found.workspace_id, person, starts["by"]):
        return "Only an owner or admin can let another system start runs." if starts["by"] == starting.WEBHOOK else "Only someone who may start runs can turn it on."
    return None


def turn_off(db: Session, workspace_id: UUID, definition_id: UUID, *, by: int) -> WorkflowStart:
    found = store.definition(db, workspace_id, definition_id, lock=True)
    row = on(db, definition_id, lock=True)
    if row is None:
        raise NotOn("Nothing starts it by itself, so there is nothing to turn off.")
    return _off(db, found, row, by, datetime.now(timezone.utc))


def turn_off_with(db: Session, found: WorkflowDefinition, *, by: Optional[int]) -> None:
    """When the workflow itself is archived, or its module is turned off."""
    if (row := on(db, found.id, lock=True)) is not None:
        _off(db, found, row, by, datetime.now(timezone.utc))


def _off(db: Session, found: WorkflowDefinition, row: WorkflowStart, by: Optional[int], now: datetime) -> WorkflowStart:
    row.turned_off_at, row.turned_off_by, row.look_again_at = now, by, None
    row.secret_encrypted = None
    row.previous_secret_encrypted = None
    row.previous_secret_expires_at = None
    db.flush()
    _audit(db, found, row, "workflow_start:turned_off", by, None)
    return row


def _audit(db: Session, found: WorkflowDefinition, row: WorkflowStart, action: str, by: Optional[int], starts: Optional[Starts]) -> None:
    AuditService(db).add(found.workspace_id, by, action, resource_type="workflow", resource_id=found.id, resource_name=found.title,
                         details={"start": str(row.id), "sort": row.sort, "turned_on_by": row.turned_on_by, **({"starts": dict(starts)} if starts else {})})


def _may(db: Session, workspace_id: UUID, person: Optional[int], sort: str) -> bool:
    """Asked when it is turned on, and again at each start: whoever keeps the secret may not outlast their right to have it."""
    needs = MANAGE if sort == starting.WEBHOOK else MAY_START
    return person is not None and people.People(people.members_of(db, workspace_id), {}).may(person, needs)


def seen(db: Session, workspace_id: UUID, column: str) -> Dict[str, Any]:
    """The tickets that are in a column now. What a run put on the board is not work that came in: its own card, the card of a Mission's
    step, and a ticket that a workflow filed. Otherwise a workflow with an agent step would start itself for ever."""
    rows = db.query(BoardTask.id).filter(
        BoardTask.workspace_id == workspace_id, BoardTask.status == column, BoardTask.source_type.notin_((FILED_BY, STEP_CARD)),
        or_(BoardTask.planning_data.is_(None), ~BoardTask.planning_data.has_key(KEY))).order_by(BoardTask.id)
    return {"column": column, "tickets": [row.id for row in rows]}


# --- for the screen ----------------------------------------------------------------------------------------------------------------

def _replay_retention_days() -> int:
    if not editions.current().allows_autonomous_webhook_triggers:
        return 0
    return max(0, int(config.WORKFLOW_WEBHOOK_REPLAY_DAYS))


def _trigger_meta(starts: Starts) -> Tuple[Optional[str], Optional[str], Optional[List[str]]]:
    by = starts.get("by")
    if by == starting.EVENT:
        conn = str(starts.get("connection") or "")
        src = "connector" if conn.lower() in ("github", "slack", "gitlab") else "composio"
        return src, str(starts.get("event") or "") or None, None
    if by == starting.ALERT:
        sev = [str(s) for s in (starts.get("severity") or ())] or None
        return "alert", None, sev
    return None, None, None


def list_triggers(db: Session, workspace_id: UUID) -> List[Dict[str, Any]]:
    """Return trigger summary rows for all active workflows in ``workspace_id``."""
    defs = store.definitions(db, workspace_id, archived=False)
    out: List[Dict[str, Any]] = []
    for defn in defs:
        starts, row = starts_of(db, defn)[1], on(db, defn.id)
        problem = what_stops_it(db, row, starts) if row else None
        source, event_type, _ = _trigger_meta(starts)
        is_wh = starts["by"] == starting.WEBHOOK or (row is not None and row.sort == starting.WEBHOOK)
        profile = (row.signature_profile if row and row.sort == starting.WEBHOOK else starts.get("profile")) if is_wh else None
        if is_wh and not profile:
            profile = webhook_profiles.STANDARD_WEBHOOKS
        out.append({
            "definition_id": str(defn.id),
            "name": defn.name,
            "title": defn.title,
            "sort": starts["by"],
            "on": row is not None and problem is None,
            "says": starting.in_words(starts),
            "source": source,
            "event_type": event_type,
            "signature_profile": profile,
            "address": f"/api/workflow-calls/{row.id}" if row and row.sort == starting.WEBHOOK else None,
            "problem": problem,
        })
    return out


def view(db: Session, found: WorkflowDefinition, viewer: Optional[int]) -> Optional[Dict[str, Any]]:
    """What starts it by itself: whether that is on, since when and through whom, and why it started nothing. None when only a person does."""
    starts, row = starts_of(db, found)[1], on(db, found.id)
    if starts["by"] == starting.HAND and row is None:
        return None
    refused, problem, now = why_not(db, found, viewer), what_stops_it(db, row, starts) if row else None, datetime.now(timezone.utc)
    is_webhook = starts["by"] == starting.WEBHOOK or (row is not None and row.sort == starting.WEBHOOK)
    profile = (row.signature_profile if row and row.sort == starting.WEBHOOK else starts.get("profile")) if is_webhook else None
    if is_webhook and not profile:
        profile = webhook_profiles.STANDARD_WEBHOOKS
    grace_at = row.previous_secret_expires_at if row and row.previous_secret_expires_at and row.previous_secret_expires_at > now else None
    source, event_type, severity = _trigger_meta(starts)
    return {
        "sort": starts["by"], "says": starting.in_words(starts), "on": row is not None and problem is None, "problem": problem,
        "last_problem": {"why": row.problem, "at": row.problem_at} if row and row.problem else None,
        "lost": [{"why": one["why"], "at": one["at"]} for one in still_lost(row, now)] if row else [],
        "turned_on_by": people.name_of(db, row.turned_on_by) if row else None, "turned_on_at": row.turned_on_at if row else None,
        "next": times.following(starts["at"], starts["zone"], now).at if row and not problem and starts["by"] == starting.SCHEDULE else None,
        "address": f"/api/workflow-calls/{row.id}" if row and row.sort == starting.WEBHOOK else None,
        "signature_profile": profile,
        "secret_configured": bool(row and row.secret_encrypted) if is_webhook else False,
        "grace_expires_at": grace_at.isoformat() if grace_at else None,
        "replay_retention_days": _replay_retention_days(),
        "source": source,
        "event_type": event_type,
        "severity": severity,
        "can_turn_on": refused is None and (row is None or problem is not None), "why_not": refused, "can_turn_off": row is not None,
    }


def what_stops_it(db: Session, row: WorkflowStart, starts: Starts) -> Optional[str]:
    """Why one that is on starts nothing any more."""
    if row.sort != starts["by"]:
        return BY_HAND_NOW if starts["by"] == starting.HAND else ANOTHER_WAY
    if forbidden(row.sort):
        return NOT_IN_THIS_EDITION
    found = store.definition(db, row.workspace_id, row.definition_id)
    if (off := module_is_off(db, found)) is not None:
        return off
    return _does_something_else(db, found, row) if _may(db, row.workspace_id, row.turned_on_by, row.sort) else HAS_LEFT


def _does_something_else(db: Session, found: WorkflowDefinition, row: WorkflowStart) -> Optional[str]:
    runs = store.may_run(db, found)
    if runs is None or runs.version == row.version:
        return None
    now = store.body_of(runs)
    same = _apart_from_when(now) == _apart_from_when(store.body_of(store.version(db, found, row.version)))
    return None if same or not confirm.changes_outside(now, checks_to_read(db, found.workspace_id)) else DOES_ELSE.format(version=runs.version)


def _apart_from_when(body: Body) -> Mapping[str, Any]:
    return {**body, "starts": {word: value for word, value in body["starts"].items() if word not in ONLY_WHEN}}
