"""PRD-321 Wave 3B (US-303): Linking releases, rollbacks, and incidents ("After").

Provides:
* Best-effort automatic matching of new incident rooms and alert tasks to recent releases
  within a 24h window by image digest, commit SHA (12..40 hex), service labels, repo, or app name.
* Explicit workspace-scoped link/unlink operations with full audit logging.
* One-click "What changed?" context lookup (``get_incident_change_context``) giving any incident
  room or board ticket direct links to ``/pdlc/changes/{run_id}`` with approvals, signers, and tests.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple
from uuid import UUID

from sqlalchemy import func, or_
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from core.models.approval_grants import SUBJECT_WORKFLOW_STEP, ApprovalGrant, GrantStatus
from core.models.core import BoardTask, Chat
from core.models.pdlc_apps import PdlcApp
from core.models.pdlc_releases import (
    INCIDENT_LINK_KIND_AUTO,
    INCIDENT_LINK_KIND_MANUAL,
    RELEASE_STATUS_RELEASED,
    RELEASE_STATUS_RELEASING,
    RELEASE_STATUS_ROLLED_BACK,
    RELEASE_STATUS_WATCHING,
    PdlcIncidentLink,
    PdlcRelease,
)
from core.models.rooms import CHAT_KIND_ROOM, ROOM_KIND_PRODUCT
from core.models.workflow_definitions import WorkflowRun
from core.workspaces.audit import AuditService
from services.pdlc.release_state import read_release_live_state, signed_by_names
from services.workflow_engine import cards, people

logger = logging.getLogger(__name__)

DEFAULT_AUTO_LINK_WINDOW_HOURS = 24
MAX_RECENT_RELEASES = 200
_HEX_RE = re.compile(r"(?<![0-9a-f])[0-9a-f]{12,40}(?![0-9a-f])")
_AUTO_LINKABLE_RELEASE_STATUSES = (
    RELEASE_STATUS_RELEASING,
    RELEASE_STATUS_WATCHING,
    RELEASE_STATUS_RELEASED,
    RELEASE_STATUS_ROLLED_BACK,
)
_CHECK_STEP_IDS = (
    "check", "final-check", "check-v3", "check-rv3",
    "check-v2", "check-rv2", "check-v1", "check-r2", "check-r1",
)


class IncidentLinkError(ValueError):
    """Raised when an incident link request is invalid."""


class IncidentLinkNotFoundError(IncidentLinkError):
    """Raised when a referenced release, room, ticket, or link does not exist in the workspace."""


def _extract_signals(text_signals: Sequence[str], labels: Sequence[str]) -> Tuple[str, Set[str], Set[str]]:
    lower_text = "\n".join(str(s) for s in text_signals if s).lower()
    label_set = {str(lbl or "").strip().lower() for lbl in labels if str(lbl or "").strip()}
    hex_candidates = set(_HEX_RE.findall(lower_text))
    return lower_text, label_set, hex_candidates


def _matches_candidate(candidate: str, lower_text: str, label_set: Set[str]) -> bool:
    cand = candidate.strip().lower()
    if not cand:
        return False
    if cand in label_set:
        return True
    if len(cand) < 3:
        return False
    return re.search(rf"(?<![a-z0-9_/-]){re.escape(cand)}(?![a-z0-9_/-])", lower_text) is not None


def _match_release_artifact(release: PdlcRelease, lower_text: str, hex_candidates: Set[str]) -> Optional[str]:
    digest = (release.image_digest or "").strip().lower()
    if digest and digest in lower_text:
        return f"image_digest:{digest[:19]}"
    commit = (release.commit_sha or "").strip().lower()
    if commit and any(commit.startswith(cand) for cand in hex_candidates):
        return f"commit:{commit[:12]}"
    return None


def _match_release(
    release: PdlcRelease,
    app: PdlcApp,
    *,
    lower_text: str,
    label_set: Set[str],
    hex_candidates: Set[str],
) -> Optional[str]:
    artifact = _match_release_artifact(release, lower_text, hex_candidates)
    if artifact is not None:
        return artifact
    for raw_label in app.service_labels or ():
        lbl = str(raw_label or "").strip()
        if lbl and _matches_candidate(lbl, lower_text, label_set):
            return f"service_label:{lbl}"
    repo = (app.repository or "").strip()
    repo_short = repo.split("/", 1)[1] if "/" in repo else repo
    if repo and (_matches_candidate(repo, lower_text, label_set) or (len(repo_short) >= 3 and _matches_candidate(repo_short, lower_text, label_set))):
        return f"repository:{app.repository}"
    app_name = (app.name or "").strip()
    if app_name and _matches_candidate(app_name, lower_text, label_set):
        return f"app_name:{app.name}"
    return None


def _insert_link_idempotent(
    db: Session,
    *,
    workspace_id: UUID,
    release: PdlcRelease,
    incident_room_id: Optional[UUID],
    incident_task_id: Optional[int],
    link_kind: str,
    match_reason: Optional[str],
    linked_by: Optional[int],
) -> Optional[PdlcIncidentLink]:
    link = PdlcIncidentLink(
        workspace_id=workspace_id,
        release_id=release.id,
        source_run_id=release.source_run_id,
        incident_room_id=incident_room_id,
        incident_task_id=incident_task_id,
        link_kind=link_kind,
        match_reason=(match_reason or "")[:500] or None,
        linked_by=linked_by,
    )
    try:
        with db.begin_nested():
            db.add(link)
            db.flush()
        return link
    except IntegrityError:
        return None


def _recent_linkable_releases(
    db: Session, workspace_id: UUID, cutoff: datetime,
) -> List[Tuple[PdlcRelease, PdlcApp]]:
    effective_ts = func.coalesce(PdlcRelease.released_at, PdlcRelease.created_at)
    return (
        db.query(PdlcRelease, PdlcApp)
        .join(PdlcApp, PdlcApp.id == PdlcRelease.app_id)
        .filter(
            PdlcRelease.workspace_id == workspace_id,
            PdlcApp.workspace_id == workspace_id,
            effective_ts >= cutoff,
            or_(
                PdlcRelease.status.in_(_AUTO_LINKABLE_RELEASE_STATUSES),
                PdlcRelease.released_at.isnot(None),
            ),
        )
        .order_by(effective_ts.desc(), PdlcRelease.id.desc())
        .limit(MAX_RECENT_RELEASES)
        .all()
    )


def auto_link_incident_to_recent_releases(
    db: Session,
    workspace_id: UUID,
    *,
    incident_room_id: Optional[UUID] = None,
    incident_task_id: Optional[int] = None,
    text_signals: Sequence[str] = (),
    labels: Sequence[str] = (),
    window_hours: int = DEFAULT_AUTO_LINK_WINDOW_HOURS,
    now: Optional[datetime] = None,
) -> List[PdlcIncidentLink]:
    """Match an incident room or ticket against recent workspace releases and insert auto links idempotently."""
    if incident_room_id is None and incident_task_id is None:
        return []
    lower_text, label_set, hex_candidates = _extract_signals(text_signals, labels)
    if not lower_text and not label_set:
        return []
    cutoff = (now or datetime.now(timezone.utc)) - timedelta(hours=max(1, int(window_hours)))
    created: List[PdlcIncidentLink] = []
    for release, app in _recent_linkable_releases(db, workspace_id, cutoff):
        reason = _match_release(
            release, app, lower_text=lower_text, label_set=label_set, hex_candidates=hex_candidates,
        )
        if reason is None:
            continue
        inserted = _insert_link_idempotent(
            db,
            workspace_id=workspace_id,
            release=release,
            incident_room_id=incident_room_id,
            incident_task_id=incident_task_id,
            link_kind=INCIDENT_LINK_KIND_AUTO,
            match_reason=reason,
            linked_by=None,
        )
        if inserted is not None:
            created.append(inserted)
    return created


def try_auto_link_incident(
    db: Session,
    workspace_id: UUID,
    *,
    incident_room_id: Optional[UUID] = None,
    incident_task_id: Optional[int] = None,
    text_signals: Sequence[str] = (),
    labels: Sequence[str] = (),
    window_hours: int = DEFAULT_AUTO_LINK_WINDOW_HOURS,
) -> List[PdlcIncidentLink]:
    """Best-effort savepoint-isolated wrapper so auto-linking never poisons outer transactions."""
    try:
        if db is not None and hasattr(db, "begin_nested"):
            with db.begin_nested():
                return auto_link_incident_to_recent_releases(
                    db,
                    workspace_id,
                    incident_room_id=incident_room_id,
                    incident_task_id=incident_task_id,
                    text_signals=text_signals,
                    labels=labels,
                    window_hours=window_hours,
                )
        return auto_link_incident_to_recent_releases(
            db,
            workspace_id,
            incident_room_id=incident_room_id,
            incident_task_id=incident_task_id,
            text_signals=text_signals,
            labels=labels,
            window_hours=window_hours,
        )
    except Exception:  # noqa: BLE001 — fail-safe hook per PRD-321 US-303
        logger.warning(
            "Best-effort PDLC release auto-linking failed for workspace=%s room=%s task=%s",
            workspace_id, incident_room_id, incident_task_id, exc_info=True,
        )
        return []


def _find_existing_link(
    db: Session,
    workspace_id: UUID,
    release_id: UUID,
    *,
    incident_room_id: Optional[UUID],
    incident_task_id: Optional[int],
) -> Optional[PdlcIncidentLink]:
    clauses = []
    if incident_room_id is not None:
        clauses.append(PdlcIncidentLink.incident_room_id == incident_room_id)
    if incident_task_id is not None:
        clauses.append(PdlcIncidentLink.incident_task_id == incident_task_id)
    if not clauses:
        return None
    return (
        db.query(PdlcIncidentLink)
        .filter(
            PdlcIncidentLink.workspace_id == workspace_id,
            PdlcIncidentLink.release_id == release_id,
            or_(*clauses),
        )
        .first()
    )


def _validate_link_targets(
    db: Session,
    workspace_id: UUID,
    *,
    release_id: UUID,
    incident_room_id: Optional[UUID],
    incident_task_id: Optional[int],
) -> PdlcRelease:
    if incident_room_id is None and incident_task_id is None:
        raise IncidentLinkError("Provide at least one of incident_room_id or incident_task_id.")
    if incident_room_id is not None and incident_task_id is not None:
        raise IncidentLinkError("Provide either incident_room_id or incident_task_id, not both.")
    release = (
        db.query(PdlcRelease)
        .filter(PdlcRelease.id == release_id, PdlcRelease.workspace_id == workspace_id)
        .first()
    )
    if release is None:
        raise IncidentLinkNotFoundError("PDLC release not found in this workspace.")
    _validate_context_targets(db, workspace_id, room_id=incident_room_id, task_id=incident_task_id)
    return release


def _record_incident_linked_audit(
    db: Session,
    workspace_id: UUID,
    release: PdlcRelease,
    created: PdlcIncidentLink,
    *,
    linked_by: Optional[int],
    reason: str,
) -> None:
    AuditService(db).add(
        workspace_id,
        linked_by,
        "pdlc_release:incident_linked",
        resource_type="pdlc_release",
        resource_id=str(release.id),
        resource_name=release.image_digest[:32],
        details={
            "link_id": str(created.id),
            "release_id": str(release.id),
            "incident_room_id": str(created.incident_room_id) if created.incident_room_id else None,
            "incident_task_id": created.incident_task_id,
            "link_kind": INCIDENT_LINK_KIND_MANUAL,
            "match_reason": reason,
        },
    )


def link_incident_to_release(
    db: Session,
    workspace_id: UUID,
    *,
    release_id: UUID,
    incident_room_id: Optional[UUID] = None,
    incident_task_id: Optional[int] = None,
    match_reason: Optional[str] = None,
    linked_by: Optional[int] = None,
) -> Tuple[PdlcIncidentLink, bool]:
    """Explicitly link a workspace-scoped incident room and/or board ticket to a release."""
    release = _validate_link_targets(
        db, workspace_id, release_id=release_id, incident_room_id=incident_room_id, incident_task_id=incident_task_id,
    )
    existing = _find_existing_link(
        db, workspace_id, release_id, incident_room_id=incident_room_id, incident_task_id=incident_task_id,
    )
    if existing is not None:
        return existing, False
    reason = (match_reason or "manual").strip()[:500]
    created = _insert_link_idempotent(
        db,
        workspace_id=workspace_id,
        release=release,
        incident_room_id=incident_room_id,
        incident_task_id=incident_task_id,
        link_kind=INCIDENT_LINK_KIND_MANUAL,
        match_reason=reason,
        linked_by=linked_by,
    )
    if created is None:
        winner = _find_existing_link(
            db, workspace_id, release_id, incident_room_id=incident_room_id, incident_task_id=incident_task_id,
        )
        if winner is None:
            raise IncidentLinkError("Could not persist incident link due to a concurrent update.")
        return winner, False
    _record_incident_linked_audit(db, workspace_id, release, created, linked_by=linked_by, reason=reason)
    db.flush()
    return created, True


def unlink_incident_from_release(
    db: Session,
    workspace_id: UUID,
    *,
    release_id: UUID,
    link_id: UUID,
    actor_id: Optional[int],
) -> None:
    """Remove a workspace-scoped incident link from a release and record an audit entry."""
    link = (
        db.query(PdlcIncidentLink)
        .filter(
            PdlcIncidentLink.id == link_id,
            PdlcIncidentLink.release_id == release_id,
            PdlcIncidentLink.workspace_id == workspace_id,
        )
        .first()
    )
    if link is None:
        raise IncidentLinkNotFoundError("Incident link not found for this release.")
    details = {
        "link_id": str(link.id),
        "release_id": str(link.release_id),
        "incident_room_id": str(link.incident_room_id) if link.incident_room_id else None,
        "incident_task_id": link.incident_task_id,
        "link_kind": link.link_kind,
    }
    db.delete(link)
    AuditService(db).add(
        workspace_id,
        actor_id,
        "pdlc_release:incident_unlinked",
        resource_type="pdlc_release",
        resource_id=str(release_id),
        details=details,
    )
    db.flush()


def _serialize_one_incident_link(
    ln: PdlcIncidentLink, rooms: Mapping[UUID, Chat], tasks: Mapping[int, BoardTask],
) -> Dict[str, Any]:
    room = rooms.get(ln.incident_room_id) if ln.incident_room_id else None
    task = tasks.get(ln.incident_task_id) if ln.incident_task_id else None
    return {
        "link_id": str(ln.id),
        "release_id": str(ln.release_id),
        "link_kind": ln.link_kind,
        "match_reason": ln.match_reason,
        "linked_by": ln.linked_by,
        "created_at": ln.created_at.isoformat() if ln.created_at else None,
        "incident_room_id": str(ln.incident_room_id) if ln.incident_room_id else None,
        "room_title": room.title if room is not None else None,
        "room_kind": room.room_kind if room is not None else None,
        "incident_task_id": ln.incident_task_id,
        "task_title": task.title if task is not None else None,
        "task_status": task.status if task is not None else None,
    }


def _load_link_targets(
    db: Session, workspace_id: UUID, links: Sequence[PdlcIncidentLink],
) -> Tuple[Dict[UUID, Chat], Dict[int, BoardTask]]:
    room_ids = {ln.incident_room_id for ln in links if ln.incident_room_id is not None}
    task_ids = {ln.incident_task_id for ln in links if ln.incident_task_id is not None}
    rooms = (
        {r.id: r for r in db.query(Chat).filter(Chat.workspace_id == workspace_id, Chat.id.in_(room_ids)).all()}
        if room_ids
        else {}
    )
    tasks = (
        {t.id: t for t in db.query(BoardTask).filter(BoardTask.workspace_id == workspace_id, BoardTask.id.in_(task_ids)).all()}
        if task_ids
        else {}
    )
    return rooms, tasks


def serialize_incident_links_for_releases(
    db: Session, workspace_id: UUID, release_ids: Sequence[UUID],
) -> Tuple[Dict[UUID, List[Dict[str, Any]]], List[Dict[str, Any]]]:
    """Batch-load and serialize incident links grouped by ``release_id`` plus a deduplicated flat list."""
    if not release_ids:
        return {}, []
    links = (
        db.query(PdlcIncidentLink)
        .filter(PdlcIncidentLink.workspace_id == workspace_id, PdlcIncidentLink.release_id.in_(list(release_ids)))
        .order_by(PdlcIncidentLink.created_at.desc(), PdlcIncidentLink.id.desc())
        .all()
    )
    rooms, tasks = _load_link_targets(db, workspace_id, links)
    by_release: Dict[UUID, List[Dict[str, Any]]] = {}
    deduped: List[Dict[str, Any]] = []
    seen_targets: Set[Tuple[Optional[str], Optional[int]]] = set()
    for ln in links:
        item = _serialize_one_incident_link(ln, rooms, tasks)
        by_release.setdefault(ln.release_id, []).append(item)
        key = (item["incident_room_id"], item["incident_task_id"])
        if key not in seen_targets:
            seen_targets.add(key)
            deduped.append(item)
    return by_release, deduped


def _run_approvers(db: Session, workspace_id: UUID, run_id: Optional[UUID]) -> List[str]:
    if run_id is None:
        return []
    rows = (
        db.query(ApprovalGrant)
        .filter(
            ApprovalGrant.workspace_id == workspace_id,
            ApprovalGrant.subject_type == SUBJECT_WORKFLOW_STEP,
            ApprovalGrant.subject_id.like(f"{run_id}:%"),
            ApprovalGrant.status == GrantStatus.GRANTED.value,
        )
        .order_by(ApprovalGrant.granted_at.asc(), ApprovalGrant.id.asc())
        .all()
    )
    ids: List[int] = []
    for card in rows:
        details = card.details if isinstance(card.details, Mapping) else {}
        if details.get("sort") != cards.APPROVAL:
            continue
        by = cards.answered_by(card)
        if by is not None and by not in ids:
            ids.append(by)
    if not ids:
        return []
    names = people.names(db, ids)
    return [names.get(uid, f"user:{uid}") for uid in ids]


def _run_tests_summary(run: Optional[WorkflowRun]) -> Optional[Dict[str, Any]]:
    if run is None or not isinstance(run.record, Mapping):
        return None
    steps = run.record.get("steps") if isinstance(run.record.get("steps"), Mapping) else {}
    for sid in _CHECK_STEP_IDS:
        entry = steps.get(sid)
        if not isinstance(entry, Mapping) or entry.get("state") in (None, "off"):
            continue
        ans = entry.get("answer") or entry.get("gave") or {}
        if isinstance(ans, Mapping) and ans:
            return {
                "outcome": ans.get("outcome"),
                "passed": ans.get("passed"),
                "tests_run": ans.get("tests_run"),
                "failed_count": ans.get("failed_count"),
            }
    return None


def _run_pr_url(run: Optional[WorkflowRun]) -> Optional[str]:
    if run is None:
        return None
    because = run.because if isinstance(run.because, Mapping) else {}
    if because.get("pr_url"):
        return str(because["pr_url"])
    facts = run.facts if isinstance(run.facts, Mapping) else {}
    if facts.get("repo") and facts.get("pull"):
        return f"https://github.com/{facts['repo']}/pull/{facts['pull']}"
    return None


def _validate_context_targets(
    db: Session, workspace_id: UUID, *, room_id: Optional[UUID], task_id: Optional[int],
) -> None:
    if room_id is None and task_id is None:
        raise IncidentLinkError("Provide at least one of room_id or task_id.")
    if room_id is not None:
        found = (
            db.query(Chat.id)
            .filter(
                Chat.id == room_id,
                Chat.workspace_id == workspace_id,
                Chat.kind == CHAT_KIND_ROOM,
                Chat.room_kind != ROOM_KIND_PRODUCT,
            )
            .first()
        )
        if found is None:
            raise IncidentLinkNotFoundError("Incident room not found in this workspace.")
    if task_id is not None:
        found = (
            db.query(BoardTask.id)
            .filter(BoardTask.id == task_id, BoardTask.workspace_id == workspace_id)
            .first()
        )
        if found is None:
            raise IncidentLinkNotFoundError("Incident ticket not found in this workspace.")


def _build_context_item(
    db: Session,
    workspace_id: UUID,
    link: PdlcIncidentLink,
    release: PdlcRelease,
    app: PdlcApp,
    runs: Mapping[UUID, WorkflowRun],
) -> Dict[str, Any]:
    proposal, _, eff_status, eff_released_at, eff_rolled_back_at = read_release_live_state(db, release)
    proof_run_id = release.source_run_id or release.release_run_id
    parent_run = runs.get(proof_run_id) if proof_run_id else None
    return {
        "link_id": str(link.id),
        "link_kind": link.link_kind,
        "match_reason": link.match_reason,
        "linked_at": link.created_at.isoformat() if link.created_at else None,
        "release_id": str(release.id),
        "run_id": str(proof_run_id) if proof_run_id else None,
        "source_run_id": str(release.source_run_id) if release.source_run_id else None,
        "release_run_id": str(release.release_run_id) if release.release_run_id else None,
        "change_proof_url": f"/pdlc/changes/{proof_run_id}" if proof_run_id else None,
        "app_id": str(app.id),
        "app_name": app.name,
        "repository": app.repository,
        "commit_sha": release.commit_sha,
        "image_digest": release.image_digest,
        "image_ref": release.image_ref,
        "release_status": eff_status,
        "released_at": eff_released_at.isoformat() if eff_released_at else None,
        "rolled_back_at": eff_rolled_back_at.isoformat() if eff_rolled_back_at else None,
        "approved_by": _run_approvers(db, workspace_id, release.source_run_id),
        "signed_by": signed_by_names(proposal),
        "tests_summary": _run_tests_summary(parent_run),
        "pr_url": _run_pr_url(parent_run),
    }


def get_incident_change_context(
    db: Session,
    workspace_id: UUID,
    *,
    room_id: Optional[UUID] = None,
    task_id: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Return one-click Change Proof context for an incident room and/or board ticket."""
    _validate_context_targets(db, workspace_id, room_id=room_id, task_id=task_id)
    clauses = []
    if room_id is not None:
        clauses.append(PdlcIncidentLink.incident_room_id == room_id)
    if task_id is not None:
        clauses.append(PdlcIncidentLink.incident_task_id == task_id)
    rows = (
        db.query(PdlcIncidentLink, PdlcRelease, PdlcApp)
        .join(PdlcRelease, PdlcRelease.id == PdlcIncidentLink.release_id)
        .join(PdlcApp, PdlcApp.id == PdlcRelease.app_id)
        .filter(
            PdlcIncidentLink.workspace_id == workspace_id,
            PdlcRelease.workspace_id == workspace_id,
            PdlcApp.workspace_id == workspace_id,
            or_(*clauses),
        )
        .order_by(PdlcIncidentLink.created_at.desc(), PdlcIncidentLink.id.desc())
        .all()
    )
    run_ids: Set[UUID] = {rid for _, rel, _ in rows for rid in (rel.source_run_id, rel.release_run_id) if rid is not None}
    runs: Dict[UUID, WorkflowRun] = (
        {r.id: r for r in db.query(WorkflowRun).filter(WorkflowRun.workspace_id == workspace_id, WorkflowRun.id.in_(run_ids)).all()}
        if run_ids
        else {}
    )
    return [_build_context_item(db, workspace_id, link, release, app, runs) for link, release, app in rows]
