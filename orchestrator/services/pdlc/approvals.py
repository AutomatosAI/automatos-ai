"""PRD-321 US-107: Workspace PDLC approval policy, GitHub account links, and workflow check."""

from __future__ import annotations

import asyncio
import re
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple
from uuid import UUID

from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from core import editions
from core.database.database import SessionLocal
from core.models.pdlc_approvals import (
    APPROVAL_POLICY_FLEXIBLE,
    APPROVAL_POLICY_SEPARATE,
    APPROVAL_POLICY_SEPARATE_WHEN_SENSITIVE,
    PDLC_APPROVAL_POLICIES,
    PdlcApprovalSetting,
    UserGithubLink,
)
from core.workspaces.audit import AuditService

_GITHUB_LOGIN_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,37}[a-z0-9])?$")


class ApprovalPolicyError(ValueError):
    """Raised when an approval policy value or GitHub login is invalid."""


class ApprovalPolicyLockedError(RuntimeError):
    """Raised when Layer 1 org policy prevents relaxing the workspace approval policy."""


class GithubLinkConflictError(RuntimeError):
    """Raised when a GitHub login is already linked to another member in the same workspace."""


def default_approval_policy() -> str:
    """Edition-aware default per PRD-321 D3 ('separate' on Enterprise, 'flexible' elsewhere)."""
    return editions.current().pdlc_default_approval_policy


def validate_approval_policy(policy: str) -> str:
    cleaned = str(policy or "").strip().lower()
    if cleaned not in PDLC_APPROVAL_POLICIES:
        raise ApprovalPolicyError(
            f"Unsupported approval policy '{policy}'. Expected one of: {', '.join(PDLC_APPROVAL_POLICIES)}."
        )
    return cleaned


def normalize_github_login(raw: str) -> str:
    """Normalize and validate a GitHub username (stripped of leading '@', lowercased)."""
    cleaned = str(raw or "").strip().lstrip("@").lower()
    if not cleaned or not _GITHUB_LOGIN_RE.match(cleaned) or "--" in cleaned:
        raise ApprovalPolicyError(
            "Invalid GitHub login: must be 1-39 letters, digits, or single hyphens."
        )
    return cleaned


def policy_rules(policy: str, *, org_lock: Optional[str] = None) -> Dict[str, Any]:
    """Translate a policy name into workflow-branchable flags, clamping to Layer 1 org lock."""
    clean = validate_approval_policy(policy)
    lock = org_lock if org_lock is not None else editions.current().independent_approval_lock
    if clean == APPROVAL_POLICY_SEPARATE or lock == editions.LOCK_ALL:
        return {
            "policy": APPROVAL_POLICY_SEPARATE,
            "asker_may_approve_standard": False,
            "asker_may_approve_sensitive": False,
            "sensitive_approvals_needed": 2,
        }
    if clean == APPROVAL_POLICY_SEPARATE_WHEN_SENSITIVE or lock == editions.LOCK_PRODUCTION_AND_SENSITIVE:
        return {
            "policy": APPROVAL_POLICY_SEPARATE_WHEN_SENSITIVE,
            "asker_may_approve_standard": True,
            "asker_may_approve_sensitive": False,
            "sensitive_approvals_needed": 2,
        }
    return {
        "policy": APPROVAL_POLICY_FLEXIBLE,
        "asker_may_approve_standard": True,
        "asker_may_approve_sensitive": True,
        "sensitive_approvals_needed": 1,
    }


def get_approval_policy(db: Session, workspace_id: UUID) -> Dict[str, Any]:
    """Return the workspace's effective approval policy, org lock, and metadata."""
    org_lock = editions.current().independent_approval_lock
    row = db.query(PdlcApprovalSetting).filter(PdlcApprovalSetting.workspace_id == workspace_id).first()
    if row is None:
        return {
            "policy": default_approval_policy(),
            "is_default": True,
            "updated_by": None,
            "updated_at": None,
            "org_lock": org_lock,
            "org_lock_enforced": org_lock != editions.LOCK_OFF,
        }
    return {
        "policy": row.policy,
        "is_default": False,
        "updated_by": row.updated_by,
        "updated_at": row.updated_at.isoformat() if row.updated_at else None,
        "org_lock": org_lock,
        "org_lock_enforced": org_lock != editions.LOCK_OFF,
    }


def set_approval_policy(
    db: Session, workspace_id: UUID, policy: str, actor_id: Optional[int],
) -> Dict[str, Any]:
    """Persist workspace approval policy and write an audit row (does not alter open runs)."""
    clean = validate_approval_policy(policy)
    org_lock = editions.current().independent_approval_lock
    if org_lock == editions.LOCK_ALL and clean != APPROVAL_POLICY_SEPARATE:
        raise ApprovalPolicyLockedError(
            "Organisation policy (ENTERPRISE_LOCK_INDEPENDENT_APPROVAL=all) requires independent "
            "approvals for all steps; workspace policy cannot be relaxed below 'separate'."
        )
    if org_lock == editions.LOCK_PRODUCTION_AND_SENSITIVE and clean == APPROVAL_POLICY_FLEXIBLE:
        raise ApprovalPolicyLockedError(
            "Organisation policy (ENTERPRISE_LOCK_INDEPENDENT_APPROVAL=production_and_sensitive) locks "
            "production and sensitive steps to independent approvals; use 'separate_when_sensitive' to "
            "allow HITL self-approval on routine/standard steps."
        )
    row = db.query(PdlcApprovalSetting).filter(PdlcApprovalSetting.workspace_id == workspace_id).first()
    previous = row.policy if row is not None else default_approval_policy()
    now = datetime.now(timezone.utc)
    if row is None:
        row = PdlcApprovalSetting(workspace_id=workspace_id, policy=clean, updated_by=actor_id, updated_at=now)
        db.add(row)
    else:
        row.policy = clean
        row.updated_by = actor_id
        row.updated_at = now
    db.flush()
    AuditService(db).add(
        workspace_id,
        actor_id,
        "pdlc_approval_policy:updated",
        resource_type="pdlc_approval_setting",
        resource_id=str(workspace_id),
        details={"before": previous, "after": clean, "org_lock": org_lock},
    )
    db.flush()
    return {
        "policy": row.policy,
        "is_default": False,
        "updated_by": row.updated_by,
        "updated_at": row.updated_at.isoformat() if row.updated_at else None,
        "org_lock": org_lock,
        "org_lock_enforced": org_lock != editions.LOCK_OFF,
    }


def _serialize_link(row: UserGithubLink) -> Dict[str, Any]:
    return {
        "id": str(row.id),
        "workspace_id": str(row.workspace_id),
        "user_id": row.user_id,
        "github_login": row.github_login,
        "github_user_id": row.github_user_id,
        "verified_at": row.verified_at.isoformat() if row.verified_at else None,
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }


def get_user_github_link(db: Session, workspace_id: UUID, user_id: int) -> Optional[Dict[str, Any]]:
    row = (
        db.query(UserGithubLink)
        .filter(UserGithubLink.workspace_id == workspace_id, UserGithubLink.user_id == user_id)
        .first()
    )
    return _serialize_link(row) if row is not None else None


def _ensure_login_available(db: Session, workspace_id: UUID, user_id: int, clean_login: str) -> None:
    taken = (
        db.query(UserGithubLink)
        .filter(
            UserGithubLink.workspace_id == workspace_id,
            func.lower(UserGithubLink.github_login) == clean_login,
            UserGithubLink.user_id != user_id,
        )
        .first()
    )
    if taken is not None:
        raise GithubLinkConflictError(f"GitHub account '{clean_login}' is already linked to another member.")


def upsert_user_github_link(
    db: Session,
    workspace_id: UUID,
    user_id: int,
    github_login: str,
    *,
    github_user_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Link or update a member's OWN GitHub login in this workspace (audited)."""
    clean_login = normalize_github_login(github_login)
    _ensure_login_available(db, workspace_id, user_id, clean_login)

    row = (
        db.query(UserGithubLink)
        .filter(UserGithubLink.workspace_id == workspace_id, UserGithubLink.user_id == user_id)
        .first()
    )
    before = row.github_login if row is not None else None
    if row is None:
        row = UserGithubLink(
            workspace_id=workspace_id,
            user_id=user_id,
            github_login=clean_login,
            github_user_id=github_user_id,
            verified_at=None,
        )
        db.add(row)
    else:
        row.github_login = clean_login
        row.github_user_id = github_user_id
        row.verified_at = None
    try:
        with db.begin_nested():
            db.flush()
    except IntegrityError as exc:
        raise GithubLinkConflictError(f"GitHub account '{clean_login}' is already linked to another member.") from exc

    AuditService(db).add(
        workspace_id,
        user_id,
        "pdlc_github_link:updated",
        resource_type="user_github_link",
        resource_id=str(row.id),
        details={"before": before, "after": clean_login, "github_user_id": github_user_id},
    )
    db.flush()
    return _serialize_link(row)


def delete_user_github_link(db: Session, workspace_id: UUID, user_id: int) -> bool:
    """Remove a member's OWN GitHub login link in this workspace (audited)."""
    row = (
        db.query(UserGithubLink)
        .filter(UserGithubLink.workspace_id == workspace_id, UserGithubLink.user_id == user_id)
        .first()
    )
    if row is None:
        return False
    old_login = row.github_login
    link_id = str(row.id)
    db.delete(row)
    AuditService(db).add(
        workspace_id,
        user_id,
        "pdlc_github_link:deleted",
        resource_type="user_github_link",
        resource_id=link_id,
        details={"github_login": old_login},
    )
    db.flush()
    return True


def resolve_github_authors(
    db: Session, workspace_id: UUID, logins: Iterable[str],
) -> Tuple[List[int], List[str]]:
    """Resolve GitHub author logins into ``(linked_user_ids, unlinked_logins)`` within ``workspace_id``."""
    cleaned: List[str] = []
    for raw in logins:
        text = str(raw or "").strip().lstrip("@").lower()
        if text and text not in cleaned:
            cleaned.append(text)
    if not cleaned:
        return [], []
    rows = (
        db.query(UserGithubLink.user_id, UserGithubLink.github_login)
        .filter(
            UserGithubLink.workspace_id == workspace_id,
            func.lower(UserGithubLink.github_login).in_(cleaned),
        )
        .all()
    )
    by_login = {str(login).lower(): int(uid) for uid, login in rows}
    linked_ids = sorted({by_login[login] for login in cleaned if login in by_login})
    unlinked = [login for login in cleaned if login not in by_login]
    return linked_ids, unlinked


def _read_policy_sync(workspace_id: UUID, run_id: Optional[UUID] = None) -> Dict[str, Any]:
    from core.models.workflow_definitions import WorkflowRun
    from services.workflow_engine.approval_independence import stricter_org_lock

    db = SessionLocal()
    try:
        live_lock = editions.current().independent_approval_lock
        if run_id is not None:
            record = (
                db.query(WorkflowRun.record)
                .filter(WorkflowRun.workspace_id == workspace_id, WorkflowRun.id == run_id)
                .scalar()
            )
            snap = record.get("approval_policy_snapshot") if isinstance(record, Mapping) else None
            snap_lock = snap.get("org_lock") if isinstance(snap, Mapping) else None
            effective_lock = stricter_org_lock(snap_lock, live_lock)
            snapshotted = record.get("approval_policy") if isinstance(record, Mapping) else None
            if isinstance(snapshotted, str) and snapshotted in PDLC_APPROVAL_POLICIES:
                return policy_rules(snapshotted, org_lock=effective_lock)
        current = get_approval_policy(db, workspace_id)
        return policy_rules(current["policy"], org_lock=live_lock)
    finally:
        db.close()


async def read_approval_policy_rules(
    workspace_id: UUID, *, run_id: Optional[UUID] = None,
) -> Dict[str, Any]:
    """Read approval policy rules off the event loop, honoring the run's captured snapshot."""
    return await asyncio.to_thread(_read_policy_sync, workspace_id, run_id)
