"""Database quota, access-control, egress-policy, and audit helpers for coding sandboxes."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Optional
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.orm import Session

from config import config
from core import editions
from core.credentials.drivers.audit import DriverAuditError, record_driver_audit
from core.models.sandbox_sessions import (
    NON_AGENT_OWNER_KINDS,
    OWNER_KIND_AGENT,
    OWNER_KIND_WORKFLOW_AGENT,
    STATUS_ACTIVE,
    STATUS_PROVISIONING,
    SandboxSession,
)
from services.sandbox.protocol import (
    SandboxError,
    SandboxHandle,
    SandboxPolicyError,
    validate_package_mirror_url,
)


def session_handle(row: SandboxSession) -> SandboxHandle:
    return SandboxHandle(
        session_id=str(row.id),
        driver=row.driver,
        external_ref=str(row.external_ref or row.id),
        source_ip=row.source_ip,
    )


def as_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def resolve_package_egress(
    *,
    egress_mode: str,
    package_mirror_url: Optional[str],
    allow_public_registries: bool,
) -> Optional[str]:
    """Enforce edition D4 package egress rules and validate any configured mirror URL."""
    if allow_public_registries and not editions.current().allows_public_package_registries:
        raise SandboxPolicyError(
            "Public package registries are forbidden in this edition; configure an internal package_mirror_url."
        )
    raw_mirror = package_mirror_url or (
        getattr(config, "SANDBOX_PACKAGE_MIRROR_URL", "") if egress_mode == "mirror_allowlist" else ""
    )
    clean_mirror = validate_package_mirror_url(raw_mirror) if raw_mirror else None
    if egress_mode == "mirror_allowlist" and not clean_mirror and not allow_public_registries:
        raise SandboxPolicyError(
            "egress_mode='mirror_allowlist' requires package_mirror_url or allow_public_registries=True."
        )
    return clean_mirror


def refuse_past_the_quota(db: Session, ws_uuid: UUID) -> None:
    """Take the workspace's sandbox lock and count what it runs now; ``SandboxPolicyError`` when it is full."""
    bind = getattr(db, "bind", None)
    if bind is not None and getattr(bind.dialect, "name", "") == "postgresql":
        db.execute(text("SELECT pg_advisory_xact_lock(hashtext(:k))"), {"k": f"sandbox:{ws_uuid}"})
    max_conc = max(1, int(getattr(config, "SANDBOX_MAX_CONCURRENT_PER_WORKSPACE", 3)))
    active_count = (
        db.query(SandboxSession)
        .filter(
            SandboxSession.workspace_id == ws_uuid,
            SandboxSession.status.in_((STATUS_ACTIVE, STATUS_PROVISIONING)),
        )
        .count()
    )
    if active_count >= max_conc:
        raise SandboxPolicyError(
            f"Workspace reached the maximum of {max_conc} concurrent active coding sandboxes."
        )


def reserve_session_slot(
    db: Session,
    *,
    ws_uuid: UUID,
    session_uuid: UUID,
    task_id: str,
    driver_name: str,
    image_ref: str,
    egress_mode: str,
    prefix: str,
    repo: Optional[str],
    credential_id: Optional[int],
    allow_write: bool,
    expires_at: datetime,
    agent_id: Optional[int],
    user_id: Optional[str],
    owner_kind: str = OWNER_KIND_AGENT,
    workflow_run_id: Optional[UUID] = None,
) -> SandboxSession:
    """Reserve a workspace quota slot atomically BEFORE provisioning the container/pod."""
    row = SandboxSession(
        id=session_uuid, workspace_id=ws_uuid, task_id=task_id, agent_id=agent_id, user_id=user_id,
        driver=driver_name, external_ref=None, status=STATUS_PROVISIONING, git_grant_id=None,
        credential_id=credential_id, allow_write=bool(allow_write), repo=repo, branch_prefix=prefix,
        image_ref=image_ref, egress_mode=egress_mode, source_ip=None,
        workflow_run_id=workflow_run_id, owner_kind=owner_kind, expires_at=expires_at,
    )
    with db.begin_nested():
        refuse_past_the_quota(db, ws_uuid)
        db.add(row)
    db.commit()
    return row


def owned_by_the_agent(
    row: SandboxSession,
    agent_id: Optional[int],
    *,
    caller: str = "system",
    workflow_run_id: Optional[UUID] = None,
    workflow_session_id: Optional[str] = None,
) -> None:
    """Enforce session ownership: engine-owned sandboxes refuse generic agent calls.

    Inside a bound workflow agent step (``caller="workflow_agent"``), access is allowed
    strictly for the exact assigned ``OWNER_KIND_WORKFLOW_AGENT`` session whose
    ``workflow_run_id`` matches — never for ``workflow_check``, ``app_baseline``, or
    any other session.
    """
    owner_kind = getattr(row, "owner_kind", OWNER_KIND_AGENT)
    if caller == "workflow_agent":
        if (
            owner_kind != OWNER_KIND_WORKFLOW_AGENT
            or not workflow_session_id
            or str(row.id) != str(workflow_session_id)
            or workflow_run_id is None
            or row.workflow_run_id != workflow_run_id
        ):
            raise SandboxPolicyError("This workflow step may only use its assigned sandbox session.")
        if row.agent_id is not None and agent_id is not None and int(row.agent_id) != int(agent_id):
            raise SandboxPolicyError("Sandbox session belongs to another agent.")
        return
    if owner_kind in NON_AGENT_OWNER_KINDS and (caller == "agent" or agent_id is not None):
        raise SandboxPolicyError("Engine-owned check sandboxes refuse agent calls.")
    if row.agent_id is not None and agent_id is not None and int(row.agent_id) != int(agent_id):
        raise SandboxPolicyError("Sandbox session belongs to another agent.")


def load_active_session(
    db: Session,
    workspace_id: UUID,
    session_id: str,
    *,
    agent_id: Optional[int] = None,
    caller: str = "system",
    workflow_run_id: Optional[UUID] = None,
    workflow_session_id: Optional[str] = None,
) -> SandboxSession:
    try:
        sid = UUID(str(session_id))
    except (TypeError, ValueError) as exc:
        raise SandboxError("Invalid sandbox session_id.") from exc
    row = (
        db.query(SandboxSession)
        .filter(SandboxSession.id == sid, SandboxSession.workspace_id == workspace_id)
        .first()
    )
    if row is None or row.status != STATUS_ACTIVE:
        raise SandboxError("Sandbox session is missing or no longer active.")
    owned_by_the_agent(
        row,
        agent_id,
        caller=caller,
        workflow_run_id=workflow_run_id,
        workflow_session_id=workflow_session_id,
    )
    if as_utc(row.expires_at) <= datetime.now(timezone.utc):
        raise SandboxError("Sandbox session has expired.")
    return row


def audit_sandbox_event(
    db: Session,
    row: SandboxSession,
    *,
    action: str,
    success: bool,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Fail-closed audit for sandbox lifecycle/exec when a workspace credential is bound."""
    if row.credential_id is None:
        return
    try:
        record_driver_audit(
            db,
            credential_id=int(row.credential_id),
            action=action,
            success=success,
            user_id=row.user_id,
            metadata={"session_id": str(row.id), "driver": row.driver, **(metadata or {})},
        )
    except DriverAuditError as exc:
        raise SandboxPolicyError(str(exc)) from exc
