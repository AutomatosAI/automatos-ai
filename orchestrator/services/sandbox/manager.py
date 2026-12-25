"""Coding sandbox session lifecycle manager, driver registry, and quotas (PRD-296 S2.1)."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple
from uuid import UUID, uuid4

from sqlalchemy import text
from sqlalchemy.orm import Session

from config import config
from core import editions
from core.credentials.drivers.audit import DriverAuditError, record_driver_audit
from core.models.sandbox_sessions import (
    STATUS_ACTIVE,
    STATUS_DESTROYED,
    STATUS_DESTROYING,
    STATUS_EXPIRED,
    STATUS_FAILED,
    STATUS_PROVISIONING,
    SandboxSession,
)
from services.git_proxy.grants import (
    IssuedGitGrant,
    issue_git_grant,
    revoke_session_grants,
    validate_branch_prefix,
    validate_repo_slug,
)
from services.sandbox.protocol import (
    ALLOWED_EGRESS_MODES,
    DEFAULT_EXEC_TIMEOUT_S,
    DEFAULT_MAX_OUTPUT_BYTES,
    MAX_ARTIFACT_FILE_BYTES,
    MAX_ARTIFACT_TOTAL_BYTES,
    MAX_EXEC_TIMEOUT_S,
    ExecResult,
    RepoSyncResult,
    SandboxConnector,
    SandboxError,
    SandboxHandle,
    SandboxPathError,
    SandboxPolicyError,
    SandboxSessionRecycledError,
    SandboxSpec,
    SandboxTimeoutError,
    truncate_output,
    validate_exec_argv,
    validate_file_transfer,
    validate_relative_sandbox_path,
)

logger = logging.getLogger(__name__)

_DRIVERS: Dict[str, SandboxConnector] = {}
MIN_TTL_SECONDS = 60
_WORKSPACE_LOCKS: Dict[str, asyncio.Lock] = {}


def register_sandbox_driver(driver: SandboxConnector) -> None:
    """Register a ``SandboxConnector`` implementation by ``driver.driver_name``."""
    _DRIVERS[driver.driver_name] = driver


def get_sandbox_driver(name: str) -> Optional[SandboxConnector]:
    return _DRIVERS.get(name)


def registered_sandbox_drivers() -> Tuple[str, ...]:
    return tuple(sorted(_DRIVERS))


def _workspace_lock(ws_uuid: UUID) -> asyncio.Lock:
    key = str(ws_uuid)
    lock = _WORKSPACE_LOCKS.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _WORKSPACE_LOCKS[key] = lock
    return lock


def resolve_active_driver(preferred: Optional[str] = None) -> SandboxConnector:
    """Resolve an edition-allowed registered sandbox driver or raise ``SandboxPolicyError``."""
    caps = editions.current()
    if not caps.allows_coding_sandboxes:
        raise SandboxPolicyError("Coding sandboxes are disabled in this edition configuration.")
    candidate = (preferred or getattr(config, "SANDBOX_DEFAULT_DRIVER", "") or "").strip()
    if not candidate:
        allowed_registered = [d for d in sorted(caps.allowed_sandbox_drivers) if d in _DRIVERS]
        if not allowed_registered:
            raise SandboxPolicyError("No allowed coding sandbox driver is registered for this edition.")
        candidate = allowed_registered[0]
    if candidate not in caps.allowed_sandbox_drivers:
        raise SandboxPolicyError(f"Sandbox driver '{candidate}' is not permitted in this edition.")
    driver = _DRIVERS.get(candidate)
    if driver is None:
        raise SandboxPolicyError(f"Sandbox driver '{candidate}' is not registered.")
    return driver


def image_is_allowed(image_ref: str) -> bool:
    """Whether ``image_ref`` (trimmed) may run: any image when SANDBOX_ALLOWED_IMAGES is empty, else one it lists."""
    clean = (image_ref or "").strip()
    raw_allowed = (getattr(config, "SANDBOX_ALLOWED_IMAGES", "") or "").strip()
    if not raw_allowed:
        return True
    return clean in {item.strip() for item in raw_allowed.split(",") if item.strip()}


def effective_ttl_seconds(ttl_seconds: Optional[int]) -> int:
    """The time limit a session gets for a requested ``ttl_seconds``: SANDBOX_MAX_TTL_SECONDS when none is
    asked, never more than it, and never under ``MIN_TTL_SECONDS``."""
    max_ttl = max(MIN_TTL_SECONDS, int(getattr(config, "SANDBOX_MAX_TTL_SECONDS", 3600)))
    return max(MIN_TTL_SECONDS, min(int(ttl_seconds or max_ttl), max_ttl))


def _validate_allowed_image(image_ref: str) -> str:
    clean = (image_ref or "").strip()
    if not clean:
        raise SandboxPolicyError("image_ref is required to create a coding sandbox.")
    if not image_is_allowed(clean):
        raise SandboxPolicyError(f"Sandbox image '{clean}' is not in SANDBOX_ALLOWED_IMAGES.")
    return clean


def _session_handle(row: SandboxSession) -> SandboxHandle:
    return SandboxHandle(
        session_id=str(row.id),
        driver=row.driver,
        external_ref=str(row.external_ref or row.id),
        source_ip=row.source_ip,
    )


def _as_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _refuse_past_the_quota(db: Session, ws_uuid: UUID) -> None:
    """Take the workspace's sandbox lock and count what it runs now; ``SandboxPolicyError`` when it is full.

    Call it inside a savepoint. The lock belongs to the savepoint, so a refusal, which rolls the savepoint back,
    lets it go at once and leaves the caller's own writes as they were. Kept instead, it would be held until the
    caller's next commit, and the next create for this workspace would wait for it on the event loop."""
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


def _reserve_session_slot(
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
) -> SandboxSession:
    """Reserve a workspace quota slot atomically BEFORE provisioning the container/pod."""
    row = SandboxSession(
        id=session_uuid, workspace_id=ws_uuid, task_id=task_id, agent_id=agent_id, user_id=user_id,
        driver=driver_name, external_ref=None, status=STATUS_PROVISIONING, git_grant_id=None,
        credential_id=credential_id, allow_write=bool(allow_write), repo=repo, branch_prefix=prefix,
        image_ref=image_ref, egress_mode=egress_mode, source_ip=None, expires_at=expires_at,
    )
    with db.begin_nested():
        _refuse_past_the_quota(db, ws_uuid)
        db.add(row)
    db.commit()
    return row


def _owned_by_the_agent(row: SandboxSession, agent_id: Optional[int]) -> None:
    """Raise when ``agent_id`` names an agent and the session is another agent's: an agent acts only on its
    own sessions. No agent named (a person's route, the reaper) passes."""
    if row.agent_id is not None and agent_id is not None and int(row.agent_id) != int(agent_id):
        raise SandboxPolicyError("Sandbox session belongs to another agent.")


def _load_active_session(
    db: Session,
    workspace_id: UUID,
    session_id: str,
    *,
    agent_id: Optional[int] = None,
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
    _owned_by_the_agent(row, agent_id)
    if _as_utc(row.expires_at) <= datetime.now(timezone.utc):
        raise SandboxError("Sandbox session has expired.")
    return row


def _audit_sandbox_event(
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


class SandboxManager:
    """Orchestrates ephemeral sandbox sessions, ``gtok_*`` grants, and bounded execution."""

    def __init__(self, driver: Optional[SandboxConnector] = None) -> None:
        self._explicit_driver = driver

    def _driver_for(self, preferred: Optional[str] = None) -> SandboxConnector:
        if self._explicit_driver is not None:
            caps = editions.current()
            if not caps.allows_coding_sandboxes:
                raise SandboxPolicyError("Coding sandboxes are disabled in this edition configuration.")
            if self._explicit_driver.driver_name not in caps.allowed_sandbox_drivers:
                raise SandboxPolicyError(
                    f"Sandbox driver '{self._explicit_driver.driver_name}' is not permitted in this edition."
                )
            return self._explicit_driver
        return resolve_active_driver(preferred)

    def _issue_bound_grant(
        self,
        db: Session,
        row: SandboxSession,
        *,
        effective_ttl: int,
        proxy_base_url: Optional[str],
    ) -> Optional[IssuedGitGrant]:
        if not row.repo or row.credential_id is None:
            return None
        base = (proxy_base_url or getattr(config, "GIT_PROXY_BASE_URL", "") or "").strip()
        if not base:
            raise SandboxPolicyError("GIT_PROXY_BASE_URL must be configured to issue a sandbox Git grant.")
        return issue_git_grant(
            db,
            workspace_id=row.workspace_id,
            task_id=row.task_id,
            credential_id=int(row.credential_id),
            repo=row.repo,
            proxy_base_url=base,
            session_id=str(row.id),
            allowed_branch_prefix=row.branch_prefix,
            allow_write=bool(row.allow_write),
            bound_source_ip=row.source_ip,
            ttl_seconds=effective_ttl,
        )

    async def _cleanup_failed_create(
        self, db: Session, driver: SandboxConnector, handle: Optional[SandboxHandle], row: SandboxSession,
    ) -> None:
        revoke_session_grants(db, str(row.id))
        if handle is not None:
            try:
                await driver.destroy_session(handle)
            except Exception:  # noqa: BLE001 — reaper retries STATUS_FAILED rows
                logger.warning("Cleanup destroy failed for sandbox %s; marked failed for reaper", row.id)
        row.status = STATUS_FAILED
        db.commit()

    def _validate_source_ip_binding(self, driver_name: str, row: SandboxSession, handle: SandboxHandle) -> None:
        if not row.repo or handle.source_ip:
            return
        if driver_name == "k8s_sandbox_runner":
            raise SandboxPolicyError("k8s_sandbox_runner must return pod source_ip to bind gtok_* grants.")
        if driver_name == "agentcore":
            # AgentCore microVMs egress via shared AWS VPC Hyperplane ENIs so per-session
            # source_ip is unavailable. Compensating control: restrict the Git Branch-Guard
            # Proxy ingress security group strictly to the AgentCore Runtime's dedicated SG.
            logger.info(
                "Sandbox %s (%s): issuing gtok_* grant without per-session source_ip; "
                "relying on Git proxy security-group ingress restriction.",
                row.id,
                driver_name,
            )

    def _mark_session_recycled(self, db: Session, row: SandboxSession) -> None:
        revoke_session_grants(db, str(row.id))
        row.status = STATUS_FAILED
        db.commit()
        _audit_sandbox_event(db, row, action="sandbox_recycled", success=False)

    async def _provision_reserved_session(
        self,
        db: Session,
        driver: SandboxConnector,
        row: SandboxSession,
        *,
        effective_ttl: int,
        proxy_base_url: Optional[str],
    ) -> Tuple[SandboxSession, Optional[IssuedGitGrant]]:
        handle: Optional[SandboxHandle] = None
        try:
            spec = SandboxSpec(
                session_id=str(row.id), workspace_id=str(row.workspace_id), task_id=row.task_id,
                image_ref=row.image_ref, egress_mode=row.egress_mode, ttl_seconds=effective_ttl,
                git_proxy_url=(proxy_base_url or getattr(config, "GIT_PROXY_BASE_URL", "") or None),
            )
            handle = await driver.create_session(spec)
            row.external_ref = handle.external_ref
            row.source_ip = handle.source_ip
            self._validate_source_ip_binding(driver.driver_name, row, handle)
            grant = self._issue_bound_grant(db, row, effective_ttl=effective_ttl, proxy_base_url=proxy_base_url)
            row.git_grant_id = grant.grant_id if grant else None
            row.status = STATUS_ACTIVE
            db.commit()
            _audit_sandbox_event(db, row, action="sandbox_create", success=True, metadata={"image_ref": row.image_ref})
            return row, grant
        except Exception:
            await self._cleanup_failed_create(db, driver, handle, row)
            raise

    async def create_session(
        self,
        db: Session,
        *,
        workspace_id: Any,
        task_id: str,
        image_ref: str,
        repo: Optional[str] = None,
        credential_id: Optional[int] = None,
        allow_write: bool = True,
        egress_mode: str = "proxy_only",
        ttl_seconds: Optional[int] = None,
        driver_name: Optional[str] = None,
        agent_id: Optional[int] = None,
        user_id: Optional[str] = None,
        proxy_base_url: Optional[str] = None,
    ) -> Tuple[SandboxSession, Optional[IssuedGitGrant]]:
        """Create an isolated sandbox session with atomic quota reservation and rollback."""
        if egress_mode not in ALLOWED_EGRESS_MODES:
            raise SandboxPolicyError(f"Unsupported sandbox egress_mode '{egress_mode}'.")
        clean_image = _validate_allowed_image(image_ref)
        clean_repo = validate_repo_slug(repo) if repo else None
        ws_uuid = workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))
        driver = self._driver_for(driver_name)
        effective_ttl = effective_ttl_seconds(ttl_seconds)
        expires_at = datetime.now(timezone.utc) + timedelta(seconds=effective_ttl)
        session_uuid, prefix = uuid4(), validate_branch_prefix(task_id)

        async with _workspace_lock(ws_uuid):
            row = _reserve_session_slot(
                db, ws_uuid=ws_uuid, session_uuid=session_uuid, task_id=task_id,
                driver_name=driver.driver_name, image_ref=clean_image, egress_mode=egress_mode,
                prefix=prefix, repo=clean_repo, credential_id=credential_id, allow_write=allow_write,
                expires_at=expires_at, agent_id=agent_id, user_id=user_id,
            )
        return await self._provision_reserved_session(
            db, driver, row, effective_ttl=effective_ttl, proxy_base_url=proxy_base_url,
        )

    async def sync_repo(
        self,
        db: Session,
        *,
        workspace_id: Any,
        session_id: str,
        grant: Optional[IssuedGitGrant] = None,
        base_ref: str = "main",
        branch_name: Optional[str] = None,
        depth: Optional[int] = 1,
        agent_id: Optional[int] = None,
        proxy_base_url: Optional[str] = None,
    ) -> RepoSyncResult:
        """Clone/sync ONLY the session's bound repo & write posture with a fresh bounded grant."""
        ws_uuid = workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))
        row = _load_active_session(db, ws_uuid, session_id, agent_id=agent_id)
        driver = self._driver_for(row.driver)
        target_branch = branch_name or f"{row.branch_prefix}work"
        if not target_branch.startswith(row.branch_prefix or ""):
            raise SandboxPolicyError(f"Branch '{target_branch}' must start with '{row.branch_prefix}'.")
        clean_depth = max(1, int(depth)) if depth is not None else None
        active_grant = grant
        if active_grant is None:
            remaining = max(60, int((_as_utc(row.expires_at) - datetime.now(timezone.utc)).total_seconds()))
            active_grant = self._issue_bound_grant(
                db, row, effective_ttl=min(1800, remaining), proxy_base_url=proxy_base_url,
            )
            if active_grant is None:
                raise SandboxPolicyError("Sandbox session has no bound repo/credential for sync_repo.")
            row.git_grant_id = active_grant.grant_id
            db.commit()
        try:
            return await driver.sync_repo(
                _session_handle(row), active_grant, base_ref=base_ref, branch_name=target_branch, depth=clean_depth,
            )
        except SandboxSessionRecycledError:
            self._mark_session_recycled(db, row)
            raise

    async def exec(
        self,
        db: Session,
        *,
        workspace_id: Any,
        session_id: str,
        argv: Sequence[str],
        cwd: Optional[str] = None,
        timeout_s: int = DEFAULT_EXEC_TIMEOUT_S,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
        agent_id: Optional[int] = None,
    ) -> ExecResult:
        ws_uuid = workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))
        row = _load_active_session(db, ws_uuid, session_id, agent_id=agent_id)
        driver = self._driver_for(row.driver)
        clean_argv = validate_exec_argv(argv)
        clean_cwd = validate_relative_sandbox_path(cwd) if cwd and cwd != "." else None
        capped_timeout = max(1, min(int(timeout_s), MAX_EXEC_TIMEOUT_S))
        capped_bytes = max(256, min(int(max_output_bytes), DEFAULT_MAX_OUTPUT_BYTES))
        _audit_sandbox_event(db, row, action="sandbox_exec_attempt", success=True, metadata={"argv0": clean_argv[0]})
        try:
            raw = await asyncio.wait_for(
                driver.exec(_session_handle(row), clean_argv, cwd=clean_cwd, timeout_s=capped_timeout),
                timeout=capped_timeout + 15,
            )
        except asyncio.TimeoutError as exc:
            raise SandboxTimeoutError(f"Sandbox command timed out after {capped_timeout}s.") from exc
        except SandboxSessionRecycledError:
            self._mark_session_recycled(db, row)
            raise
        half_cap = capped_bytes // 2
        stdout, trunc_out = truncate_output(raw.stdout, half_cap)
        stderr, trunc_err = truncate_output(raw.stderr, capped_bytes - len(stdout.encode("utf-8")))
        _audit_sandbox_event(
            db, row, action="sandbox_exec", success=raw.exit_code == 0,
            metadata={"argv0": clean_argv[0], "exit_code": raw.exit_code, "duration_ms": raw.duration_ms},
        )
        return ExecResult(
            exit_code=raw.exit_code, stdout=stdout, stderr=stderr,
            duration_ms=raw.duration_ms, truncated=raw.truncated or trunc_out or trunc_err,
        )

    async def copy_files(
        self, db: Session, *, workspace_id: Any, session_id: str, files: Mapping[str, bytes], agent_id: Optional[int] = None,
    ) -> None:
        ws_uuid = workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))
        row = _load_active_session(db, ws_uuid, session_id, agent_id=agent_id)
        driver = self._driver_for(row.driver)
        try:
            await driver.copy_files(_session_handle(row), validate_file_transfer(files))
        except SandboxSessionRecycledError:
            self._mark_session_recycled(db, row)
            raise

    async def read_artifacts(
        self, db: Session, *, workspace_id: Any, session_id: str, paths: Sequence[str], agent_id: Optional[int] = None,
    ) -> Dict[str, bytes]:
        ws_uuid = workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))
        row = _load_active_session(db, ws_uuid, session_id, agent_id=agent_id)
        driver = self._driver_for(row.driver)
        clean_paths = [validate_relative_sandbox_path(p) for p in paths]
        try:
            raw = await driver.read_artifacts(_session_handle(row), clean_paths)
        except SandboxSessionRecycledError:
            self._mark_session_recycled(db, row)
            raise
        total = 0
        bounded: Dict[str, bytes] = {}
        for p, data in raw.items():
            norm = validate_relative_sandbox_path(p)
            if len(data) > MAX_ARTIFACT_FILE_BYTES:
                raise SandboxPathError(f"Artifact '{norm}' exceeds {MAX_ARTIFACT_FILE_BYTES} byte limit.")
            total += len(data)
            if total > MAX_ARTIFACT_TOTAL_BYTES:
                raise SandboxPathError(f"Total artifact read exceeds {MAX_ARTIFACT_TOTAL_BYTES} byte limit.")
            bounded[norm] = data
        return bounded

    def list_sessions(
        self,
        db: Session,
        *,
        workspace_id: Any,
        task_id: Optional[str] = None,
        include_inactive: bool = False,
        statuses: Optional[Sequence[str]] = None,
        limit: int = 25,
        user_id: Optional[str] = None,
    ) -> list[SandboxSession]:
        """List sandbox sessions in a workspace (active/provisioning by default); with ``user_id``, only the
        sessions recorded for it (PRD-299: a server key lists only the sessions its own create recorded)."""
        ws_uuid = workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))
        cap = max(1, min(int(limit), 100))
        q = db.query(SandboxSession).filter(SandboxSession.workspace_id == ws_uuid)
        if user_id is not None:
            q = q.filter(SandboxSession.user_id == user_id)
        if statuses is not None:
            q = q.filter(SandboxSession.status.in_(tuple(statuses)))
        elif not include_inactive:
            q = q.filter(SandboxSession.status.in_((STATUS_ACTIVE, STATUS_PROVISIONING)))
        if task_id and str(task_id).strip():
            q = q.filter(SandboxSession.task_id == str(task_id).strip())
        return q.order_by(SandboxSession.created_at.desc()).limit(cap).all()

    async def destroy_session(
        self,
        db: Session,
        *,
        workspace_id: Any,
        session_id: str,
        final_status: str = STATUS_DESTROYED,
        agent_id: Optional[int] = None,
    ) -> bool:
        """Idempotently destroy sandbox container/pod and immediately revoke ``gtok_*`` grants. With
        ``agent_id`` (an agent's call), a session another agent made is refused as exec, read and sync refuse
        it (``_owned_by_the_agent``), before anything is revoked or stopped."""
        ws_uuid = workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))
        try:
            sid = UUID(str(session_id))
        except (TypeError, ValueError):
            return False
        row = (
            db.query(SandboxSession)
            .filter(SandboxSession.id == sid, SandboxSession.workspace_id == ws_uuid)
            .first()
        )
        if row is None:
            return False
        _owned_by_the_agent(row, agent_id)
        revoke_session_grants(db, str(row.id))
        if row.status in (STATUS_DESTROYED, STATUS_EXPIRED):
            return False
        driver = self._explicit_driver or get_sandbox_driver(row.driver)
        if driver is None:
            logger.warning("Cannot destroy sandbox %s: driver '%s' is not registered in this worker", row.id, row.driver)
            row.status = STATUS_FAILED
            db.commit()
            return False
        row.status = STATUS_DESTROYING
        db.commit()
        try:
            await driver.destroy_session(_session_handle(row))
        except Exception as exc:  # noqa: BLE001 — keep STATUS_FAILED for reaper retry
            logger.warning("Failed destroying sandbox %s via %s: %s", row.id, row.driver, type(exc).__name__)
            row.status = STATUS_FAILED
            db.commit()
            return False
        row.status = final_status
        row.destroyed_at = datetime.now(timezone.utc)
        db.commit()
        _audit_sandbox_event(db, row, action="sandbox_destroy", success=True, metadata={"final_status": final_status})
        return True
