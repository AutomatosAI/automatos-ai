"""Coding sandbox session lifecycle manager, driver registry, and quotas (PRD-296 S2.1)."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple
from uuid import UUID, uuid4

from sqlalchemy.orm import Session

from config import config
from core import editions
from core.models.sandbox_sessions import (
    ALLOWED_OWNER_KINDS,
    OWNER_KIND_AGENT,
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
    is_exact_branch_scope,
    issue_git_grant,
    revoke_session_grants,
    validate_branch_prefix,
    validate_exact_branch,
    validate_repo_slug,
)
from services.sandbox.byo_credentials import (
    ByoCredentialUnavailableError,
    list_configured_byo_drivers,
    required_credential_type_for,
    resolve_byo_driver_credentials,
)
from services.sandbox.protocol import (
    ALLOWED_EGRESS_MODES,
    DEFAULT_EXEC_TIMEOUT_S,
    DEFAULT_MAX_OUTPUT_BYTES,
    EXEC_JOB_TERMINAL_STATUSES,
    MAX_ARTIFACT_FILE_BYTES,
    MAX_ARTIFACT_TOTAL_BYTES,
    MAX_EXEC_TIMEOUT_S,
    REVOKED_GIT_REMOTE_URL,
    ExecJobStart,
    ExecJobStatus,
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
    validate_commit_sha,
    validate_exec_argv,
    validate_file_transfer,
    validate_job_id,
    validate_relative_sandbox_path,
    validate_sandbox_env,
)
from services.sandbox.session_store import (
    as_utc as _as_utc,
    audit_sandbox_event as _audit_sandbox_event,
    load_active_session as _load_active_session,
    owned_by_the_agent as _owned_by_the_agent,
    reserve_session_slot as _reserve_session_slot,
    resolve_package_egress as _resolve_package_egress,
    session_handle as _session_handle,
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


def _driver_permitted(driver_name: str, caps: editions.EditionCapabilities) -> bool:
    if caps.allows_coding_sandboxes and driver_name in caps.allowed_sandbox_drivers:
        return True
    return bool(
        getattr(caps, "allows_byo_sandboxes", False)
        and driver_name in getattr(caps, "allowed_byo_sandbox_drivers", frozenset())
    )


def _bind_driver_for_workspace(
    driver: SandboxConnector,
    *,
    db: Optional[Session] = None,
    workspace_id: Optional[UUID] = None,
    slot_name: Optional[str] = None,
) -> SandboxConnector:
    if required_credential_type_for(driver.driver_name) is None:
        return driver
    binder = getattr(driver, "for_workspace_credential", None)
    if db is None or workspace_id is None or not callable(binder):
        raise SandboxPolicyError(
            f"BYO sandbox driver '{driver.driver_name}' requires workspace context and credential binding."
        )
    cred_data = resolve_byo_driver_credentials(db, workspace_id, driver.driver_name, slot_name=slot_name)
    return binder(cred_data)


def _select_default_driver_name(
    caps: editions.EditionCapabilities,
    *,
    db: Optional[Session] = None,
    workspace_id: Optional[UUID] = None,
) -> str:
    hosted = [d for d in sorted(caps.allowed_sandbox_drivers) if caps.allows_coding_sandboxes and d in _DRIVERS]
    if hosted:
        return hosted[0]
    allows_byo = bool(getattr(caps, "allows_byo_sandboxes", False))
    byo_allowed = getattr(caps, "allowed_byo_sandbox_drivers", frozenset())
    byo = [d for d in sorted(byo_allowed) if allows_byo and d in _DRIVERS]
    if byo and db is not None and workspace_id is not None:
        configured = set(list_configured_byo_drivers(db, workspace_id))
        configured_byo = [d for d in byo if d in configured]
        if configured_byo:
            return configured_byo[0]
    if byo:
        return byo[0]
    raise SandboxPolicyError("No allowed coding sandbox driver is registered for this edition.")


def resolve_active_driver(
    preferred: Optional[str] = None,
    *,
    db: Optional[Session] = None,
    workspace_id: Optional[UUID] = None,
) -> SandboxConnector:
    """Resolve an edition-allowed registered sandbox driver (hosted/operator or BYO) or raise ``SandboxPolicyError``."""
    caps = editions.current()
    allows_byo = bool(getattr(caps, "allows_byo_sandboxes", False))
    if not caps.allows_coding_sandboxes and not allows_byo:
        raise SandboxPolicyError("Coding sandboxes are disabled in this edition configuration.")
    candidate = (preferred or getattr(config, "SANDBOX_DEFAULT_DRIVER", "") or "").strip()
    if not candidate:
        candidate = _select_default_driver_name(caps, db=db, workspace_id=workspace_id)
    if not _driver_permitted(candidate, caps):
        if required_credential_type_for(candidate) is None and not caps.allows_coding_sandboxes:
            raise SandboxPolicyError("Coding sandboxes are disabled in this edition configuration.")
        raise SandboxPolicyError(f"Sandbox driver '{candidate}' is not permitted in this edition.")
    driver = _DRIVERS.get(candidate)
    if driver is None:
        raise SandboxPolicyError(f"Sandbox driver '{candidate}' is not registered.")
    return _bind_driver_for_workspace(driver, db=db, workspace_id=workspace_id)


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


class SandboxManager:
    """Orchestrates ephemeral sandbox sessions, ``gtok_*`` grants, and bounded execution."""

    def __init__(self, driver: Optional[SandboxConnector] = None) -> None:
        self._explicit_driver = driver

    def _driver_for(
        self,
        preferred: Optional[str] = None,
        *,
        db: Optional[Session] = None,
        workspace_id: Optional[UUID] = None,
    ) -> SandboxConnector:
        if self._explicit_driver is not None:
            caps = editions.current()
            name = self._explicit_driver.driver_name
            if not _driver_permitted(name, caps):
                if required_credential_type_for(name) is None and not caps.allows_coding_sandboxes:
                    raise SandboxPolicyError("Coding sandboxes are disabled in this edition configuration.")
                raise SandboxPolicyError(
                    f"Sandbox driver '{name}' is not permitted in this edition."
                )
            return self._explicit_driver
        return resolve_active_driver(preferred, db=db, workspace_id=workspace_id)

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
        grant_scope = (
            {"exact_branch": row.branch_prefix}
            if is_exact_branch_scope(row.branch_prefix)
            else {"allowed_branch_prefix": row.branch_prefix}
        )
        return issue_git_grant(
            db,
            workspace_id=row.workspace_id,
            task_id=row.task_id,
            credential_id=int(row.credential_id),
            repo=row.repo,
            proxy_base_url=base,
            session_id=str(row.id),
            allow_write=bool(row.allow_write),
            bound_source_ip=row.source_ip,
            ttl_seconds=effective_ttl,
            **grant_scope,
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
        package_mirror_url: Optional[str] = None,
        allow_public_registries: bool = False,
        env: Optional[Mapping[str, str]] = None,
    ) -> Tuple[SandboxSession, Optional[IssuedGitGrant]]:
        handle: Optional[SandboxHandle] = None
        try:
            spec = SandboxSpec(
                session_id=str(row.id), workspace_id=str(row.workspace_id), task_id=row.task_id,
                image_ref=row.image_ref, egress_mode=row.egress_mode, ttl_seconds=effective_ttl,
                git_proxy_url=(proxy_base_url or getattr(config, "GIT_PROXY_BASE_URL", "") or None),
                package_mirror_url=package_mirror_url,
                allow_public_registries=bool(allow_public_registries),
                env=dict(env) if env else {},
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

    def _validate_create_inputs(
        self,
        *,
        egress_mode: str,
        owner_kind: str,
        image_ref: str,
        repo: Optional[str],
        package_mirror_url: Optional[str],
        allow_public_registries: bool,
        env: Optional[Mapping[str, str]],
        workspace_id: Any,
        workflow_run_id: Optional[Any],
    ) -> Tuple[Optional[str], Dict[str, str], str, Optional[str], UUID, Optional[UUID]]:
        if egress_mode not in ALLOWED_EGRESS_MODES:
            raise SandboxPolicyError(f"Unsupported sandbox egress_mode '{egress_mode}'.")
        if owner_kind not in ALLOWED_OWNER_KINDS:
            raise SandboxPolicyError(f"Unsupported sandbox owner_kind '{owner_kind}'.")
        clean_mirror = _resolve_package_egress(
            egress_mode=egress_mode, package_mirror_url=package_mirror_url,
            allow_public_registries=bool(allow_public_registries),
        )
        ws_uuid = workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))
        run_uuid = (
            workflow_run_id if isinstance(workflow_run_id, UUID) else UUID(str(workflow_run_id))
        ) if workflow_run_id is not None else None
        return clean_mirror, validate_sandbox_env(env), _validate_allowed_image(image_ref), (
            validate_repo_slug(repo) if repo else None
        ), ws_uuid, run_uuid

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
        owner_kind: str = OWNER_KIND_AGENT,
        workflow_run_id: Optional[Any] = None,
        package_mirror_url: Optional[str] = None,
        allow_public_registries: bool = False,
        env: Optional[Mapping[str, str]] = None,
        exact_branch: Optional[str] = None,
    ) -> Tuple[SandboxSession, Optional[IssuedGitGrant]]:
        """Create an isolated sandbox session with atomic quota reservation and rollback."""
        clean_mirror, clean_env, clean_image, clean_repo, ws_uuid, run_uuid = self._validate_create_inputs(
            egress_mode=egress_mode, owner_kind=owner_kind, image_ref=image_ref, repo=repo,
            package_mirror_url=package_mirror_url, allow_public_registries=allow_public_registries,
            env=env, workspace_id=workspace_id, workflow_run_id=workflow_run_id,
        )
        driver = self._driver_for(driver_name, db=db, workspace_id=ws_uuid)
        effective_ttl = effective_ttl_seconds(ttl_seconds)
        expires_at = datetime.now(timezone.utc) + timedelta(seconds=effective_ttl)
        prefix = validate_exact_branch(exact_branch) if exact_branch is not None else validate_branch_prefix(task_id)
        session_uuid = uuid4()

        async with _workspace_lock(ws_uuid):
            row = _reserve_session_slot(
                db, ws_uuid=ws_uuid, session_uuid=session_uuid, task_id=task_id,
                driver_name=driver.driver_name, image_ref=clean_image, egress_mode=egress_mode,
                prefix=prefix, repo=clean_repo, credential_id=credential_id, allow_write=allow_write,
                expires_at=expires_at, agent_id=agent_id, user_id=user_id,
                owner_kind=owner_kind, workflow_run_id=run_uuid,
            )
        return await self._provision_reserved_session(
            db, driver, row, effective_ttl=effective_ttl, proxy_base_url=proxy_base_url,
            package_mirror_url=clean_mirror, allow_public_registries=bool(allow_public_registries), env=clean_env,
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
        checkout_commit: Optional[str] = None,
        agent_id: Optional[int] = None,
        caller: str = "system",
        proxy_base_url: Optional[str] = None,
    ) -> RepoSyncResult:
        """Clone/sync ONLY the session's bound repo & write posture with a fresh bounded grant."""
        ws_uuid = workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))
        row = _load_active_session(db, ws_uuid, session_id, agent_id=agent_id, caller=caller)
        driver = self._driver_for(row.driver, db=db, workspace_id=ws_uuid)
        clean_commit = validate_commit_sha(checkout_commit) if checkout_commit is not None else None
        if clean_commit:
            target_branch = None
        elif is_exact_branch_scope(row.branch_prefix):
            target_branch = branch_name or row.branch_prefix
            if target_branch != row.branch_prefix:
                raise SandboxPolicyError(f"Branch '{target_branch}' does not match locked branch '{row.branch_prefix}'.")
        else:
            target_branch = branch_name or f"{row.branch_prefix}work"
            if target_branch and not target_branch.startswith(row.branch_prefix or ""):
                raise SandboxPolicyError(f"Branch '{target_branch}' must start with '{row.branch_prefix}'.")
        clean_depth = max(1, int(depth)) if depth is not None else None
        active_grant = self._ensure_sync_grant(db, row, grant, proxy_base_url)
        try:
            kwargs: Dict[str, Any] = {"base_ref": base_ref, "branch_name": target_branch, "depth": clean_depth}
            if clean_commit is not None:
                kwargs["checkout_commit"] = clean_commit
            result = await driver.sync_repo(_session_handle(row), active_grant, **kwargs)
        except SandboxSessionRecycledError:
            self._mark_session_recycled(db, row)
            raise
        if clean_commit is not None and not (result.head_sha or "").lower().startswith(clean_commit.lower()):
            raise SandboxError(
                f"Checked out commit '{result.head_sha}' does not match requested commit '{clean_commit}'."
            )
        return result

    def _ensure_sync_grant(
        self,
        db: Session,
        row: SandboxSession,
        grant: Optional[IssuedGitGrant],
        proxy_base_url: Optional[str],
    ) -> IssuedGitGrant:
        if grant is not None:
            return grant
        remaining = max(60, int((_as_utc(row.expires_at) - datetime.now(timezone.utc)).total_seconds()))
        active_grant = self._issue_bound_grant(
            db, row, effective_ttl=min(1800, remaining), proxy_base_url=proxy_base_url,
        )
        if active_grant is None:
            raise SandboxPolicyError("Sandbox session has no bound repo/credential for sync_repo.")
        row.git_grant_id = active_grant.grant_id
        db.commit()
        return active_grant

    async def revoke_git_access(
        self,
        db: Session,
        *,
        workspace_id: Any,
        session_id: str,
        caller: str = "system",
    ) -> int:
        """Revoke all Git proxy grants for a session and fail-closed strip its remote URL inside the sandbox."""
        ws_uuid = workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))
        row = _load_active_session(db, ws_uuid, session_id, caller=caller)
        revoked = revoke_session_grants(db, str(row.id))
        row.git_grant_id = None
        db.commit()
        driver = self._driver_for(row.driver, db=db, workspace_id=ws_uuid)
        try:
            res = await driver.exec(
                _session_handle(row),
                ["git", "remote", "set-url", "origin", REVOKED_GIT_REMOTE_URL],
                cwd="repo",
                timeout_s=15,
            )
        except SandboxSessionRecycledError:
            self._mark_session_recycled(db, row)
            raise
        except SandboxError as exc:
            _audit_sandbox_event(
                db, row, action="sandbox_git_revoked", success=False,
                metadata={"revoked_grants": revoked, "error": str(exc)[:200]},
            )
            raise
        if res.exit_code != 0:
            _audit_sandbox_event(
                db, row, action="sandbox_git_revoked", success=False,
                metadata={"revoked_grants": revoked, "exit_code": res.exit_code},
            )
            raise SandboxError(f"Failed to strip git remote URL inside sandbox (exit {res.exit_code}).")
        _audit_sandbox_event(db, row, action="sandbox_git_revoked", success=True, metadata={"revoked_grants": revoked})
        return revoked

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
        caller: str = "system",
        workflow_run_id: Optional[UUID] = None,
        workflow_session_id: Optional[str] = None,
    ) -> ExecResult:
        ws_uuid = workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))
        row = _load_active_session(
            db, ws_uuid, session_id, agent_id=agent_id, caller=caller,
            workflow_run_id=workflow_run_id, workflow_session_id=workflow_session_id,
        )
        driver = self._driver_for(row.driver, db=db, workspace_id=ws_uuid)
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

    async def start_exec(
        self,
        db: Session,
        *,
        workspace_id: Any,
        session_id: str,
        argv: Sequence[str],
        cwd: Optional[str] = None,
        timeout_s: int = DEFAULT_EXEC_TIMEOUT_S,
        env: Optional[Mapping[str, str]] = None,
        agent_id: Optional[int] = None,
        caller: str = "system",
    ) -> ExecJobStart:
        """Start an asynchronous sandbox command bounded by the session's remaining TTL."""
        ws_uuid = workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))
        row = _load_active_session(db, ws_uuid, session_id, agent_id=agent_id, caller=caller)
        driver = self._driver_for(row.driver, db=db, workspace_id=ws_uuid)
        clean_argv = validate_exec_argv(argv)
        clean_cwd = validate_relative_sandbox_path(cwd) if cwd and cwd != "." else None
        clean_env = validate_sandbox_env(env)
        remaining = max(1, int((_as_utc(row.expires_at) - datetime.now(timezone.utc)).total_seconds()))
        max_timeout = min(effective_ttl_seconds(None), remaining)
        capped_timeout = max(1, min(int(timeout_s), max_timeout))
        _audit_sandbox_event(db, row, action="sandbox_exec_start", success=True, metadata={"argv0": clean_argv[0]})
        try:
            return await driver.start_exec(
                _session_handle(row), clean_argv, cwd=clean_cwd, timeout_s=capped_timeout, env=clean_env or None,
            )
        except SandboxSessionRecycledError:
            self._mark_session_recycled(db, row)
            raise

    async def poll_exec(
        self,
        db: Session,
        *,
        workspace_id: Any,
        session_id: str,
        job_id: str,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
        agent_id: Optional[int] = None,
        caller: str = "system",
    ) -> ExecJobStatus:
        """Poll an asynchronous sandbox command and return bounded output."""
        ws_uuid = workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))
        row = _load_active_session(db, ws_uuid, session_id, agent_id=agent_id, caller=caller)
        driver = self._driver_for(row.driver, db=db, workspace_id=ws_uuid)
        clean_job_id = validate_job_id(job_id)
        try:
            raw = await driver.poll_exec(_session_handle(row), clean_job_id)
        except SandboxSessionRecycledError:
            self._mark_session_recycled(db, row)
            raise
        capped_bytes = max(256, min(int(max_output_bytes), DEFAULT_MAX_OUTPUT_BYTES))
        stdout, t_out = truncate_output(raw.stdout, capped_bytes // 2)
        stderr, t_err = truncate_output(raw.stderr, capped_bytes - len(stdout.encode("utf-8")))
        if raw.status in EXEC_JOB_TERMINAL_STATUSES:
            _audit_sandbox_event(
                db, row, action="sandbox_exec_complete", success=raw.exit_code == 0,
                metadata={"job_id": raw.job_id, "status": raw.status, "exit_code": raw.exit_code},
            )
        return ExecJobStatus(
            job_id=raw.job_id, status=raw.status, exit_code=raw.exit_code,
            stdout=stdout, stderr=stderr, duration_ms=raw.duration_ms,
            truncated=raw.truncated or t_out or t_err,
        )

    async def cancel_exec(
        self,
        db: Session,
        *,
        workspace_id: Any,
        session_id: str,
        job_id: str,
        agent_id: Optional[int] = None,
        caller: str = "system",
    ) -> None:
        """Cancel a running asynchronous sandbox command."""
        ws_uuid = workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))
        row = _load_active_session(db, ws_uuid, session_id, agent_id=agent_id, caller=caller)
        driver = self._driver_for(row.driver, db=db, workspace_id=ws_uuid)
        clean_job_id = validate_job_id(job_id)
        try:
            await driver.cancel_exec(_session_handle(row), clean_job_id)
        except SandboxSessionRecycledError:
            self._mark_session_recycled(db, row)
            raise
        _audit_sandbox_event(db, row, action="sandbox_exec_cancel", success=True, metadata={"job_id": clean_job_id})

    async def copy_files(
        self,
        db: Session,
        *,
        workspace_id: Any,
        session_id: str,
        files: Mapping[str, bytes],
        agent_id: Optional[int] = None,
        caller: str = "system",
    ) -> None:
        ws_uuid = workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))
        row = _load_active_session(db, ws_uuid, session_id, agent_id=agent_id, caller=caller)
        driver = self._driver_for(row.driver, db=db, workspace_id=ws_uuid)
        try:
            await driver.copy_files(_session_handle(row), validate_file_transfer(files))
        except SandboxSessionRecycledError:
            self._mark_session_recycled(db, row)
            raise

    async def read_artifacts(
        self,
        db: Session,
        *,
        workspace_id: Any,
        session_id: str,
        paths: Sequence[str],
        agent_id: Optional[int] = None,
        caller: str = "system",
        workflow_run_id: Optional[UUID] = None,
        workflow_session_id: Optional[str] = None,
    ) -> Dict[str, bytes]:
        ws_uuid = workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))
        row = _load_active_session(
            db, ws_uuid, session_id, agent_id=agent_id, caller=caller,
            workflow_run_id=workflow_run_id, workflow_session_id=workflow_session_id,
        )
        driver = self._driver_for(row.driver, db=db, workspace_id=ws_uuid)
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
        exclude_owner_kinds: Optional[Sequence[str]] = None,
    ) -> list[SandboxSession]:
        """List sandbox sessions in a workspace (active/provisioning by default); with ``user_id``, only the
        sessions recorded for it (PRD-299: a server key lists only the sessions its own create recorded)."""
        ws_uuid = workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))
        cap = max(1, min(int(limit), 100))
        q = db.query(SandboxSession).filter(SandboxSession.workspace_id == ws_uuid)
        if user_id is not None:
            q = q.filter(SandboxSession.user_id == user_id)
        if exclude_owner_kinds:
            q = q.filter(~SandboxSession.owner_kind.in_(tuple(exclude_owner_kinds)))
        if statuses is not None:
            q = q.filter(SandboxSession.status.in_(tuple(statuses)))
        elif not include_inactive:
            q = q.filter(SandboxSession.status.in_((STATUS_ACTIVE, STATUS_PROVISIONING)))
        if task_id and str(task_id).strip():
            q = q.filter(SandboxSession.task_id == str(task_id).strip())
        return q.order_by(SandboxSession.created_at.desc()).limit(cap).all()

    def _resolve_destroy_driver(
        self, db: Session, row: SandboxSession, ws_uuid: UUID,
    ) -> Tuple[Optional[SandboxConnector], bool]:
        """Resolve the driver for teardown; second bool is True when BYO workspace credential is gone."""
        if self._explicit_driver is not None:
            return self._explicit_driver, False
        registered = get_sandbox_driver(row.driver)
        if registered is None:
            return None, False
        try:
            return _bind_driver_for_workspace(registered, db=db, workspace_id=ws_uuid), False
        except ByoCredentialUnavailableError:
            return None, True
        except SandboxPolicyError:
            return None, False

    def _finalize_destroyed_session(self, db: Session, row: SandboxSession, final_status: str) -> None:
        row.status, row.destroyed_at = final_status, datetime.now(timezone.utc)
        db.commit()
        _audit_sandbox_event(db, row, action="sandbox_destroy", success=True, metadata={"final_status": final_status})

    async def destroy_session(
        self,
        db: Session,
        *,
        workspace_id: Any,
        session_id: str,
        final_status: str = STATUS_DESTROYED,
        agent_id: Optional[int] = None,
        caller: str = "system",
    ) -> bool:
        """Idempotently destroy sandbox container/pod and immediately revoke ``gtok_*`` grants."""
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
        _owned_by_the_agent(row, agent_id, caller=caller)
        revoke_session_grants(db, str(row.id))
        if row.status in (STATUS_DESTROYED, STATUS_EXPIRED):
            return False
        driver, byo_cred_missing = self._resolve_destroy_driver(db, row, ws_uuid)
        if byo_cred_missing or driver is None:
            reason = "BYO credential unavailable" if byo_cred_missing else f"driver '{row.driver}' unregistered"
            logger.warning("Deferring sandbox %s cleanup (%s); keeping STATUS_FAILED for retry", row.id, reason)
            row.status = STATUS_FAILED
            db.commit()
            return False
        row.status = STATUS_DESTROYING
        db.commit()
        from services.trajectories.journal import harvest_driver_journal_safely
        await harvest_driver_journal_safely(
            db, driver=driver, workspace_id=ws_uuid, session_id=str(row.id),
            remote_session_id=getattr(row, "remote_session_id", None),
            title=f"Sandbox {row.driver} ({row.id})",
        )
        try:
            await driver.destroy_session(_session_handle(row))
        except Exception as exc:  # noqa: BLE001 — keep STATUS_FAILED for reaper retry
            logger.warning("Failed destroying sandbox %s via %s: %s", row.id, row.driver, type(exc).__name__)
            row.status = STATUS_FAILED
            db.commit()
            return False
        self._finalize_destroyed_session(db, row, final_status)
        return True
