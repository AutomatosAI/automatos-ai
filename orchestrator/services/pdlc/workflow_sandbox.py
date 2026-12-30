"""Lock-free sandbox provisioning and guaranteed teardown for workflow agent steps (PRD-321 §4.6).

Invariants:
- Rule 2 ("No sandbox, no run"): if sandbox creation or repo sync fails, raise cleanly —
  NEVER fall back to running the agent without a sandbox or on the host.
- Rule 3 (single-branch lock): write-enabled workflow sandboxes may push ONLY to one exact
  branch under ``automatos/task-<slug>``, never to ``default_branch``, ``main``, or ``master``.
- Zero leaked sandboxes or grants: ``finally:`` ALWAYS revokes Git grants and destroys the
  sandbox session, even on error or cancellation.
- Zero long-held DB sessions: short DB sessions are opened/closed off the async event loop
  and never stay open while the agent's LLM loop runs.
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, Mapping, Optional, Sequence, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from config import config
from core.database.database import SessionLocal
from core.models.pdlc_apps import DEFAULT_TIMEOUT_SECONDS
from core.models.pdlc_clusters import CLUSTER_STATUS_ONLINE, PdlcClusterAgent, PdlcClusterJob
from core.models.sandbox_git_grants import SandboxGitGrant
from core.models.sandbox_sessions import (
    OWNER_KIND_WORKFLOW_AGENT,
    OWNER_KIND_WORKFLOW_CHECK,
    STATUS_ACTIVE,
    STATUS_PROVISIONING,
    SandboxSession,
)
from modules.tools.discovery.workflow_step_tools import WorkflowStepSandboxContext, a_sandbox_step
from services.git_proxy.grants import GitGrantError, validate_exact_branch
from services.native_github import find_workspace_github_app
from services.pdlc.app_check import (
    DEFAULT_CHECK_IMAGE,
    _sandbox_egress_for_app,
    cancel_run_check_sandboxes,
    find_pdlc_app,
)
from services.pdlc.app_yaml import AppYamlError, validate_branch_name
from services.pdlc.cluster_job_service import enqueue_ephemeral_sandbox_check_job
from services.sandbox.manager import SandboxManager
from services.sandbox.protocol import SandboxError, SandboxPolicyError

logger = logging.getLogger(__name__)

_PROTECTED_BRANCHES = frozenset({"main", "master"})
_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")
DEFAULT_AGENT_SANDBOX_MIN_TTL_S = 900
SANDBOX_STEP_MIN_TOOL_ITERATIONS = 30
SANDBOX_STEP_MIN_TIMEOUT_SECONDS = 420


def apply_workflow_sandbox_caps(
    mode_caps: Dict[str, Any], workflow_sandbox: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Ensure sandboxed workflow coding steps get enough tool iterations and wall-clock time."""
    if not workflow_sandbox:
        return mode_caps
    from config import Config

    base_timeout = mode_caps.get("timeout_seconds")
    effective_timeout = Config.COORDINATOR_TASK_EXECUTION_TIMEOUT if base_timeout is None else base_timeout
    return {
        **mode_caps,
        "max_tool_iterations": max(int(mode_caps.get("max_tool_iterations") or 10), SANDBOX_STEP_MIN_TOOL_ITERATIONS),
        "timeout_seconds": max(int(effective_timeout), SANDBOX_STEP_MIN_TIMEOUT_SECONDS),
    }


@dataclass(frozen=True)
class _AppSandboxConfig:
    app_id: UUID
    repository: str
    default_branch: str
    sandbox_image: str
    egress_mode: str
    package_mirror_url: Optional[str]
    allow_public_registries: bool
    timeout_seconds: int
    credential_id: int


def _build_manager() -> SandboxManager:
    """Factory hook (monkeypatched in tests)."""
    return SandboxManager()


def extract_workflow_sandbox_spec(step: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the ``workflow_sandbox`` spec dict for a prepared step, or None if absent.

    Fail closed (Rule 2): if ``workflow_sandbox`` is present and non-None but not a mapping,
    raise ``SandboxPolicyError`` so a malformed spec never falls through to host execution.
    """
    if "workflow_sandbox" in step and step["workflow_sandbox"] is not None:
        raw = step["workflow_sandbox"]
        if not isinstance(raw, Mapping):
            raise SandboxPolicyError("Malformed workflow_sandbox specification on step.")
        return dict(raw)
    task = step.get("task")
    ctx = getattr(task, "input_context", None) if task is not None else None
    if isinstance(ctx, Mapping) and "workflow_sandbox" in ctx and ctx["workflow_sandbox"] is not None:
        raw = ctx["workflow_sandbox"]
        if not isinstance(raw, Mapping):
            raise SandboxPolicyError("Malformed workflow_sandbox specification in task input_context.")
        return dict(raw)
    return None


def validate_workflow_agent_branch(branch: str, *, default_branch: str, allow_write: bool) -> str:
    """Enforce Rule 3: write-enabled agent sandboxes lock strictly to one ``automatos/task-*`` branch."""
    try:
        clean = validate_branch_name(branch, field="branch")
    except AppYamlError as exc:
        raise SandboxPolicyError(str(exc)) from None
    if allow_write:
        if clean in _PROTECTED_BRANCHES or clean == (default_branch or "").strip():
            raise SandboxPolicyError(
                f"Workflow agent sandbox cannot push to protected or default branch '{clean}'."
            )
        try:
            return validate_exact_branch(clean)
        except GitGrantError as exc:
            raise SandboxPolicyError(str(exc)) from None
    return clean


def _load_app_config(workspace_id: UUID, app_ref: str) -> _AppSandboxConfig:
    db = SessionLocal()
    try:
        app = find_pdlc_app(db, workspace_id, app_ref)
        if app is None:
            raise SandboxPolicyError(f"PDLC app '{app_ref}' not found in this workspace.")
        detected = app.detected_config if isinstance(app.detected_config, Mapping) else {}
        if detected.get("sandbox_mode") == "none":
            raise SandboxPolicyError(
                f"PDLC app '{app.name}' uses sandbox_mode='none' and cannot execute container-sandboxed steps."
            )
        found_gh = find_workspace_github_app(db, workspace_id)
        if found_gh is None:
            raise SandboxPolicyError(
                "GitHub App is not connected for this workspace; cannot provision workflow sandbox."
            )
        egress_mode, mirror_url, allow_public = _sandbox_egress_for_app(app)
        return _AppSandboxConfig(
            app_id=app.id,
            repository=app.repository,
            default_branch=(app.default_branch or "main").strip(),
            sandbox_image=(app.sandbox_image or DEFAULT_CHECK_IMAGE).strip(),
            egress_mode=egress_mode,
            package_mirror_url=mirror_url,
            allow_public_registries=bool(allow_public),
            timeout_seconds=int(app.timeout_seconds or DEFAULT_TIMEOUT_SECONDS),
            credential_id=int(found_gh[0].id),
        )
    finally:
        db.close()


async def _checkout_existing_remote_branch(
    manager: SandboxManager,
    db: Session,
    workspace_id: UUID,
    session_id: str,
    branch: str,
    *,
    default_branch: str,
    allow_write: bool,
) -> None:
    """Probe ``origin`` for ``branch``; fail closed on probe error or missing read-only branch."""
    ref = f"refs/heads/{branch}"
    probe = await manager.exec(
        db, workspace_id=workspace_id, session_id=session_id,
        argv=["git", "ls-remote", "--heads", "origin", ref], cwd="repo", timeout_s=30,
    )
    if probe.exit_code != 0:
        raise SandboxError(f"Failed probing remote branch '{branch}' (exit {probe.exit_code}).")
    found_ref = any(line.endswith(f"\t{ref}") for line in (probe.stdout or "").splitlines())
    if not found_ref:
        if not allow_write and branch != (default_branch or "").strip():
            raise SandboxError(f"Requested read-only branch '{branch}' does not exist on origin.")
        return
    fetched = await manager.exec(
        db, workspace_id=workspace_id, session_id=session_id,
        argv=["git", "fetch", "--depth", "1", "origin", ref], cwd="repo", timeout_s=60,
    )
    if fetched.exit_code != 0:
        raise SandboxError(f"Failed fetching existing remote branch '{branch}' (exit {fetched.exit_code}).")
    checked = await manager.exec(
        db, workspace_id=workspace_id, session_id=session_id,
        argv=["git", "checkout", "-B", branch, "FETCH_HEAD"], cwd="repo", timeout_s=30,
    )
    if checked.exit_code != 0:
        raise SandboxError(f"Failed checking out existing remote branch '{branch}' (exit {checked.exit_code}).")


def _resolve_exact_branch(branch: str, allow_write: bool) -> Optional[str]:
    if not allow_write and not branch.startswith("automatos/task-"):
        return None
    try:
        return validate_exact_branch(branch)
    except GitGrantError:
        if allow_write:
            raise SandboxPolicyError(f"Invalid write branch '{branch}'.") from None
        return None


async def _sync_branch_for_step(
    manager: SandboxManager, db: Session, *, workspace_id: UUID, session_id: str,
    grant: Any, app_cfg: _AppSandboxConfig, sync_branch: str, branch: str, allow_write: bool,
) -> None:
    await manager.sync_repo(
        db, workspace_id=workspace_id, session_id=session_id,
        grant=grant, base_ref=app_cfg.default_branch, branch_name=sync_branch,
    )
    await _checkout_existing_remote_branch(
        manager, db, workspace_id, session_id, branch,
        default_branch=app_cfg.default_branch, allow_write=allow_write,
    )
    if not allow_write:
        await manager.revoke_git_access(db, workspace_id=workspace_id, session_id=session_id)


async def _provision_and_sync(
    manager: SandboxManager,
    *,
    workspace_id: UUID,
    workflow_run_id: UUID,
    step_id: str,
    app_cfg: _AppSandboxConfig,
    branch: str,
    allow_write: bool,
    agent_id: Optional[int],
) -> Tuple[str, WorkflowStepSandboxContext]:
    """Create ``OWNER_KIND_WORKFLOW_AGENT`` sandbox, sync branch, and return ``(session_id, ctx)``."""
    slug = _SLUG_RE.sub("-", (step_id or "step").strip()).strip("-")[:20] or "step"
    task_id = f"wf-{str(workflow_run_id).replace('-', '')[:12]}-{slug}"
    exact_branch = _resolve_exact_branch(branch, allow_write)
    ttl = max(app_cfg.timeout_seconds + 300, DEFAULT_AGENT_SANDBOX_MIN_TTL_S)
    db = await asyncio.to_thread(SessionLocal)
    db_closed, session_id = False, None
    try:
        row, grant = await manager.create_session(
            db, workspace_id=workspace_id, task_id=task_id, image_ref=app_cfg.sandbox_image,
            repo=app_cfg.repository, credential_id=app_cfg.credential_id, allow_write=allow_write,
            egress_mode=app_cfg.egress_mode, ttl_seconds=ttl, agent_id=agent_id,
            owner_kind=OWNER_KIND_WORKFLOW_AGENT, workflow_run_id=workflow_run_id,
            package_mirror_url=app_cfg.package_mirror_url,
            allow_public_registries=app_cfg.allow_public_registries, exact_branch=exact_branch,
        )
        session_id = str(row.id)
        await _sync_branch_for_step(
            manager, db, workspace_id=workspace_id, session_id=session_id, grant=grant,
            app_cfg=app_cfg, sync_branch=exact_branch or f"{row.branch_prefix}work",
            branch=branch, allow_write=allow_write,
        )
        ctx = WorkflowStepSandboxContext(
            session_id=session_id, workflow_run_id=str(workflow_run_id), step_id=step_id,
            app_id=str(app_cfg.app_id), branch=branch, allow_write=allow_write, agent_id=agent_id,
        )
        return session_id, ctx
    except BaseException:
        await asyncio.to_thread(db.close)
        db_closed = True
        if session_id is not None:
            await asyncio.shield(_teardown_session(manager, workspace_id, session_id))
        raise
    finally:
        if not db_closed:
            await asyncio.to_thread(db.close)


async def _teardown_session(manager: SandboxManager, workspace_id: UUID, session_id: str) -> None:
    """Revoke Git grants and destroy the workflow sandbox session (best-effort, never leaks)."""
    db = await asyncio.to_thread(SessionLocal)
    try:
        try:
            await manager.revoke_git_access(db, workspace_id=workspace_id, session_id=session_id)
        except Exception:  # noqa: BLE001 — destroy_session still revokes grants in DB
            logger.debug("Pre-destroy revoke_git_access skipped for workflow sandbox %s", session_id)
        await manager.destroy_session(db, workspace_id=workspace_id, session_id=session_id)
    except Exception:  # noqa: BLE001 — reaper handles any straggler
        logger.warning("Failed destroying workflow_agent sandbox %s during teardown", session_id)
    finally:
        await asyncio.to_thread(db.close)


async def run_in_workflow_sandbox(
    step: Mapping[str, Any],
    *,
    run_io: Callable[[Dict[str, Any]], Awaitable[Any]],
    agent_id: Optional[int] = None,
    manager: Optional[SandboxManager] = None,
) -> Any:
    """Provision, bind, run ``run_io(step)``, and ALWAYS destroy the workflow step's sandbox."""
    spec = extract_workflow_sandbox_spec(step)
    if spec is None:
        return await run_io(dict(step))

    workspace_raw = spec.get("workspace_id") or step.get("workspace_id")
    if not workspace_raw or not spec.get("workflow_run_id") or not spec.get("app_ref"):
        raise SandboxPolicyError("Incomplete workflow_sandbox specification on step.")
    workspace_id = workspace_raw if isinstance(workspace_raw, UUID) else UUID(str(workspace_raw))
    workflow_run_id = UUID(str(spec["workflow_run_id"]))
    step_id = str(spec.get("step_id") or "")
    allow_write = bool(spec.get("allow_write", False))

    app_cfg = await asyncio.to_thread(_load_app_config, workspace_id, str(spec["app_ref"]))
    raw_branch = str(spec.get("branch") or "").strip()
    if not raw_branch and not allow_write:
        raw_branch = app_cfg.default_branch
    clean_branch = validate_workflow_agent_branch(
        raw_branch,
        default_branch=app_cfg.default_branch,
        allow_write=allow_write,
    )
    mgr = manager or _build_manager()
    session_id, ctx = await _provision_and_sync(
        mgr,
        workspace_id=workspace_id,
        workflow_run_id=workflow_run_id,
        step_id=step_id,
        app_cfg=app_cfg,
        branch=clean_branch,
        allow_write=allow_write,
        agent_id=agent_id if agent_id is not None else step.get("agent_id"),
    )
    try:
        with a_sandbox_step(ctx):
            return await run_io(dict(step))
    finally:
        await asyncio.shield(_teardown_session(mgr, workspace_id, session_id))


def revoke_run_sandbox_grants_sync(db: Session, run_id: UUID) -> int:
    """Synchronously revoke DB Git grants for any workflow sandboxes of ``run_id`` (zero network I/O)."""
    rows = (
        db.query(SandboxSession.id)
        .filter(
            SandboxSession.workflow_run_id == run_id,
            SandboxSession.owner_kind.in_((OWNER_KIND_WORKFLOW_AGENT, OWNER_KIND_WORKFLOW_CHECK)),
            SandboxSession.status.in_((STATUS_ACTIVE, STATUS_PROVISIONING)),
        )
        .all()
    )
    if not rows:
        return 0
    session_ids = [str(r[0]) for r in rows]
    now = datetime.now(timezone.utc)
    grants = (
        db.query(SandboxGitGrant)
        .filter(SandboxGitGrant.session_id.in_(session_ids), SandboxGitGrant.revoked_at.is_(None))
        .all()
    )
    for grant in grants:
        grant.revoked_at = now
    return len(grants)


async def run_step_with_workflow_sandbox(
    step: Mapping[str, Any],
    *,
    workflow: bool,
    run_io: Callable[[Dict[str, Any]], Awaitable[Any]],
    agent_id: Optional[int] = None,
    manager: Optional[SandboxManager] = None,
) -> Any:
    """Shared coordinator seam: enforce Rule 2 & workflow-only sandbox binding on every execution path."""
    spec = extract_workflow_sandbox_spec(step)
    if spec is None:
        return await run_io(dict(step))
    if not workflow:
        raise SandboxPolicyError("workflow_sandbox is permitted only for workflow steps.")
    return await run_in_workflow_sandbox(step, run_io=run_io, agent_id=agent_id, manager=manager)


def _list_active_agent_session_ids(workspace_id: UUID, run_id: UUID) -> list[str]:
    db = SessionLocal()
    try:
        rows = (
            db.query(SandboxSession.id)
            .filter(
                SandboxSession.workspace_id == workspace_id,
                SandboxSession.workflow_run_id == run_id,
                SandboxSession.owner_kind == OWNER_KIND_WORKFLOW_AGENT,
                SandboxSession.status.in_((STATUS_ACTIVE, STATUS_PROVISIONING)),
            )
            .all()
        )
        return [str(r[0]) for r in rows]
    finally:
        db.close()


async def cancel_run_agent_sandboxes(
    workspace_id: UUID, run_id: UUID, *, manager: Optional[SandboxManager] = None,
) -> int:
    """Destroy any active/provisioning ``workflow_agent`` sandboxes bound to ``run_id``."""
    session_ids = await asyncio.to_thread(_list_active_agent_session_ids, workspace_id, run_id)
    if not session_ids:
        return 0
    mgr = manager or _build_manager()
    db = await asyncio.to_thread(SessionLocal)
    destroyed = 0
    try:
        for sid in session_ids:
            try:
                await mgr.destroy_session(db, workspace_id=workspace_id, session_id=sid)
                destroyed += 1
            except Exception:  # noqa: BLE001 — reaper handles stragglers
                logger.warning("Best-effort destroy failed for workflow_agent sandbox %s", sid)
    finally:
        await asyncio.to_thread(db.close)
    return destroyed


def has_configured_sandbox_runner() -> bool:
    """Return True when a hosted/local sandbox runner URL or runtime is configured via ``config``.

    Matches ``services/sandbox/bootstrap.py`` token requirements for K8s/local runners while
    also recognizing ``SANDBOX_RUNNER_URL`` and ``SANDBOX_AGENTCORE_RUNTIME_ARN``.
    """
    if str(getattr(config, "SANDBOX_RUNNER_URL", "") or "").strip():
        return True
    if str(getattr(config, "SANDBOX_AGENTCORE_RUNTIME_ARN", "") or "").strip():
        return True
    has_token = bool(str(getattr(config, "SANDBOX_RUNNER_TOKEN", "") or "").strip())
    if has_token and (
        str(getattr(config, "SANDBOX_K8S_RUNNER_URL", "") or "").strip()
        or str(getattr(config, "SANDBOX_LOCAL_RUNNER_URL", "") or "").strip()
    ):
        return True
    return False


def find_ephemeral_sandbox_cluster_agent(db: Session, workspace_id: UUID) -> Optional[PdlcClusterAgent]:
    """Return an online Cluster Agent with an isolated ``sandbox_namespace`` (outside ``allowed_namespaces``)."""
    agents = (
        db.query(PdlcClusterAgent)
        .filter(
            PdlcClusterAgent.workspace_id == workspace_id,
            PdlcClusterAgent.status == CLUSTER_STATUS_ONLINE,
            PdlcClusterAgent.revoked_at.is_(None),
        )
        .order_by(PdlcClusterAgent.last_heartbeat_at.desc().nullslast(), PdlcClusterAgent.created_at.desc())
        .all()
    )
    for agent in agents:
        ns = str(agent.sandbox_namespace or "").strip().lower()
        allowed = {str(item).strip().lower() for item in (agent.allowed_namespaces or [])}
        if ns and ns not in allowed:
            return agent
    return None


def maybe_enqueue_cluster_sandbox_check(
    db: Session,
    workspace_id: UUID,
    *,
    image_ref: str,
    command: Sequence[str],
    timeout_seconds: int = 300,
    actor_id: Optional[int] = None,
) -> Optional[PdlcClusterJob]:
    """Opt-in fallback when ``SANDBOX_RUNNER_URL`` is unset: dispatch check to isolated Cluster Agent sandbox."""
    if has_configured_sandbox_runner():
        return None
    agent = find_ephemeral_sandbox_cluster_agent(db, workspace_id)
    if agent is None:
        return None
    return enqueue_ephemeral_sandbox_check_job(
        db,
        workspace_id,
        agent=agent,
        target_namespace=agent.sandbox_namespace,
        image_ref=image_ref,
        command=command,
        timeout_seconds=timeout_seconds,
        actor_id=actor_id,
    )


async def cancel_all_run_sandboxes(
    workspace_id: UUID, run_id: UUID, *, manager: Optional[SandboxManager] = None,
) -> int:
    """Destroy all lingering ``workflow_agent`` and ``workflow_check`` sandboxes for ``run_id``."""
    agent_count = await cancel_run_agent_sandboxes(workspace_id, run_id, manager=manager)
    check_count = await cancel_run_check_sandboxes(workspace_id, run_id, manager=manager)
    return agent_count + check_count
