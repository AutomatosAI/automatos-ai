"""PRD-321 Wave 2B (D5): Rootless container builds inside run-owned sandboxes.

Security invariants (PRD-321 D4, D5, Rules 1-3, 5, 11):
- Zero Docker socket mounts; runs strictly inside a run-owned ``workflow_check`` sandbox.
- Zero signing keys or registry push credentials enter the sandbox; output is an unsigned
  local OCI tarball + deterministic ``sha256:<64-hex>`` digest in ``/workspace/.automatos-build/``.
- Dockerfile path, context, and optional build command come strictly from the persisted
  ``PdlcApp`` row (protected branch / admin UI only — Rule 5).
- Exact 40-char commit checkout followed immediately by ``revoke_git_access`` BEFORE any
  build command runs (Rule 3).
- Exit 0 without a valid ``/workspace/.automatos-build/digest.txt`` artifact matching
  ``^sha256:[0-9a-f]{64}$`` fails closed as ``could not build`` (Rule 1).
- All logs are secret-redacted and bounded via ``redact_and_bound_log`` (Rule 11).
"""

from __future__ import annotations

import asyncio
import logging
import posixpath
import re
import shlex
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable, Dict, Optional, Tuple, TypeVar
from uuid import UUID

from sqlalchemy.orm import Session

from core.database.database import SessionLocal
from core.models.pdlc_apps import DEFAULT_TIMEOUT_SECONDS, PdlcApp
from core.models.sandbox_sessions import OWNER_KIND_WORKFLOW_CHECK, STATUS_ACTIVE, SandboxSession
from services.native_github import find_workspace_github_app
from services.pdlc.app_check import (
    AppCheckRunningError,
    find_pdlc_app,
    redact_and_bound_log,
)
from services.pdlc.app_yaml import AppYamlError, validate_build_command, validate_relative_repo_path
from services.sandbox.manager import SandboxManager
from services.sandbox.protocol import (
    ExecJobStatus,
    SandboxError,
    SandboxPathError,
    SandboxPolicyError,
    validate_commit_sha,
)

logger = logging.getLogger(__name__)
_T = TypeVar("_T")

BUILD_OUTCOME_SKIPPED = "skipped"
BUILD_OUTCOME_BUILT = "built"
BUILD_OUTCOME_FAILED = "failed"
BUILD_OUTCOME_COULD_NOT_BUILD = "could not build"
ALL_BUILD_OUTCOMES = (
    BUILD_OUTCOME_SKIPPED,
    BUILD_OUTCOME_BUILT,
    BUILD_OUTCOME_FAILED,
    BUILD_OUTCOME_COULD_NOT_BUILD,
)

DEFAULT_DOCKERFILE_PATH = "Dockerfile"
DEFAULT_BUILD_CONTEXT = "."
DEFAULT_BUILD_IMAGE = "moby/buildkit:rootless"
BUILD_DIGEST_ARTIFACT = ".automatos-build/digest.txt"
BUILD_OCI_TAR_SHA_ARTIFACT = ".automatos-build/oci.tar.sha256"
BUILD_RUNNING_MESSAGE = "Building container image in rootless sandbox"
MISSING_DOCKERFILE_EXIT_CODE = 66
MISSING_BUILDER_EXIT_CODE = 67

DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")

# Fixed read-only rootless build dispatcher: receives validated relative Dockerfile ($1) and
# context ($2) strictly as positional argv parameters (never interpolated into the script).
_DEFAULT_ROOTLESS_BUILD_SCRIPT = """
set -e
df="$1"
ctx="$2"
if [ -L "$df" ] || [ ! -f "$df" ]; then
  echo "AUTOMATOS_MISSING_DOCKERFILE: $df" >&2
  exit 66
fi
out_dir="/workspace/.automatos-build"
mkdir -p "$out_dir"
rm -f "$out_dir/oci.tar" "$out_dir/digest.txt" "$out_dir/oci.tar.sha256"
df_dir=$(dirname -- "$df")
df_name=$(basename -- "$df")
if command -v buildctl-daemonless.sh >/dev/null 2>&1; then
  buildctl-daemonless.sh build \
    --frontend dockerfile.v0 \
    --local "context=$ctx" \
    --local "dockerfile=$df_dir" \
    --opt "filename=$df_name" \
    --output "type=oci,dest=$out_dir/oci.tar"
elif command -v executor >/dev/null 2>&1; then
  executor --no-push \
    "--context=dir://$PWD/$ctx" \
    "--dockerfile=$PWD/$df" \
    --tar-path="$out_dir/oci.tar" \
    --digest-file="$out_dir/digest.txt"
elif [ -x /kaniko/executor ]; then
  /kaniko/executor --no-push \
    "--context=dir://$PWD/$ctx" \
    "--dockerfile=$PWD/$df" \
    --tar-path="$out_dir/oci.tar" \
    --digest-file="$out_dir/digest.txt"
else
  echo "AUTOMATOS_NO_ROOTLESS_BUILDER: neither buildctl-daemonless.sh nor kaniko executor found" >&2
  exit 67
fi
if [ -f "$out_dir/oci.tar" ]; then
  if command -v sha256sum >/dev/null 2>&1; then
    tar_sha="sha256:$(sha256sum "$out_dir/oci.tar" | awk '{print $1}')"
  else
    tar_sha=$(python3 -c 'import hashlib,sys;h=hashlib.sha256();f=open(sys.argv[1],"rb");[h.update(c) for c in iter(lambda:f.read(65536),b"")];print("sha256:"+h.hexdigest())' "$out_dir/oci.tar")
  fi
  printf '%s\n' "$tar_sha" > "$out_dir/oci.tar.sha256"
  if [ ! -s "$out_dir/digest.txt" ]; then
    printf '%s\n' "$tar_sha" > "$out_dir/digest.txt"
  fi
fi
""".strip()


@dataclass(frozen=True)
class _BuildPlan:
    """Immutable build parameters loaded from DB before releasing the DB session."""

    app_id: UUID
    repository: str
    folder: str
    default_branch: str
    sandbox_image: str
    timeout_seconds: int
    egress_mode: str
    package_mirror_url: Optional[str]
    allow_public_registries: bool
    credential_id: Optional[int]
    commit: str
    task_id: str
    dockerfile: str
    context: str
    build_argv: Tuple[str, ...]


def _build_manager() -> SandboxManager:
    """Factory hook (monkeypatched in tests)."""
    return SandboxManager()


def _build_task_id(app_id: UUID, run_id: UUID, commit: str) -> str:
    app_tag = str(app_id).replace("-", "")[:8]
    run_tag = str(run_id).replace("-", "")[:12]
    return f"bld-{app_tag}-{commit[:12]}-{run_tag}"


def _build_answer(
    *,
    outcome: str,
    commit: str,
    dockerfile: str = "",
    context: str = "",
    digest: str = "",
    oci_tar_sha256: str = "",
    log: str = "",
) -> Dict[str, Any]:
    return {
        "outcome": outcome,
        "passed": outcome in (BUILD_OUTCOME_BUILT, BUILD_OUTCOME_SKIPPED),
        "skipped": outcome == BUILD_OUTCOME_SKIPPED,
        "commit": commit,
        "digest": digest,
        "oci_tar_sha256": oci_tar_sha256,
        "dockerfile": dockerfile,
        "context": context,
        "log": redact_and_bound_log(log),
    }


def _could_not_build(
    commit: str, reason: str, *, dockerfile: str = "", context: str = "",
) -> Dict[str, Any]:
    return _build_answer(
        outcome=BUILD_OUTCOME_COULD_NOT_BUILD,
        commit=commit,
        dockerfile=dockerfile,
        context=context,
        log=reason,
    )


def _repo_cwd(folder: Optional[str]) -> str:
    try:
        clean = validate_relative_repo_path(str(folder or "."), field="folder", allow_dot=True)
    except AppYamlError as exc:
        raise SandboxError(str(exc)) from None
    return "repo" if clean == "." else posixpath.normpath(f"repo/{clean}")


def _sandbox_egress_for_app(app: PdlcApp) -> Tuple[str, Optional[str], bool]:
    if app.package_mirror_url or app.allow_public_registries:
        return "mirror_allowlist", app.package_mirror_url, bool(app.allow_public_registries)
    return "proxy_only", None, False


def _resolve_build_config(app: PdlcApp) -> Tuple[str, str, Tuple[str, ...]]:
    """Validate and resolve Dockerfile, context, and argv strictly from persisted app config (Rule 5)."""
    dockerfile = validate_relative_repo_path(
        app.dockerfile_path or DEFAULT_DOCKERFILE_PATH,
        field="dockerfile_path",
        allow_dot=False,
    )
    context = validate_relative_repo_path(
        app.container_build_context or DEFAULT_BUILD_CONTEXT,
        field="container_build_context",
        allow_dot=True,
    )
    custom = validate_build_command(app.container_build_command, field="container_build_command")
    if custom:
        return dockerfile, context, tuple(shlex.split(custom))
    argv = ("sh", "-e", "-c", _DEFAULT_ROOTLESS_BUILD_SCRIPT, "_", dockerfile, context)
    return dockerfile, context, argv


def parse_validated_digest(raw: Optional[str]) -> Optional[str]:
    """Return canonical ``sha256:<64-hex>`` digest or None if missing/malformed (Rule 1)."""
    if raw is None:
        return None
    cleaned = str(raw).strip().lower()
    if not cleaned:
        return None
    return cleaned if DIGEST_RE.match(cleaned) else None


def _run_sync_with_session(fn: Callable[..., _T], *args: Any) -> _T:
    sess = SessionLocal()
    try:
        return fn(sess, *args)
    finally:
        sess.close()


async def _run_db(db: Optional[Session], fn: Callable[..., _T], *args: Any) -> _T:
    """Run a short DB function off-loop with a short-lived SessionLocal when ``db`` is None."""
    if db is not None:
        return fn(db, *args)
    return await asyncio.to_thread(_run_sync_with_session, fn, *args)


@asynccontextmanager
async def _scoped_db(db: Optional[Session]) -> AsyncIterator[Session]:
    """Yield caller ``db`` or a short-lived ``SessionLocal`` closed immediately after one call."""
    if db is not None:
        yield db
        return
    sess = await asyncio.to_thread(SessionLocal)
    try:
        yield sess
    finally:
        await asyncio.to_thread(sess.close)


def _make_build_plan(
    db: Session,
    workspace_id: UUID,
    run_id: UUID,
    app: PdlcApp,
    clean_commit: str,
    dockerfile: str,
    context: str,
    build_argv: Tuple[str, ...],
) -> _BuildPlan:
    egress_mode, mirror_url, allow_public = _sandbox_egress_for_app(app)
    found_gh = find_workspace_github_app(db, workspace_id)
    credential_id = int(found_gh[0].id) if found_gh is not None else None
    return _BuildPlan(
        app_id=app.id,
        repository=str(app.repository),
        folder=str(app.folder or "."),
        default_branch=str(app.default_branch or "main"),
        sandbox_image=str(app.sandbox_image or DEFAULT_BUILD_IMAGE),
        timeout_seconds=int(app.timeout_seconds or DEFAULT_TIMEOUT_SECONDS),
        egress_mode=egress_mode,
        package_mirror_url=mirror_url,
        allow_public_registries=allow_public,
        credential_id=credential_id,
        commit=clean_commit,
        task_id=_build_task_id(app.id, run_id, clean_commit),
        dockerfile=dockerfile,
        context=context,
        build_argv=build_argv,
    )


def _preflight_sync(
    db: Session, workspace_id: UUID, run_id: UUID, app_ref: str, clean_commit: str, is_fork: bool,
) -> Tuple[Optional[Dict[str, Any]], Optional[_BuildPlan]]:
    app = find_pdlc_app(db, workspace_id, app_ref)
    if app is None:
        return _could_not_build(clean_commit, f"PDLC app '{app_ref}' not found in this workspace."), None
    if not app.container_build_enabled:
        return (
            _build_answer(
                outcome=BUILD_OUTCOME_SKIPPED,
                commit=clean_commit,
                dockerfile=app.dockerfile_path or "",
                context=app.container_build_context or "",
                log="Container build is disabled for this app.",
            ),
            None,
        )
    if is_fork and not app.allow_forks:
        return (
            _could_not_build(
                clean_commit,
                "Container builds for fork pull requests are disabled for this app.",
                dockerfile=app.dockerfile_path or DEFAULT_DOCKERFILE_PATH,
                context=app.container_build_context or DEFAULT_BUILD_CONTEXT,
            ),
            None,
        )
    try:
        dockerfile, context, build_argv = _resolve_build_config(app)
    except AppYamlError as exc:
        return _could_not_build(clean_commit, str(exc)), None
    return None, _make_build_plan(db, workspace_id, run_id, app, clean_commit, dockerfile, context, build_argv)


def _find_active_build_session_sync(
    db: Session, workspace_id: UUID, run_id: UUID, commit: str, task_id: str,
) -> Optional[Tuple[str, Optional[str]]]:
    row = (
        db.query(SandboxSession.id, SandboxSession.active_exec_job_id)
        .filter(
            SandboxSession.workspace_id == workspace_id,
            SandboxSession.workflow_run_id == run_id,
            SandboxSession.owner_kind == OWNER_KIND_WORKFLOW_CHECK,
            SandboxSession.status == STATUS_ACTIVE,
            SandboxSession.checked_commit == commit,
            SandboxSession.task_id == task_id,
        )
        .order_by(SandboxSession.created_at.desc())
        .first()
    )
    if row is None:
        return None
    return str(row[0]), (str(row[1]) if row[1] else None)


def _update_session_fields_sync(
    db: Session, session_id: str, checked_commit: Optional[str] = None, active_exec_job_id: Optional[str] = None,
) -> None:
    row = db.query(SandboxSession).filter(SandboxSession.id == UUID(session_id)).first()
    if row is None:
        return
    if checked_commit is not None:
        row.checked_commit = checked_commit
    if active_exec_job_id is not None:
        row.active_exec_job_id = active_exec_job_id
    db.commit()


async def _destroy_best_effort(
    manager: SandboxManager, db: Optional[Session], workspace_id: UUID, session_id: str,
) -> None:
    try:
        async with _scoped_db(db) as sess:
            await manager.destroy_session(sess, workspace_id=workspace_id, session_id=session_id)
    except Exception:  # noqa: BLE001 — reaper handles stragglers
        logger.warning("Best-effort destroy failed for container-build sandbox %s", session_id)


async def _read_single_artifact(
    manager: SandboxManager,
    db: Optional[Session],
    workspace_id: UUID,
    session_id: str,
    path: str,
) -> Optional[str]:
    try:
        async with _scoped_db(db) as sess:
            artifacts = await manager.read_artifacts(
                sess, workspace_id=workspace_id, session_id=session_id, paths=[path],
            )
    except (SandboxError, SandboxPathError):
        return None
    raw = artifacts.get(path)
    if raw is None:
        return None
    return raw.decode("utf-8", errors="replace").strip()


async def _read_build_digests(
    manager: SandboxManager,
    db: Optional[Session],
    workspace_id: UUID,
    session_id: str,
) -> Tuple[Optional[str], Optional[str], str]:
    """Read and validate digest artifacts; require ``digest.txt`` strictly (Rule 1 — never trust stdout)."""
    raw_digest = await _read_single_artifact(manager, db, workspace_id, session_id, BUILD_DIGEST_ARTIFACT)
    if raw_digest is None:
        return None, None, "Container build exited 0 without producing a readable sha256 digest artifact."
    digest = parse_validated_digest(raw_digest)
    if digest is None:
        return None, None, f"Container build produced malformed digest artifact ({raw_digest[:80]!r})."
    raw_tar_sha = await _read_single_artifact(manager, db, workspace_id, session_id, BUILD_OCI_TAR_SHA_ARTIFACT)
    tar_sha = parse_validated_digest(raw_tar_sha) or digest
    return digest, tar_sha, ""


def _classify_non_zero_or_terminal(
    *,
    commit: str,
    dockerfile: str,
    context: str,
    status: ExecJobStatus,
    log: str,
) -> Optional[Dict[str, Any]]:
    if status.status in ("timed_out", "cancelled"):
        prefix = "Container build timed out." if status.status == "timed_out" else "Container build was cancelled."
        return _could_not_build(commit, f"{prefix}\n{log}".strip(), dockerfile=dockerfile, context=context)
    if status.exit_code == MISSING_DOCKERFILE_EXIT_CODE or "AUTOMATOS_MISSING_DOCKERFILE" in status.stderr:
        return _could_not_build(
            commit,
            f"Dockerfile '{dockerfile}' not found at commit {commit}.\n{log}".strip(),
            dockerfile=dockerfile,
            context=context,
        )
    if status.exit_code == MISSING_BUILDER_EXIT_CODE or "AUTOMATOS_NO_ROOTLESS_BUILDER" in status.stderr:
        return _could_not_build(
            commit,
            f"No rootless container builder (buildctl/kaniko) available in sandbox image.\n{log}".strip(),
            dockerfile=dockerfile,
            context=context,
        )
    if status.exit_code != 0:
        return _build_answer(
            outcome=BUILD_OUTCOME_FAILED,
            commit=commit,
            dockerfile=dockerfile,
            context=context,
            log=log or f"Container build failed with exit code {status.exit_code}.",
        )
    return None


async def _finalize_build(
    manager: SandboxManager,
    db: Optional[Session],
    workspace_id: UUID,
    session_id: str,
    *,
    plan: _BuildPlan,
    status: ExecJobStatus,
) -> Dict[str, Any]:
    log = redact_and_bound_log(status.stdout, status.stderr)
    try:
        early = _classify_non_zero_or_terminal(
            commit=plan.commit, dockerfile=plan.dockerfile, context=plan.context, status=status, log=log,
        )
        if early is not None:
            return early
        digest, tar_sha, err = await _read_build_digests(manager, db, workspace_id, session_id)
        if digest is None:
            return _could_not_build(
                plan.commit, f"{err}\n{log}".strip(), dockerfile=plan.dockerfile, context=plan.context,
            )
        return _build_answer(
            outcome=BUILD_OUTCOME_BUILT,
            commit=plan.commit,
            dockerfile=plan.dockerfile,
            context=plan.context,
            digest=digest,
            oci_tar_sha256=tar_sha or digest,
            log=log,
        )
    finally:
        await _destroy_best_effort(manager, db, workspace_id, session_id)


async def _poll_or_finalize_build(
    manager: SandboxManager,
    db: Optional[Session],
    workspace_id: UUID,
    session_id: str,
    job_id: str,
    *,
    plan: _BuildPlan,
) -> Dict[str, Any]:
    try:
        async with _scoped_db(db) as sess:
            status = await manager.poll_exec(
                sess, workspace_id=workspace_id, session_id=session_id, job_id=job_id,
            )
    except SandboxError as exc:
        await _destroy_best_effort(manager, db, workspace_id, session_id)
        return _could_not_build(
            plan.commit, f"Sandbox polling failed: {exc}", dockerfile=plan.dockerfile, context=plan.context,
        )
    if status.status == "running":
        raise AppCheckRunningError(BUILD_RUNNING_MESSAGE)
    return await _finalize_build(manager, db, workspace_id, session_id, plan=plan, status=status)


async def _sync_and_start_build(
    manager: SandboxManager,
    db: Optional[Session],
    workspace_id: UUID,
    session_id: str,
    grant: Any,
    *,
    plan: _BuildPlan,
) -> Dict[str, Any]:
    try:
        cwd = _repo_cwd(plan.folder)
        async with _scoped_db(db) as sess:
            await manager.sync_repo(
                sess, workspace_id=workspace_id, session_id=session_id,
                grant=grant, base_ref=plan.default_branch, checkout_commit=plan.commit,
            )
        # Rule 3: revoke Git access BEFORE any untrusted Dockerfile / build step runs.
        async with _scoped_db(db) as sess:
            await manager.revoke_git_access(sess, workspace_id=workspace_id, session_id=session_id)
        async with _scoped_db(db) as sess:
            started = await manager.start_exec(
                sess, workspace_id=workspace_id, session_id=session_id,
                argv=plan.build_argv, cwd=cwd, timeout_s=plan.timeout_seconds,
            )
        await _run_db(db, _update_session_fields_sync, session_id, None, started.job_id)
    except (SandboxPolicyError, SandboxError) as exc:
        await _destroy_best_effort(manager, db, workspace_id, session_id)
        return _could_not_build(plan.commit, str(exc), dockerfile=plan.dockerfile, context=plan.context)
    except BaseException:
        await _destroy_best_effort(manager, db, workspace_id, session_id)
        raise
    return await _poll_or_finalize_build(manager, db, workspace_id, session_id, started.job_id, plan=plan)


async def _provision_and_start_build(
    manager: SandboxManager,
    db: Optional[Session],
    workspace_id: UUID,
    run_id: UUID,
    *,
    plan: _BuildPlan,
) -> Dict[str, Any]:
    try:
        async with _scoped_db(db) as sess:
            session, grant = await manager.create_session(
                sess,
                workspace_id=workspace_id,
                task_id=plan.task_id,
                image_ref=plan.sandbox_image,
                repo=plan.repository,
                credential_id=plan.credential_id,
                allow_write=False,
                egress_mode=plan.egress_mode,
                ttl_seconds=plan.timeout_seconds + 120,
                owner_kind=OWNER_KIND_WORKFLOW_CHECK,
                workflow_run_id=run_id,
                package_mirror_url=plan.package_mirror_url,
                allow_public_registries=plan.allow_public_registries,
            )
            session_id = str(session.id)
    except (SandboxPolicyError, SandboxError) as exc:
        return _could_not_build(plan.commit, str(exc), dockerfile=plan.dockerfile, context=plan.context)

    await _run_db(db, _update_session_fields_sync, session_id, plan.commit, None)
    return await _sync_and_start_build(manager, db, workspace_id, session_id, grant, plan=plan)


async def execute_container_build(
    db: Optional[Session],
    *,
    workspace_id: UUID,
    run_id: UUID,
    app_ref: str,
    commit: str,
    is_fork: bool = False,
    manager: Optional[SandboxManager] = None,
) -> Dict[str, Any]:
    """Run or resume polling a rootless container build inside a run-owned sandbox (PRD-321 D5)."""
    raw_commit = str(commit or "").strip()
    try:
        clean_commit = validate_commit_sha(raw_commit)
    except SandboxError as exc:
        return _could_not_build(raw_commit, str(exc))

    early, plan = await _run_db(db, _preflight_sync, workspace_id, run_id, app_ref, clean_commit, is_fork)
    if early is not None or plan is None:
        return early or _could_not_build(clean_commit, "Container build preflight failed.")

    mgr = manager or _build_manager()
    existing = await _run_db(db, _find_active_build_session_sync, workspace_id, run_id, plan.commit, plan.task_id)
    if existing is not None:
        existing_sid, existing_job = existing
        if existing_job:
            return await _poll_or_finalize_build(mgr, db, workspace_id, existing_sid, existing_job, plan=plan)
        await _destroy_best_effort(mgr, db, workspace_id, existing_sid)
    return await _provision_and_start_build(mgr, db, workspace_id, run_id, plan=plan)
