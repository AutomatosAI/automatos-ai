"""PRD-322 Wave 2 (US-204) — Commit-pinned Firebase Hosting preview & live-promote workflow checks."""
from __future__ import annotations

import asyncio
import base64
import posixpath
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Tuple
from uuid import UUID

from core import editions
from core.credentials.external_sources import SOURCE_INTERNAL
from core.credentials.resolver import resolve_credential_row_sync
from core.database.database import SessionLocal
from core.models.approval_grants import SUBJECT_WORKFLOW_STEP, ApprovalGrant, GrantStatus
from core.models.credentials import Credential, CredentialType
from core.models.workflow_definitions import WorkflowRun, WorkflowVersion
from core.services.approval_grants import is_authorising
from core.workspaces.audit import AuditLog, AuditService
from services.deploy_targets.firebase_auth import infer_firebase_auth_mode
from services.deploy_targets.firebase_errors import (
    PROJECT_ID_RE,
    SITE_ID_RE,
    FirebaseHostingError,
    parse_expire_ttl_seconds,
    validate_channel_id,
    validate_project_id,
    validate_site_id,
)
from services.deploy_targets.firebase_hosting import (
    MAX_DEPLOY_FILES,
    MAX_SINGLE_FILE_BYTES,
    MAX_TOTAL_DEPLOY_BYTES,
    PreviewDeployResult,
    PromotionApproval,
)
from services.deploy_targets.protocol import (
    DeployTargetError,
    DeployTargetProvider,
    LivePromoteOutput,
    PreviewDeployOutput,
)
from services.deploy_targets.registry import (
    get_hosting_provider,
    is_hosting_provider,
    list_hosting_provider_ids,
)
from services.sandbox.protocol import SandboxError, validate_commit_sha
from services.workflow_engine.checks import github as gh_checks
from services.workflow_engine.checks.base import Answer, Call, CheckFailed, NoAnswer
from services.workflow_engine.checks.github_pr import _split_repo

DEPLOY_PERMISSION = "workspace:manage"
_GET_TREE = "GITHUB_GET_A_TREE"
_GET_BLOB = "GITHUB_GET_A_BLOB"
_ALLOWED_BLOB_MODES = frozenset({"100644", "100755"})
_FORBIDDEN_TREE_MODES = frozenset({"120000", "160000"})
_BLOB_FETCH_WORKERS = 8
_ALLOWED_MERGE_CHECKS = frozenset({"pdlc.merge-site-pr", "github.merge"})
_PREVIEW_OUTPUT_KEYS = (
    "commit_sha", "version_name", "site_id", "channel_id",
    "preview_url", "credential_id", "content_manifest_sha256",
)
_TRANSIENT_FIREBASE_CODES = frozenset({
    "FIREBASE_NETWORK_ERROR",
    "RESOURCE_EXHAUSTED",
    "TOKEN_EXCHANGE_NETWORK",
    "OAUTH_TRANSIENT_ERROR",
})


def _normalize_public_dir(raw: str) -> str:
    cleaned = str(raw or "").strip().strip("/")
    if not cleaned or cleaned == ".":
        return ""
    if "\x00" in cleaned or "\\" in cleaned:
        raise CheckFailed("public_dir contains invalid characters.")
    norm = posixpath.normpath(cleaned)
    if norm in (".", "..") or norm.startswith("../") or "/../" in f"/{norm}/":
        raise CheckFailed("public_dir cannot traverse outside the repository.")
    if any(seg.startswith(".") for seg in norm.split("/")):
        raise CheckFailed("public_dir cannot reference hidden dot-directories.")
    return norm


def _is_hidden_path(rel_path: str) -> bool:
    return any(seg.startswith(".") for seg in rel_path.split("/") if seg)


def _extract_blob_candidate(entry: Any, prefix: str) -> Optional[Tuple[str, str, int]]:
    if not isinstance(entry, Mapping):
        return None
    raw_path = str(entry.get("path") or "").strip()
    if not raw_path:
        return None
    if prefix:
        if not raw_path.startswith(prefix):
            return None
        rel = raw_path[len(prefix):]
    else:
        rel = raw_path
    if _is_hidden_path(rel):
        return None
    etype = str(entry.get("type") or "")
    mode = str(entry.get("mode") or "")
    if etype == "tree":
        return None
    if mode in _FORBIDDEN_TREE_MODES or etype != "blob" or mode not in _ALLOWED_BLOB_MODES:
        raise CheckFailed(f"Refusing to deploy unsupported GitHub tree entry '{raw_path}' (mode={mode}).")
    size = int(entry.get("size") or 0)
    if size > MAX_SINGLE_FILE_BYTES:
        raise CheckFailed(f"File '{rel}' exceeds the 5 MiB deploy limit.")
    blob_sha = str(entry.get("sha") or "").strip()
    if not blob_sha:
        raise CheckFailed(f"Tree entry '{raw_path}' is missing a blob SHA.")
    return rel, blob_sha, size


def _select_deployable_blobs(tree_entries: Any, *, public_dir: str) -> List[Tuple[str, str]]:
    if not isinstance(tree_entries, list):
        raise CheckFailed("GitHub returned an unreadable repository tree.")
    prefix = f"{public_dir}/" if public_dir else ""
    selected: List[Tuple[str, str]] = []
    total_size = 0
    for entry in tree_entries:
        candidate = _extract_blob_candidate(entry, prefix)
        if candidate is None:
            continue
        rel, blob_sha, size = candidate
        total_size += size
        if total_size > MAX_TOTAL_DEPLOY_BYTES:
            raise CheckFailed("Selected site files exceed the 20 MiB total deploy limit.")
        selected.append((rel, blob_sha))
        if len(selected) > MAX_DEPLOY_FILES:
            raise CheckFailed(f"Selected site exceeds the maximum of {MAX_DEPLOY_FILES} files.")
    if not selected:
        raise CheckFailed("No deployable static files found at the pinned commit.")
    return selected


def _decode_blob_bytes(blob: Mapping[str, Any], rel_path: str) -> bytes:
    raw = blob.get("content")
    if not isinstance(raw, str):
        raise CheckFailed(f"GitHub returned unreadable blob content for '{rel_path}'.")
    encoding = str(blob.get("encoding") or "base64").strip().lower()
    if encoding == "base64":
        try:
            data = base64.b64decode(raw.encode("ascii"), validate=False)
        except Exception as exc:
            raise CheckFailed(f"Failed to decode base64 blob for '{rel_path}'.") from exc
    else:
        data = raw.encode("utf-8")
    if len(data) > MAX_SINGLE_FILE_BYTES:
        raise CheckFailed(f"Decoded file '{rel_path}' exceeds the 5 MiB deploy limit.")
    return data


async def _fetch_commit_files(
    workspace_id: UUID, *, owner: str, repo: str, commit_sha: str, public_dir: str
) -> Dict[str, bytes]:
    async with gh_checks.reading(workspace_id) as ask:
        tree_resp = await ask(_GET_TREE, {"owner": owner, "repo": repo, "tree_sha": commit_sha, "recursive": "1"})
    if bool(tree_resp.get("truncated")):
        raise CheckFailed("Repository tree is truncated; specify a narrower public_dir to deploy safely.")
    blobs = _select_deployable_blobs(tree_resp.get("tree"), public_dir=public_dir)
    queue: asyncio.Queue[Tuple[str, str]] = asyncio.Queue()
    for item in blobs:
        queue.put_nowait(item)
    files: Dict[str, bytes] = {}
    total_bytes = [0]

    async def _worker() -> None:
        async with gh_checks.reading(workspace_id) as worker_ask:
            while not queue.empty():
                rel_path, blob_sha = queue.get_nowait()
                blob = await worker_ask(_GET_BLOB, {"owner": owner, "repo": repo, "file_sha": blob_sha})
                data = _decode_blob_bytes(blob, rel_path)
                total_bytes[0] += len(data)
                if total_bytes[0] > MAX_TOTAL_DEPLOY_BYTES:
                    raise CheckFailed("Decoded deploy bundle exceeds the 20 MiB total limit.")
                files[rel_path] = data

    worker_count = min(_BLOB_FETCH_WORKERS, len(blobs))
    await asyncio.gather(*(_worker() for _ in range(worker_count)))
    return files


def _load_hosting_credential_sync(
    workspace_id: UUID, credential_id: int
) -> Tuple[int, str, str, Dict[str, Any]]:
    db = SessionLocal()
    try:
        row = (
            db.query(Credential, CredentialType.name)
            .join(CredentialType, CredentialType.id == Credential.credential_type_id)
            .filter(
                Credential.id == credential_id,
                Credential.workspace_id == workspace_id,
                Credential.is_active.is_(True),
            )
            .first()
        )
        if row is None or not is_hosting_provider(row[1]):
            supported = ", ".join(list_hosting_provider_ids()) or "google_firebase_hosting"
            raise CheckFailed(f"Active hosting deploy credential ({supported}) not found in this workspace.")
        cred = row[0]
        cred_data = resolve_credential_row_sync(db, cred, service_name="pdlc_deploy")
        source_kind = getattr(cred, "source_kind", SOURCE_INTERNAL) or SOURCE_INTERNAL
        return int(cred.id), str(row[1]), source_kind, dict(cred_data)
    finally:
        db.rollback()
        db.close()


def _open_oauth_refresh_session_sync(cred_id: int) -> Tuple[Any, Optional[Credential]]:
    db = SessionLocal()
    try:
        cred = db.get(Credential, cred_id)
        return db, cred
    finally:
        db.rollback()


def _close_session_sync(db: Any) -> None:
    try:
        db.rollback()
    finally:
        db.close()


def _is_transient_deploy_error(exc: Exception) -> bool:
    if isinstance(exc, DeployTargetError):
        return exc.transient or (exc.status_code or 0) >= 500
    if isinstance(exc, FirebaseHostingError):
        return exc.code in _TRANSIENT_FIREBASE_CODES or (exc.status_code or 0) >= 500
    return False


class _ProviderExecutorAdapter:
    """Dispatches workflow deploy checks through any registered ``DeployTargetProvider``."""

    def __init__(
        self,
        *,
        provider: DeployTargetProvider,
        cred_id: int,
        source_kind: str,
        cred_data: Dict[str, Any],
        workspace_id: UUID,
    ) -> None:
        self._provider = provider
        self._cred_id = cred_id
        self._source_kind = source_kind
        self._cred_data = cred_data
        self._workspace_id = workspace_id

    def _needs_oauth_refresh(self) -> bool:
        return (
            self._provider.provider_id == "google_firebase_hosting"
            and infer_firebase_auth_mode(self._cred_data) == "oauth2_pkce"
            and self._source_kind == SOURCE_INTERNAL
        )

    async def _open_refresh(self) -> Tuple[Any, Optional[Credential]]:
        if not self._needs_oauth_refresh():
            return None, None
        return await asyncio.to_thread(_open_oauth_refresh_session_sync, self._cred_id)

    async def deploy_preview(
        self,
        files: Mapping[str, bytes],
        *,
        channel_id: str,
        expire_ttl: str = "7d",
        release_message: Optional[str] = None,
    ) -> PreviewDeployOutput:
        db_ref, live_cred = await self._open_refresh()
        try:
            return await self._provider.deploy_preview(
                self._cred_data,
                files,
                channel_or_branch=channel_id,
                expire_ttl=expire_ttl,
                release_message=release_message,
                db=db_ref,
                credential=live_cred,
                workspace_id=self._workspace_id,
            )
        finally:
            if db_ref is not None:
                await asyncio.to_thread(_close_session_sync, db_ref)

    async def promote_live(
        self,
        preview_ref: Any,
        *,
        requested_version_name: str,
        approval_grant: Optional[PromotionApproval],
    ) -> LivePromoteOutput:
        if isinstance(preview_ref, PreviewDeployOutput):
            preview_out = preview_ref
        else:
            preview_out = PreviewDeployOutput(
                provider=self._provider.provider_id,
                target_ref=str(getattr(preview_ref, "target_ref", None) or getattr(preview_ref, "site_id", "")),
                channel_or_branch=str(getattr(preview_ref, "channel_or_branch", None) or getattr(preview_ref, "channel_id", "")),
                version_ref=str(getattr(preview_ref, "version_ref", None) or getattr(preview_ref, "version_name", "")),
                preview_url=str(getattr(preview_ref, "preview_url", "") or ""),
                release_ref=str(getattr(preview_ref, "release_ref", None) or getattr(preview_ref, "release_name", "")),
                file_count=int(getattr(preview_ref, "file_count", 0) or 0),
                uploaded_count=int(getattr(preview_ref, "uploaded_count", 0) or 0),
                content_manifest_sha256=str(getattr(preview_ref, "content_manifest_sha256", "") or ""),
            )
        db_ref, live_cred = await self._open_refresh()
        try:
            return await self._provider.promote_live(
                self._cred_data,
                preview_out,
                requested_version_ref=requested_version_name,
                approval_grant=approval_grant,
                db=db_ref,
                credential=live_cred,
                workspace_id=self._workspace_id,
            )
        finally:
            if db_ref is not None:
                await asyncio.to_thread(_close_session_sync, db_ref)

    async def get_channel_release_info(self, channel_id: str) -> Optional[Dict[str, str]]:
        getter = getattr(self._provider, "get_channel_release_info", None)
        if getter is None:
            return None
        db_ref, live_cred = await self._open_refresh()
        try:
            _, info = await getter(
                self._cred_data,
                channel_id,
                db=db_ref,
                credential=live_cred,
                workspace_id=self._workspace_id,
            )
            return info
        finally:
            if db_ref is not None:
                await asyncio.to_thread(_close_session_sync, db_ref)

    async def get_live_release_info(self) -> Optional[Dict[str, str]]:
        getter = getattr(self._provider, "get_live_release_info", None)
        if getter is None:
            return None
        db_ref, live_cred = await self._open_refresh()
        try:
            _, info = await getter(
                self._cred_data,
                db=db_ref,
                credential=live_cred,
                workspace_id=self._workspace_id,
            )
            return info
        finally:
            if db_ref is not None:
                await asyncio.to_thread(_close_session_sync, db_ref)


def _extract_provider_coordinates(cred_type_name: str, cred_id: int, cred_data: Mapping[str, Any]) -> Tuple[str, str]:
    if cred_type_name == "google_firebase_hosting":
        try:
            project_id = validate_project_id(str(cred_data.get("project_id") or ""))
            site_id = validate_site_id(str(cred_data.get("site_id") or ""), fallback_project_id=project_id)
            return project_id, site_id
        except FirebaseHostingError as exc:
            raise CheckFailed(exc.user_message) from exc
    scope_ref = str(cred_data.get("project_id") or cred_data.get("region") or cred_type_name).strip()
    target_ref = str(cred_data.get("site_id") or cred_data.get("app_id") or cred_data.get("target_ref") or cred_id).strip()
    return scope_ref, target_ref


async def _resolve_executor(
    workspace_id: UUID, credential_id: int
) -> Tuple[Any, str, str]:
    cred_id, cred_type_name, source_kind, cred_data = await asyncio.to_thread(
        _load_hosting_credential_sync, workspace_id, credential_id
    )
    provider = get_hosting_provider(cred_type_name)
    if provider is None:
        raise CheckFailed(f"No deploy target provider registered for '{cred_type_name}'.")
    scope_ref, target_ref = _extract_provider_coordinates(cred_type_name, cred_id, cred_data)
    adapter = _ProviderExecutorAdapter(
        provider=provider,
        cred_id=cred_id,
        source_kind=source_kind,
        cred_data=cred_data,
        workspace_id=workspace_id,
    )
    return adapter, scope_ref, target_ref


async def do_deploy_preview(call: Call) -> Answer:
    """Read pinned commit files from GitHub and deploy to a registered hosting preview target."""
    from services.pdlc.site_checks import verify_zero_sandbox_site_app_sync

    repo_raw = str(call.inputs.get("repo") or "").strip()
    clean_repo, owner, repo = _split_repo(repo_raw)
    try:
        commit_sha = validate_commit_sha(str(call.inputs.get("commit") or "").strip())
        channel_id = validate_channel_id(str(call.inputs.get("channel_id") or "").strip())
        parse_expire_ttl_seconds(str(call.inputs.get("expire_ttl") or "7d"))
        credential_id = int(call.inputs.get("credential_id") or 0)
    except (SandboxError, FirebaseHostingError, TypeError, ValueError) as exc:
        raise CheckFailed(str(exc)) from exc
    if credential_id < 1:
        raise CheckFailed("credential_id must be a positive integer.")

    await asyncio.to_thread(
        verify_zero_sandbox_site_app_sync,
        call.workspace_id,
        clean_repo,
        expected_credential_id=credential_id,
    )
    public_dir = _normalize_public_dir(str(call.inputs.get("public_dir") or ""))
    expire_ttl = str(call.inputs.get("expire_ttl") or "7d").strip()
    files = await _fetch_commit_files(
        call.workspace_id, owner=owner, repo=repo, commit_sha=commit_sha, public_dir=public_dir
    )
    executor, _, _ = await _resolve_executor(call.workspace_id, credential_id)
    release_tag = f"automatos:{call.run_id}:{commit_sha}"
    try:
        res = await executor.deploy_preview(
            files, channel_id=channel_id, expire_ttl=expire_ttl, release_message=release_tag
        )
    except (FirebaseHostingError, DeployTargetError) as exc:
        if _is_transient_deploy_error(exc):
            raise NoAnswer(exc.user_message) from exc
        raise CheckFailed(exc.user_message) from exc
    return {
        "commit_sha": commit_sha,
        "version_name": getattr(res, "version_ref", None) or res.version_name,
        "site_id": getattr(res, "target_ref", None) or res.site_id,
        "channel_id": getattr(res, "channel_or_branch", None) or res.channel_id,
        "preview_url": res.preview_url,
        "credential_id": credential_id,
        "content_manifest_sha256": res.content_manifest_sha256,
    }


def _actor_numeric_id(raw: Optional[str]) -> Optional[int]:
    text = str(raw or "").strip()
    if text.startswith("user:"):
        text = text[5:].strip()
    return int(text) if text.isdigit() else None


def _verify_workflow_step_declarations(
    db: Any, run: WorkflowRun, *, preview_step_id: str, merge_step_id: str, approval_step_id: str
) -> Mapping[str, Any]:
    """Verify the saved WorkflowVersion binds preview, merge, and approval step IDs to real step kinds."""
    from services.workflow_engine import store

    saved = db.get(WorkflowVersion, (run.definition_id, run.version))
    if saved is None:
        raise CheckFailed("Cannot promote: saved workflow version for this run could not be verified.")
    try:
        body = store.body_of(saved)
    except Exception as exc:  # noqa: BLE001 — fail closed on malformed saved workflow
        raise CheckFailed(f"Cannot promote: could not parse workflow version: {exc}") from None
    steps = body.get("steps") if isinstance(body, Mapping) else ()
    by_id = {str(s.get("id")): s for s in (steps or ()) if isinstance(s, Mapping) and s.get("id")}
    prev_decl = by_id.get(preview_step_id)
    if prev_decl is None or prev_decl.get("check") != "pdlc.deploy-preview":
        raise CheckFailed("Cannot promote: workflow version does not bind preview_step_id to pdlc.deploy-preview.")
    merge_decl = by_id.get(merge_step_id)
    if merge_decl is None or merge_decl.get("check") not in _ALLOWED_MERGE_CHECKS:
        raise CheckFailed("Cannot promote: workflow version does not bind merge_step_id to a PR merge check.")
    appr_decl = by_id.get(approval_step_id)
    if appr_decl is None or "approval" not in appr_decl:
        raise CheckFailed("Cannot promote: workflow version does not declare approval_step_id as an approval step.")
    return merge_decl


def _merge_step_matches_commit(
    merge_decl: Mapping[str, Any], merge_ans: Mapping[str, Any], *, preview_step_id: str, expected_commit: str
) -> bool:
    if not str(merge_ans.get("merged_as") or "").strip():
        return False
    merged_commits = {
        str(merge_ans.get(k) or "").strip().lower()
        for k in ("commit_sha", "commit", "merged_as")
        if merge_ans.get(k)
    }
    if expected_commit.lower() in merged_commits:
        return True
    if merge_decl.get("check") != "github.merge":
        return False
    raw_inputs = merge_decl.get("with") or merge_decl.get("inputs") or {}
    bound_commit = str(raw_inputs.get("commit") or "").strip() if isinstance(raw_inputs, Mapping) else ""
    return bound_commit in {
        expected_commit,
        f"${{{preview_step_id}.commit_sha}}",
        f"${{{preview_step_id}.commit}}",
    }


def _verify_preview_and_merge_steps(
    run: WorkflowRun,
    merge_decl: Mapping[str, Any],
    *,
    preview_step_id: str,
    merge_step_id: str,
    approval_step_id: str,
    expected_version: str,
    expected_site: str,
    expected_credential_id: int,
    expected_commit: str,
) -> Tuple[str, str]:
    record = run.record if isinstance(run.record, Mapping) else {}
    steps = record.get("steps") if isinstance(record.get("steps"), Mapping) else {}
    prev_entry = steps.get(preview_step_id)
    if not isinstance(prev_entry, Mapping) or prev_entry.get("state") != "done":
        raise CheckFailed("Cannot promote: this run has no completed deploy-preview step.")
    prev_ans = prev_entry.get("answer") or prev_entry.get("gave") or {}
    if (
        str(prev_ans.get("version_name") or "") != expected_version
        or str(prev_ans.get("site_id") or "") != expected_site
        or int(prev_ans.get("credential_id") or 0) != expected_credential_id
        or str(prev_ans.get("commit_sha") or "").lower() != expected_commit.lower()
    ):
        raise CheckFailed("Cannot promote: requested version/site/credential/commit does not match deploy-preview.")

    merge_entry = steps.get(merge_step_id)
    if not isinstance(merge_entry, Mapping) or merge_entry.get("state") != "done":
        raise CheckFailed("Cannot promote: the PR merge step has not completed in this run.")
    merge_ans = merge_entry.get("answer") or merge_entry.get("gave") or {}
    if not _merge_step_matches_commit(
        merge_decl, merge_ans, preview_step_id=preview_step_id, expected_commit=expected_commit
    ):
        raise CheckFailed("Cannot promote: the merged PR commit does not match the previewed commit.")
    appr_entry = steps.get(approval_step_id)
    if not isinstance(appr_entry, Mapping) or appr_entry.get("state") != "done":
        raise CheckFailed("Cannot promote: the approval step has not completed in this run.")
    return str(prev_ans.get("channel_id") or "preview"), str(prev_ans.get("content_manifest_sha256") or "")


def _verify_approval_grant_sync(
    db: Any, workspace_id: UUID, run: WorkflowRun, approval_step_id: str, promote_step_id: str
) -> ApprovalGrant:
    subject_id = f"{run.id}:{approval_step_id}"
    all_cards = (
        db.query(ApprovalGrant)
        .filter(
            ApprovalGrant.workspace_id == workspace_id,
            ApprovalGrant.subject_type == SUBJECT_WORKFLOW_STEP,
            ApprovalGrant.subject_id == subject_id,
        )
        .order_by(ApprovalGrant.id.desc())
        .all()
    )
    if any(c.status in (GrantStatus.PENDING.value, GrantStatus.DENIED.value, GrantStatus.REVOKED.value) for c in all_cards):
        raise CheckFailed("Cannot promote: approval step has a pending, denied, or revoked grant.")
    now = datetime.now(timezone.utc)
    grant = next((c for c in all_cards if c.status == GrantStatus.GRANTED.value and is_authorising(c, now=now)), None)
    if grant is None:
        raise CheckFailed("Cannot promote: no active granted ApprovalGrant found for this approval step.")
    details = grant.details if isinstance(grant.details, Mapping) else {}
    if details.get("sort") != "approval":
        raise CheckFailed("Cannot promote: grant is not an approval card.")
    covers = details.get("covers") or ()
    if not any(isinstance(c, Mapping) and c.get("step") == promote_step_id for c in covers):
        raise CheckFailed("Cannot promote: approval card does not cover this live promotion step.")
    from services.pdlc.zero_to_site import read_site_approval_posture
    from services.workflow_engine import cards

    snap = cards.policy_snapshot_for_run(db, run)
    askers = set(cards.askers_of(db, run))
    askers.update(int(u) for u in (details.get("askers") or ()) if isinstance(u, int))
    approver_uid = _actor_numeric_id(grant.granted_by)
    is_self_approved = (
        approver_uid is None or not askers or approver_uid in askers or details.get("self_approved") is True
    )
    if snap.get("org_lock") != editions.LOCK_OFF and is_self_approved:
        raise CheckFailed("Cannot promote: organization lock requires an independent approver.")
    if approval_step_id == "approve-live-solo" or is_self_approved:
        live_posture = read_site_approval_posture(db, workspace_id)
        if live_posture["mode"] != "solo":
            raise CheckFailed(
                "Cannot promote: workspace is no longer eligible for solo self-approval "
                f"(policy={live_posture['policy']}, members={live_posture['active_members']}, "
                f"org_lock={live_posture['org_lock']}); independent approval is required."
            )
    return grant


def _verify_promote_prerequisites_sync(
    workspace_id: UUID,
    run_id: UUID,
    *,
    promote_step_id: str,
    preview_step_id: str,
    merge_step_id: str,
    approval_step_id: str,
    version_name: str,
    site_id: str,
    credential_id: int,
    commit_sha: str,
) -> Dict[str, Any]:
    db = SessionLocal()
    try:
        run = (
            db.query(WorkflowRun)
            .filter(WorkflowRun.id == run_id, WorkflowRun.workspace_id == workspace_id)
            .first()
        )
        if run is None:
            raise CheckFailed("Cannot promote: workflow run not found in this workspace.")
        merge_decl = _verify_workflow_step_declarations(
            db, run, preview_step_id=preview_step_id, merge_step_id=merge_step_id, approval_step_id=approval_step_id
        )
        channel_id, manifest_sha = _verify_preview_and_merge_steps(
            run,
            merge_decl,
            preview_step_id=preview_step_id,
            merge_step_id=merge_step_id,
            approval_step_id=approval_step_id,
            expected_version=version_name,
            expected_site=site_id,
            expected_credential_id=credential_id,
            expected_commit=commit_sha,
        )
        grant = _verify_approval_grant_sync(db, workspace_id, run, approval_step_id, promote_step_id)
        return {
            "grant_id": int(grant.id),
            "approver_ref": str(grant.granted_by or ""),
            "actor_uid": _actor_numeric_id(grant.granted_by),
            "channel_id": channel_id,
            "manifest_sha": manifest_sha,
        }
    finally:
        db.rollback()
        db.close()


def _promote_audit_exists(db: Any, workspace_id: UUID, credential_id: int, run_id: UUID, version_name: str) -> bool:
    rows = (
        db.query(AuditLog)
        .filter(
            AuditLog.workspace_id == workspace_id,
            AuditLog.action == "pdlc:deploy_promoted_live",
            AuditLog.resource_id == str(credential_id),
        )
        .order_by(AuditLog.id.desc())
        .limit(20)
        .all()
    )
    return any(
        isinstance(a.details, Mapping)
        and a.details.get("run_id") == str(run_id)
        and a.details.get("version_name") == version_name
        for a in rows
    )


def _record_promote_audit_sync(
    workspace_id: UUID,
    *,
    actor_uid: Optional[int],
    actor_id: str,
    run_id: UUID,
    credential_id: int,
    site_id: str,
    version_name: str,
    commit_sha: str,
    approval_grant_id: int,
    live_url: str,
) -> None:
    db = SessionLocal()
    try:
        if _promote_audit_exists(db, workspace_id, credential_id, run_id, version_name):
            return
        AuditService(db).add(
            workspace_id,
            actor_uid,
            "pdlc:deploy_promoted_live",
            resource_type="credential",
            resource_id=str(credential_id),
            details={
                "actor_id": actor_id,
                "run_id": str(run_id),
                "credential_id": credential_id,
                "site_id": site_id,
                "version_name": version_name,
                "commit_sha": commit_sha,
                "approval_grant_id": approval_grant_id,
                "live_url": live_url,
            },
        )
        db.commit()
    finally:
        db.rollback()
        db.close()


def _validate_generic_ref(raw: Any, *, field_name: str, max_len: int) -> str:
    cleaned = str(raw or "").strip()
    if not cleaned or len(cleaned) > max_len or any(ord(c) < 0x20 or ord(c) == 0x7F for c in cleaned):
        raise CheckFailed(f"{field_name} must be a non-empty identifier (max {max_len} chars).")
    return cleaned


def _parse_promote_inputs(inputs: Mapping[str, Any]) -> Tuple[str, str, str, int]:
    try:
        site_id = _validate_generic_ref(inputs.get("site_id"), field_name="site_id", max_len=128)
        version_name = _validate_generic_ref(inputs.get("version_name"), field_name="version_name", max_len=256)
        commit_sha = validate_commit_sha(str(inputs.get("commit_sha") or "").strip())
        credential_id = int(inputs.get("credential_id") or 0)
    except (SandboxError, FirebaseHostingError, TypeError, ValueError) as exc:
        raise CheckFailed(str(exc)) from exc
    if credential_id < 1:
        raise CheckFailed("credential_id must be a positive integer.")
    return site_id, version_name, commit_sha, credential_id


def _build_preview_ref(scope_ref: str, target_ref: str, version_name: str, prereq: Mapping[str, Any]) -> Any:
    channel = str(prereq["channel_id"])
    if PROJECT_ID_RE.fullmatch(scope_ref) and SITE_ID_RE.fullmatch(target_ref):
        return PreviewDeployResult(
            project_id=scope_ref,
            site_id=target_ref,
            channel_id=channel,
            version_name=version_name,
            preview_url=f"https://{target_ref}--{channel}.web.app",
            release_name="",
            file_count=0,
            uploaded_count=0,
            content_manifest_sha256=str(prereq["manifest_sha"]),
        )
    return PreviewDeployOutput(
        provider=scope_ref,
        target_ref=target_ref,
        channel_or_branch=channel,
        version_ref=version_name,
        preview_url="",
        release_ref="",
        file_count=0,
        uploaded_count=0,
        content_manifest_sha256=str(prereq["manifest_sha"]),
    )


async def do_promote_preview(call: Call) -> Answer:
    """Promote the exact previewed version to live via the credential's hosting provider after approval verification."""
    site_id, version_name, commit_sha, credential_id = _parse_promote_inputs(call.inputs)
    prereq = await asyncio.to_thread(
        _verify_promote_prerequisites_sync,
        call.workspace_id,
        call.run_id,
        promote_step_id=call.step,
        preview_step_id=str(call.inputs.get("preview_step_id") or "deploy-preview").strip(),
        merge_step_id=str(call.inputs.get("merge_step_id") or "merge-pr").strip(),
        approval_step_id=str(call.inputs.get("approval_step_id") or "approve-live").strip(),
        version_name=version_name,
        site_id=site_id,
        credential_id=credential_id,
        commit_sha=commit_sha,
    )
    executor, scope_ref, cred_target_ref = await _resolve_executor(call.workspace_id, credential_id)
    if cred_target_ref != site_id:
        raise CheckFailed("Cannot promote: requested site_id does not match the pinned workspace credential.")
    preview_ref = _build_preview_ref(scope_ref, cred_target_ref, version_name, prereq)
    approval = PromotionApproval(str(prereq["grant_id"]), True, str(call.workspace_id), str(call.workspace_id))
    try:
        live = await executor.promote_live(preview_ref, requested_version_name=version_name, approval_grant=approval)
    except (FirebaseHostingError, DeployTargetError) as exc:
        if _is_transient_deploy_error(exc):
            raise NoAnswer(exc.user_message) from exc
        raise CheckFailed(exc.user_message) from exc

    live_site = getattr(live, "target_ref", None) or live.site_id
    live_ver = getattr(live, "version_ref", None) or live.version_name
    live_rel = getattr(live, "release_ref", None) or live.release_name
    await asyncio.to_thread(
        _record_promote_audit_sync,
        call.workspace_id,
        actor_uid=prereq["actor_uid"],
        actor_id=prereq["approver_ref"],
        run_id=call.run_id,
        credential_id=credential_id,
        site_id=live_site,
        version_name=live_ver,
        commit_sha=commit_sha,
        approval_grant_id=prereq["grant_id"],
        live_url=live.live_url,
    )
    return {
        "site_id": live_site,
        "version_name": live_ver,
        "live_url": live.live_url,
        "release_name": live_rel,
        "approval_grant_id": prereq["grant_id"],
    }


def _lookup_recorded_preview_sync(
    workspace_id: UUID, run_id: UUID, step: str, commit_sha: str, channel_id: str, credential_id: int
) -> Optional[Answer]:
    db = SessionLocal()
    try:
        run = db.query(WorkflowRun).filter(WorkflowRun.id == run_id, WorkflowRun.workspace_id == workspace_id).first()
        steps = (run.record or {}).get("steps", {}) if (run and isinstance(run.record, Mapping)) else {}
        entry = steps.get(step)
        if not isinstance(entry, Mapping) or entry.get("state") != "done":
            return None
        ans = entry.get("answer") or entry.get("gave") or {}
        if (
            all(k in ans for k in _PREVIEW_OUTPUT_KEYS)
            and str(ans.get("commit_sha") or "").lower() == commit_sha
            and str(ans.get("channel_id") or "") == channel_id
            and int(ans.get("credential_id") or 0) == credential_id
        ):
            return {k: ans[k] for k in _PREVIEW_OUTPUT_KEYS}
        return None
    finally:
        db.rollback()
        db.close()


async def already_deploy_preview(call: Call) -> Optional[Answer]:
    """Idempotency probe: check recorded step first, then verify durable Firebase channel release tag."""
    try:
        commit_sha = validate_commit_sha(str(call.inputs.get("commit") or "").strip())
        channel_id = validate_channel_id(str(call.inputs.get("channel_id") or "").strip())
        credential_id = int(call.inputs.get("credential_id") or 0)
    except (SandboxError, FirebaseHostingError, TypeError, ValueError):
        return None
    if credential_id < 1:
        return None
    recorded = await asyncio.to_thread(
        _lookup_recorded_preview_sync, call.workspace_id, call.run_id, call.step, commit_sha.lower(), channel_id, credential_id
    )
    if recorded is not None:
        return recorded
    executor, _, site_id = await _resolve_executor(call.workspace_id, credential_id)
    try:
        rel = await executor.get_channel_release_info(channel_id)
    except (FirebaseHostingError, DeployTargetError) as exc:
        raise NoAnswer(exc.user_message) from exc
    expected_tag = f"automatos:{call.run_id}:{commit_sha}"
    if rel is None or rel.get("message") != expected_tag or not rel.get("url"):
        return None
    return {
        "commit_sha": commit_sha,
        "version_name": rel["version_name"],
        "site_id": site_id,
        "channel_id": channel_id,
        "preview_url": rel["url"],
        "credential_id": credential_id,
        "content_manifest_sha256": "",
    }


def _lookup_recovery_grant_sync(workspace_id: UUID, run_id: UUID, approval_step_id: str) -> Optional[Dict[str, Any]]:
    """Locate the original ApprovalGrant (even if lapsed/revoked) purely for crash-recovery audit parity."""
    db = SessionLocal()
    try:
        subject_id = f"{run_id}:{approval_step_id}"
        grant = (
            db.query(ApprovalGrant)
            .filter(
                ApprovalGrant.workspace_id == workspace_id,
                ApprovalGrant.subject_type == SUBJECT_WORKFLOW_STEP,
                ApprovalGrant.subject_id == subject_id,
                ApprovalGrant.granted_at.isnot(None),
            )
            .order_by(ApprovalGrant.id.desc())
            .first()
        )
        if grant is None:
            return None
        return {
            "grant_id": int(grant.id),
            "approver_ref": str(grant.granted_by or ""),
            "actor_uid": _actor_numeric_id(grant.granted_by),
        }
    finally:
        db.rollback()
        db.close()


async def already_promote_preview(call: Call) -> Optional[Answer]:
    """Recovery probe (read-only): read Firebase live channel first, even if grant later lapsed/revoked."""
    try:
        site_id, version_name, commit_sha, credential_id = _parse_promote_inputs(call.inputs)
    except CheckFailed:
        return None
    executor, _, cred_site_id = await _resolve_executor(call.workspace_id, credential_id)
    if cred_site_id != site_id:
        return None
    try:
        live = await executor.get_live_release_info()
    except (FirebaseHostingError, DeployTargetError) as exc:
        raise NoAnswer(exc.user_message) from exc
    if live is None or live.get("version_name") != version_name:
        return None

    approval_step_id = str(call.inputs.get("approval_step_id") or "approve-live").strip()
    grant_info = await asyncio.to_thread(_lookup_recovery_grant_sync, call.workspace_id, call.run_id, approval_step_id)
    grant_id = grant_info["grant_id"] if grant_info else 0
    await asyncio.to_thread(
        _record_promote_audit_sync,
        call.workspace_id,
        actor_uid=grant_info["actor_uid"] if grant_info else None,
        actor_id=grant_info["approver_ref"] if grant_info else "",
        run_id=call.run_id,
        credential_id=credential_id,
        site_id=site_id,
        version_name=version_name,
        commit_sha=commit_sha,
        approval_grant_id=grant_id,
        live_url=live["live_url"],
    )
    return {
        "site_id": site_id,
        "version_name": version_name,
        "live_url": live["live_url"],
        "release_name": live["release_name"],
        "approval_grant_id": grant_id,
    }
