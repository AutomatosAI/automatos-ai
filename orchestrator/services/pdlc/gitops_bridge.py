"""PRD-326 Wave 1 (US-103): SaaS GitOps PR Release Bridge.

Promotes attested immutable container digests (``@sha256:...``) into private
Kubernetes clusters with zero inbound firewall holes by rendering deterministic
Kustomize overlays under ``clusters/<cluster_slug>/<env_name>/<app_slug>/``,
enforcing zero-plaintext secret references (``ExternalSecret`` / ``SealedSecret``),
opening a real DCO-signed GitOps manifest bump PR via workspace GitHub App auth
and SSRF-pinned ``web_access`` requests (never fabricating synthetic PR URLs),
and verifying timestamp-bound HMAC-SHA256 ArgoCD/Flux reconciliation webhooks
with delivery deduplication and monotonic state transitions.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from config import config
from core.credentials.drivers.github_app import GitHubAppError, mint_installation_token, normalize_api_base_url
from core.models.pdlc_apps import PdlcApp
from core.models.workspaces import Workspace
from core.models.pdlc_environments import (
    ENV_STATUS_DEGRADED,
    ENV_STATUS_DEPLOYING,
    ENV_STATUS_FAILED,
    ENV_STATUS_LIVE,
    PROMOTION_STATUS_DEPLOYING,
    PROMOTION_STATUS_FAILED,
    PROMOTION_STATUS_LIVE,
    PROMOTION_STATUS_PR_OPENED,
    PROMOTION_STATUS_ROLLED_BACK,
    PROMOTION_STATUS_VERIFYING,
    PdlcAppEnvironment,
    PdlcEnvironmentPromotion,
)
from core.workspaces.audit import AuditService
from services.native_github import _github_request, find_workspace_github_app
from services.pdlc.app_yaml import AppYamlError, validate_branch_name
from services.pdlc.build_provenance import ProvenanceVerificationError, validate_digest
from services.pdlc.env_presets import app_slug_for, needs_approval
from services.pdlc.k8s_manifest_renderer import (
    SECRET_SYNC_EXTERNAL_SECRETS,
    SECRET_SYNC_SEALED_SECRETS,
    ManifestSecurityError,
    render_environment_manifests,
    sanitize_dns_slug,
)

_REPO_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_COMMIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,64}$")
_SAFE_SEGMENT_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_GITOPS_SECRET_MODES = frozenset({SECRET_SYNC_EXTERNAL_SECRETS, SECRET_SYNC_SEALED_SECRETS})
_RECONCILE_STATUSES = frozenset({
    PROMOTION_STATUS_DEPLOYING,
    PROMOTION_STATUS_VERIFYING,
    PROMOTION_STATUS_LIVE,
    PROMOTION_STATUS_FAILED,
    PROMOTION_STATUS_ROLLED_BACK,
})
_MAX_WEBHOOK_SKEW_SECONDS = 300
_MAX_SEEN_DELIVERIES = 50
NO_GITHUB_APP = (
    "No GitHub App is connected to this workspace, so Automatos cannot open the pull request. "
    "An admin has to connect one under Tools & Integrations first. Then try again."
)


class GitOpsBridgeError(ValueError):
    """Raised when GitOps overlay generation, attestation check, PR creation, or webhook auth fails."""


class BuildNotUsableError(GitOpsBridgeError):
    """Raised for a signed build whose release was not made yet, failed or was rolled back. ``code`` says which."""

    def __init__(self, code: str, reason: str) -> None:
        super().__init__(reason)
        self.code = code


class ReconcileStateConflictError(GitOpsBridgeError):
    """Raised when a reconcile callback attempts an invalid backward state transition."""


@dataclass(frozen=True)
class GitOpsPrResult:
    """Result returned by a GitOps PR opener."""

    pr_url: str
    pr_number: int
    branch: str
    commit_message: str
    overlay_path: str
    files: Dict[str, str]


ProvenanceVerifierFn = Callable[[PdlcApp, str, str], Mapping[str, Any]]
PrOpenerFn = Callable[[Dict[str, Any]], GitOpsPrResult]


def validate_gitops_repo_slug(repo: str) -> Tuple[str, str]:
    """Validate ``owner/repo`` slug rejecting traversal or empty segments."""
    cleaned = str(repo or "").strip()
    if not _REPO_SLUG_RE.match(cleaned) or ".." in cleaned:
        raise GitOpsBridgeError("GitOps bridge requires bridge_config.gitops_repository ('owner/repo' without '..').")
    owner, name = cleaned.split("/", 1)
    if owner in (".", "..") or name in (".", ".."):
        raise GitOpsBridgeError("Invalid GitOps repository owner or name.")
    return owner, name


def validate_gitops_branch(branch: str) -> str:
    """Validate GitOps base branch name via ``app_yaml.validate_branch_name``."""
    try:
        return validate_branch_name(branch or "main", field="gitops_branch")
    except AppYamlError as exc:
        raise GitOpsBridgeError(str(exc)) from None


def validate_immutable_image_ref(app: PdlcApp, raw_digest: str, raw_image_ref: Optional[str] = None) -> Tuple[str, str]:
    """Validate an immutable ``sha256:<64-hex>`` digest and return ``(digest, image_ref)``."""
    try:
        digest = validate_digest(raw_digest)
    except ProvenanceVerificationError as exc:
        raise GitOpsBridgeError(str(exc)) from None
    repo = (app.image_repository or "").strip()
    candidate = (raw_image_ref or "").strip()
    if candidate:
        if "@sha256:" not in candidate.lower() or not candidate.lower().endswith(f"@{digest}"):
            raise GitOpsBridgeError("Mutable image tags are forbidden; image_ref must pin @sha256:<64-hex>.")
        return digest, candidate
    if not repo:
        raise GitOpsBridgeError("App image_repository must be configured (for example ghcr.io/org/app).")
    if ":" in repo.rsplit("/", 1)[-1] and "@sha256:" not in repo.lower():
        raise GitOpsBridgeError("image_repository must not contain a mutable tag; digests are pinned as @sha256:....")
    return digest, f"{repo}@{digest}"


def validate_commit_ref(commit_sha: str) -> str:
    """Validate commit SHA string (7..64 hex chars)."""
    cleaned = str(commit_sha or "").strip().lower()
    if not _COMMIT_SHA_RE.match(cleaned):
        raise GitOpsBridgeError("commit_sha must be a 7-64 character hexadecimal Git SHA.")
    return cleaned


def _default_provenance_verifier(app: PdlcApp, digest: str, commit_sha: str) -> Mapping[str, Any]:
    """Fail-closed default provenance gate: requires verified attestation record or explicit DI verifier."""
    if not app.provenance_mode:
        raise GitOpsBridgeError("App provenance_mode is not configured; unattested images are blocked.")
    raise GitOpsBridgeError(
        f"Unattested image digest '{digest[:24]}...' for commit '{commit_sha[:12]}': "
        "no verified build provenance attestation found."
    )


def resolve_workspace_slug(db: Session, workspace_id: UUID) -> str:
    """Resolve ``Workspace.slug`` for ExternalSecret paths, falling back to ``ws-<8-hex>``."""
    fallback = f"ws-{str(workspace_id)[:8]}"
    row = db.query(Workspace.slug).filter(Workspace.id == workspace_id).first()
    raw = str(row[0]).strip() if row and row[0] else ""
    return sanitize_dns_slug(raw, fallback=fallback) if raw else fallback


def verify_provenance_for_promotion(
    db: Session,
    workspace_id: UUID,
    app: PdlcApp,
    *,
    digest: str,
    commit_sha: str,
    release_id: Optional[UUID] = None,
    provenance_verifier: Optional[ProvenanceVerifierFn] = None,
    released_only: bool = True,
) -> Dict[str, Any]:
    """Verify image digest provenance via a verified ``PdlcRelease`` that still stands, or ``provenance_verifier``.

    ``released_only`` off is for an environment that needs no approval: a build is tried there before it is released. One that failed
    or was rolled back is refused everywhere."""
    if provenance_verifier is not None:
        result = provenance_verifier(app, digest, commit_sha)
        if not result or not result.get("verified"):
            raise GitOpsBridgeError(str((result or {}).get("reason") or "Build provenance verification failed."))
        return dict(result)
    from services.pdlc.release_standing import release_to_use

    clean_sha = validate_commit_ref(commit_sha)
    found = release_to_use(
        db, workspace_id, app.id, digest=digest, commit_sha=clean_sha, release_id=release_id, released_only=released_only,
    )
    if found is not None:
        rel, standing = found
        return {
            "standing": standing,
            "verified": True,
            "mode": app.provenance_mode,
            "release_id": str(rel.id),
            "summary": dict(rel.provenance_summary or {}),
        }
    return dict(_default_provenance_verifier(app, digest, clean_sha))


def _strict_overlay_segment(raw: str, *, field: str, fallback: str) -> str:
    cleaned = str(raw or "").strip().lower()
    if not cleaned:
        return fallback
    if ".." in cleaned or "/" in cleaned or "\\" in cleaned or not _SAFE_SEGMENT_RE.match(cleaned):
        raise GitOpsBridgeError(f"Invalid {field} '{raw}': must be a safe DNS-1123 slug without path separators.")
    return cleaned


def overlay_dir_for(
    cluster_slug: str, env_name: str, app_slug: str, *, app_id: Optional[UUID | str] = None,
) -> str:
    """Return canonical collision-free GitOps Kustomize overlay directory path."""
    c_slug = _strict_overlay_segment(cluster_slug, field="cluster_slug", fallback="default")
    e_slug = _strict_overlay_segment(env_name, field="env_name", fallback="dev")
    short_id = re.sub(r"[^a-z0-9]", "", str(app_id).lower())[:8] if app_id is not None else ""
    a_slug = sanitize_dns_slug(app_slug, fallback="app", max_len=39 if short_id else 48)
    leaf = f"{a_slug}-{short_id}" if short_id and not a_slug.endswith(f"-{short_id}") else a_slug
    return f"clusters/{c_slug}/{e_slug}/{leaf}"


def render_gitops_overlay(
    app: PdlcApp,
    env: PdlcAppEnvironment,
    *,
    image_digest: str,
    image_ref: Optional[str] = None,
    workspace_slug: str = "workspace",
    encrypted_data: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Render a zero-plaintext Kustomize overlay under ``clusters/<cluster>/<env>/<app>-<id8>/``."""
    digest, full_image_ref = validate_immutable_image_ref(app, image_digest, image_ref)
    bridge_cfg = env.bridge_config if isinstance(env.bridge_config, Mapping) else {}
    secret_sync = str(bridge_cfg.get("secret_sync") or SECRET_SYNC_EXTERNAL_SECRETS).strip().lower()
    if secret_sync not in _GITOPS_SECRET_MODES:
        raise GitOpsBridgeError(
            f"GitOps overlays only support secret_sync='external_secrets' or 'sealed_secrets' (got '{secret_sync}')."
        )
    cluster_slug = str(bridge_cfg.get("cluster_slug") or "default").strip()
    base_dir = overlay_dir_for(cluster_slug, env.env_name, app_slug_for(app), app_id=app.id)
    try:
        rendered = render_environment_manifests(
            app_slug=app_slug_for(app),
            workspace_slug=workspace_slug,
            env_name=env.env_name,
            namespace=env.namespace,
            guardrail_mode=env.guardrail_mode,
            replicas=int(env.replicas),
            image_ref=full_image_ref,
            resource_quota=env.resource_quota,
            secret_sync_mode=secret_sync,
            bridge_config=bridge_cfg,
            encrypted_data=encrypted_data,
        )
    except ManifestSecurityError as exc:
        raise GitOpsBridgeError(str(exc)) from None
    warnings: List[str] = []
    if not str(bridge_cfg.get("gitops_repository") or "").strip():
        warnings.append("Configure bridge_config.gitops_repository before promoting via GitOps PR.")
    prefixed = {f"{base_dir}/{fname}": body for fname, body in sorted(rendered.items())}
    return {
        "overlay_path": base_dir,
        "image_digest": digest,
        "image_ref": full_image_ref,
        "secret_mode": secret_sync,
        "secret_sync": secret_sync,
        "plaintext_secrets": False,
        "warnings": warnings,
        "files": prefixed,
    }


def build_gitops_commit_message(
    app_slug: str, env_name: str, digest: str, commit_sha: str, signer_name: str, signer_email: str,
) -> str:
    """Build deterministic DCO-signed GitOps manifest bump commit message with attestation trailer."""
    short = digest.split(":", 1)[-1][:12]
    return (
        f"chore(deploy): promote {app_slug} to {env_name} @ {short}\n\n"
        f"Source-Commit: {commit_sha}\n"
        f"Automatos-Attestation-Digest: {digest}\n"
        f"Signed-off-by: {signer_name} <{signer_email}>\n"
    )


async def _commit_overlay_files_async(
    api_base: str,
    owner: str,
    repo: str,
    token: str,
    *,
    head_branch: str,
    commit_message: str,
    files: Mapping[str, str],
) -> None:
    for rel_path, content in sorted(files.items()):
        url = f"{api_base}/repos/{owner}/{repo}/contents/{rel_path}"
        existing = await _github_request("GET", f"{url}?ref={head_branch}", token)
        sha = existing.json().get("sha") if existing.status_code == 200 else None
        body: Dict[str, Any] = {
            "message": commit_message,
            "content": base64.b64encode(content.encode("utf-8")).decode("ascii"),
            "branch": head_branch,
        }
        if sha:
            body["sha"] = sha
        put_resp = await _github_request("PUT", url, token, json_body=body)
        if put_resp.status_code not in (200, 201):
            raise GitOpsBridgeError(f"Failed to commit '{rel_path}' to {owner}/{repo} ({put_resp.status_code}).")


async def _mint_gitops_token(
    db: Session, workspace_id: UUID, cred: Any, cfg: Mapping[str, Any], repo_slug: str,
) -> Tuple[str, str]:
    api_base = normalize_api_base_url(cfg.get("api_base_url"))
    try:
        minted = await mint_installation_token(
            app_id=str(cfg["app_id"]),
            private_key_pem=str(cfg["private_key_pem"]),
            installation_id=str(cfg["installation_id"]),
            api_base_url=api_base,
            repository=repo_slug,
            permissions={"contents": "write", "pull_requests": "write"},
            allowed_repositories=cfg.get("allowed_repositories"),
            db=db,
            credential=cred,
            workspace_id=workspace_id,
        )
    except GitHubAppError as exc:
        raise GitOpsBridgeError(f"GitHub App authentication failed: {exc}") from None
    return api_base, minted.token


async def _find_existing_open_pr_async(
    api_base: str, owner: str, repo: str, head_branch: str, token: str,
) -> Optional[Tuple[str, int]]:
    lookup = await _github_request(
        "GET", f"{api_base}/repos/{owner}/{repo}/pulls?state=open&head={owner}:{head_branch}", token,
    )
    if lookup.status_code != 200:
        return None
    items = lookup.json() if isinstance(lookup.json(), list) else []
    for item in items:
        url, num = str(item.get("html_url") or ""), int(item.get("number") or 0)
        if url.startswith("https://") and num > 0:
            return url, num
    return None


def _build_pr_result(pr_url: str, pr_number: int, payload: Dict[str, Any]) -> GitOpsPrResult:
    if not pr_url.startswith("https://") or pr_number <= 0:
        raise GitOpsBridgeError("GitHub PR response missing valid html_url or number.")
    return GitOpsPrResult(
        pr_url=pr_url, pr_number=pr_number, branch=str(payload["head_branch"]),
        commit_message=payload["commit_message"], overlay_path=payload["overlay_path"], files=payload["files"],
    )


async def _open_real_github_pr_async(
    db: Session, workspace_id: UUID, cred: Any, cfg: Mapping[str, Any], payload: Dict[str, Any],
) -> GitOpsPrResult:
    owner, repo = validate_gitops_repo_slug(str(payload["gitops_repository"]))
    base_branch = validate_gitops_branch(str(payload["gitops_branch"]))
    head_branch = str(payload["head_branch"])
    api_base, token = await _mint_gitops_token(db, workspace_id, cred, cfg, f"{owner}/{repo}")
    try:
        ref_resp = await _github_request("GET", f"{api_base}/repos/{owner}/{repo}/git/ref/heads/{base_branch}", token)
        if ref_resp.status_code != 200:
            raise GitOpsBridgeError(f"Failed to resolve GitOps base branch '{base_branch}' ({ref_resp.status_code}).")
        base_sha = str(((ref_resp.json() or {}).get("object") or {}).get("sha") or "")
        create_ref = await _github_request(
            "POST", f"{api_base}/repos/{owner}/{repo}/git/refs", token,
            json_body={"ref": f"refs/heads/{head_branch}", "sha": base_sha},
        )
        if create_ref.status_code == 422:
            existing = await _find_existing_open_pr_async(api_base, owner, repo, head_branch, token)
            if existing is not None:
                return _build_pr_result(existing[0], existing[1], payload)
        elif create_ref.status_code not in (200, 201):
            raise GitOpsBridgeError(f"Failed to create GitOps branch '{head_branch}' ({create_ref.status_code}).")
        await _commit_overlay_files_async(
            api_base, owner, repo, token,
            head_branch=head_branch, commit_message=payload["commit_message"], files=payload["files"],
        )
        pr_resp = await _github_request(
            "POST", f"{api_base}/repos/{owner}/{repo}/pulls", token,
            json_body={"title": payload["title"], "head": head_branch, "base": base_branch, "body": payload["commit_message"]},
        )
        if pr_resp.status_code == 422:
            existing = await _find_existing_open_pr_async(api_base, owner, repo, head_branch, token)
            if existing is not None:
                return _build_pr_result(existing[0], existing[1], payload)
    except GitHubAppError as exc:
        raise GitOpsBridgeError(str(exc)) from None
    if pr_resp.status_code not in (200, 201):
        raise GitOpsBridgeError(f"Failed to open GitOps pull request ({pr_resp.status_code}).")
    pr_data = pr_resp.json() or {}
    return _build_pr_result(str(pr_data.get("html_url") or ""), int(pr_data.get("number") or 0), payload)


def _open_real_github_pr(db: Session, workspace_id: UUID, payload: Dict[str, Any]) -> GitOpsPrResult:
    """Create a real branch, commit rendered Kustomize overlay, and open a GitHub PR via GitHub App."""
    found = find_workspace_github_app(db, workspace_id)
    if found is None:
        raise GitOpsBridgeError(NO_GITHUB_APP)
    cred, cfg = found
    return asyncio.run(_open_real_github_pr_async(db, workspace_id, cred, cfg, payload))


def open_gitops_promotion_pr(
    db: Session,
    workspace_id: UUID,
    app: PdlcApp,
    env: PdlcAppEnvironment,
    *,
    image_digest: str,
    commit_sha: str,
    image_ref: Optional[str] = None,
    release_id: Optional[UUID] = None,
    signer_name: str = "Automatos Deploy Bot",
    signer_email: str = "deploy-bot@automatos.app",
    provenance_verifier: Optional[ProvenanceVerifierFn] = None,
    pr_opener: Optional[PrOpenerFn] = None,
) -> GitOpsPrResult:
    """Verify attestation, render zero-plaintext overlay, and open signed GitOps bump PR."""
    clean_sha = validate_commit_ref(commit_sha)
    digest, full_ref = validate_immutable_image_ref(app, image_digest, image_ref)
    verify_provenance_for_promotion(
        db, workspace_id, app, digest=digest, commit_sha=clean_sha,
        release_id=release_id, provenance_verifier=provenance_verifier, released_only=needs_approval(env),
    )
    bridge_cfg = env.bridge_config if isinstance(env.bridge_config, Mapping) else {}
    gitops_repo = str(bridge_cfg.get("gitops_repository") or "").strip()
    validate_gitops_repo_slug(gitops_repo)
    gitops_branch = validate_gitops_branch(str(bridge_cfg.get("gitops_branch") or "main"))
    ws_slug = resolve_workspace_slug(db, workspace_id)
    overlay = render_gitops_overlay(app, env, image_digest=digest, image_ref=full_ref, workspace_slug=ws_slug)
    slug = app_slug_for(app)
    short = digest.split(":", 1)[-1][:12]
    payload = {
        "gitops_repository": gitops_repo,
        "gitops_branch": gitops_branch,
        "head_branch": f"automatos/deploy/{slug}-{env.env_name}-{short}",
        "title": f"chore(deploy): promote {slug} to {env.env_name} @ {short}",
        "commit_message": build_gitops_commit_message(slug, env.env_name, digest, clean_sha, signer_name, signer_email),
        "image_digest": digest,
        "image_ref": full_ref,
        "overlay_path": overlay["overlay_path"],
        "files": overlay["files"],
    }
    return pr_opener(payload) if pr_opener is not None else _open_real_github_pr(db, workspace_id, payload)


def verify_reconcile_signature(
    raw_body: bytes,
    signature_header: Optional[str],
    timestamp_header: Optional[str],
    *,
    secret: Optional[str] = None,
    now_epoch: Optional[int] = None,
) -> bool:
    """Verify ``X-Automatos-Timestamp`` (±300s) and constant-time HMAC-SHA256 over ``{ts}.{body}``."""
    effective_secret = secret if secret is not None else str(getattr(config, "PDLC_GITOPS_RECONCILE_SECRET", "") or "")
    if not effective_secret or not signature_header or not timestamp_header:
        return False
    ts_str = timestamp_header.strip()
    if not ts_str.isdigit():
        return False
    now_ts = int(now_epoch if now_epoch is not None else time.time())
    if abs(now_ts - int(ts_str)) > _MAX_WEBHOOK_SKEW_SECONDS:
        return False
    provided = signature_header.strip()
    if provided.lower().startswith("sha256="):
        provided = provided[7:].strip()
    signed_bytes = f"{ts_str}.".encode("utf-8") + raw_body
    expected = hmac.new(effective_secret.encode("utf-8"), signed_bytes, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected.lower(), provided.lower())


def _assert_monotonic_transition(current_status: str, new_status: str) -> None:
    if current_status == PROMOTION_STATUS_ROLLED_BACK and new_status != PROMOTION_STATUS_ROLLED_BACK:
        raise ReconcileStateConflictError(
            f"Cannot transition rolled-back promotion backward to '{new_status}'."
        )
    if current_status == PROMOTION_STATUS_LIVE and new_status not in (PROMOTION_STATUS_LIVE, PROMOTION_STATUS_ROLLED_BACK):
        raise ReconcileStateConflictError(
            f"Cannot transition live promotion backward to '{new_status}'."
        )


def _apply_env_reconcile_state(
    env: Optional[PdlcAppEnvironment], promo: PdlcEnvironmentPromotion, new_status: str,
) -> None:
    if env is None:
        return
    if new_status == PROMOTION_STATUS_LIVE:
        env.status = ENV_STATUS_LIVE
        env.last_deployed_digest = promo.image_digest
        if promo.release_id is not None:
            env.last_release_id = promo.release_id
        return
    status_map = {
        PROMOTION_STATUS_FAILED: ENV_STATUS_FAILED,
        PROMOTION_STATUS_ROLLED_BACK: ENV_STATUS_DEGRADED,
        PROMOTION_STATUS_DEPLOYING: ENV_STATUS_DEPLOYING,
        PROMOTION_STATUS_VERIFYING: ENV_STATUS_DEPLOYING,
        PROMOTION_STATUS_PR_OPENED: ENV_STATUS_DEPLOYING,
    }
    mapped = status_map.get(new_status)
    if mapped is not None:
        env.status = mapped


def _resolve_delivery_key(
    delivery_id: Optional[str], timestamp_header: Optional[str], payload_sha256: Optional[str],
) -> str:
    clean = str(delivery_id or "").strip()[:200]
    if clean:
        return clean
    if timestamp_header and payload_sha256:
        return f"ts:{timestamp_header.strip()}:{payload_sha256[:64]}"
    return ""


def _record_reconcile_audit(
    db: Session, workspace_id: UUID, actor_id: Optional[int], promo: PdlcEnvironmentPromotion,
    new_status: str, delivery_key: str,
) -> None:
    AuditService(db).add(
        workspace_id, actor_id, "pdlc.gitops.reconciled",
        resource_type="pdlc_environment_promotion", resource_id=str(promo.id),
        details={
            "app_id": str(promo.app_id), "environment_id": str(promo.environment_id),
            "status": new_status, "image_digest": promo.image_digest,
            "delivery_id": delivery_key or None,
        },
    )


def _env_owned_by_newer_promotion(
    db: Session, workspace_id: UUID, env: Optional[PdlcAppEnvironment], promo: PdlcEnvironmentPromotion,
) -> bool:
    """Return True when a newer live promotion already owns ``env``, preventing stale overwrites."""
    if env is None:
        return False
    newer_live = (
        db.query(PdlcEnvironmentPromotion.id)
        .filter(
            PdlcEnvironmentPromotion.workspace_id == workspace_id,
            PdlcEnvironmentPromotion.environment_id == promo.environment_id,
            PdlcEnvironmentPromotion.id != promo.id,
            PdlcEnvironmentPromotion.status == PROMOTION_STATUS_LIVE,
            PdlcEnvironmentPromotion.created_at > promo.created_at,
        )
        .first()
    )
    if newer_live is not None:
        return True
    if env.last_release_id is not None and env.last_release_id != promo.release_id:
        owner_live = (
            db.query(PdlcEnvironmentPromotion.id)
            .filter(
                PdlcEnvironmentPromotion.workspace_id == workspace_id,
                PdlcEnvironmentPromotion.environment_id == promo.environment_id,
                PdlcEnvironmentPromotion.release_id == env.last_release_id,
                PdlcEnvironmentPromotion.status == PROMOTION_STATUS_LIVE,
                PdlcEnvironmentPromotion.id != promo.id,
                PdlcEnvironmentPromotion.created_at >= promo.created_at,
            )
            .first()
        )
        if owner_live is not None:
            return True
    return False


def reconcile_gitops_promotion(
    db: Session,
    *,
    promotion_id: UUID,
    workspace_id: UUID,
    new_status: str,
    health_summary: Optional[Mapping[str, Any]] = None,
    delivery_id: Optional[str] = None,
    timestamp_header: Optional[str] = None,
    payload_sha256: Optional[str] = None,
    actor_id: Optional[int] = None,
) -> Tuple[PdlcEnvironmentPromotion, bool]:
    """Advance promotion & environment status from a verified ArgoCD/Flux reconcile callback."""
    clean_status = str(new_status or "").strip().lower()
    if clean_status not in _RECONCILE_STATUSES:
        raise GitOpsBridgeError(f"Unsupported reconcile status '{new_status}'.")
    promo = (
        db.query(PdlcEnvironmentPromotion)
        .filter(PdlcEnvironmentPromotion.id == promotion_id, PdlcEnvironmentPromotion.workspace_id == workspace_id)
        .with_for_update()
        .first()
    )
    if promo is None:
        raise GitOpsBridgeError("Promotion not found in workspace.")
    existing_health = dict(promo.health_summary or {})
    seen_ids: List[str] = list(existing_health.get("seen_delivery_ids") or [])
    delivery_key = _resolve_delivery_key(delivery_id, timestamp_header, payload_sha256)
    if delivery_key and delivery_key in seen_ids:
        return promo, True
    _assert_monotonic_transition(str(promo.status or ""), clean_status)
    env = (
        db.query(PdlcAppEnvironment)
        .filter(PdlcAppEnvironment.id == promo.environment_id, PdlcAppEnvironment.workspace_id == workspace_id)
        .with_for_update()
        .first()
    )
    promo.status = clean_status
    merged = {**existing_health, **(dict(health_summary) if health_summary is not None else {})}
    if delivery_key:
        merged["seen_delivery_ids"] = [*seen_ids, delivery_key][-_MAX_SEEN_DELIVERIES:]
    promo.health_summary = merged
    if not _env_owned_by_newer_promotion(db, workspace_id, env, promo):
        _apply_env_reconcile_state(env, promo, clean_status)
    db.flush()
    _record_reconcile_audit(db, workspace_id, actor_id, promo, clean_status, delivery_key)
    db.flush()
    return promo, False
