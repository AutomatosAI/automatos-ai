"""PRD-327 Wave 1 (US-101) — ``FirebaseHostingProvider`` wrapping ``firebase_hosting.py``.

Preserves 100% behavioral parity with PRD-322 / EXP-058 while implementing the generic
``DeployTargetProvider`` protocol for unified discovery, probing, preview deploy, and
approval-gated live promotion.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Mapping, Optional, Tuple

import httpx

from services.deploy_targets.firebase_auth import (
    infer_firebase_auth_mode,
    probe_firebase_hosting_sites,
    resolve_firebase_access_token,
)
from services.deploy_targets.firebase_errors import (
    FirebaseHostingError,
    validate_project_id,
    validate_site_id,
)
from services.deploy_targets.firebase_hosting import (
    FirebaseHostingDeployExecutor,
    PreviewDeployResult,
    PromotionApproval,
)
from services.deploy_targets.protocol import (
    KIND_CLOUD_HOSTING,
    DeployTargetKind,
    DeployTargetSummary,
    LivePromoteOutput,
    PreviewDeployOutput,
    ProbeResult,
)

FIREBASE_PROVIDER_ID = "google_firebase_hosting"
FIREBASE_CONNECT_HREF = "/tools?capability=deploy_target&connect=google_firebase_hosting"
_FIREBASE_CAPABILITIES = ("static_bundle", "preview_channel", "live_promote")


def _iso(dt: Optional[datetime]) -> Optional[str]:
    return dt.isoformat() if isinstance(dt, datetime) else None


def _credential_status(credential: Any) -> str:
    if not bool(getattr(credential, "is_active", True)):
        return "inactive"
    test_status = str(getattr(credential, "test_status", "") or "").strip().lower()
    if test_status == "expired":
        return "expired"
    if test_status in {"failed", "error"}:
        return "error"
    return "active"


def _safe_firebase_coordinates(cred_data: Optional[Mapping[str, Any]]) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    if not isinstance(cred_data, Mapping):
        return None, None, None
    project_id = str(cred_data.get("project_id") or "").strip() or None
    site_id = str(cred_data.get("site_id") or "").strip() or project_id
    auth_mode = infer_firebase_auth_mode(cred_data) if cred_data else None
    return project_id, site_id, auth_mode


class FirebaseHostingProvider:
    """``DeployTargetProvider`` adapter for Google Firebase Hosting (PRD-322)."""

    provider_id: str = FIREBASE_PROVIDER_ID
    display_name: str = "Google Firebase Hosting"
    kind: DeployTargetKind = KIND_CLOUD_HOSTING
    supports_static_bundle: bool = True
    connect_href: str = FIREBASE_CONNECT_HREF

    def __init__(self, *, transport: Optional[httpx.AsyncBaseTransport] = None) -> None:
        self._transport = transport

    async def _build_executor(
        self,
        cred_data: Mapping[str, Any],
        *,
        db: Any = None,
        credential: Any = None,
        workspace_id: Any = None,
    ) -> Tuple[FirebaseHostingDeployExecutor, str, str]:
        token, project_id, site_id = await resolve_firebase_access_token(
            cred_data,
            db=db,
            credential=credential,
            workspace_id=workspace_id,
            transport=self._transport,
        )
        auth_mode = infer_firebase_auth_mode(cred_data)
        executor = FirebaseHostingDeployExecutor(
            access_token=token,
            project_id=project_id,
            site_id=site_id,
            use_user_project_header=(auth_mode == "oauth2_pkce"),
            transport=self._transport,
        )
        return executor, project_id, site_id

    async def validate_credential(
        self,
        cred_data: Mapping[str, Any],
        *,
        db: Any = None,
        credential: Any = None,
        workspace_id: Any = None,
    ) -> ProbeResult:
        """Verify Firebase Hosting auth and project/site reachability."""
        target_id = str(getattr(credential, "id", "") or cred_data.get("site_id") or cred_data.get("project_id") or "")
        try:
            token, project_id, site_id = await resolve_firebase_access_token(
                cred_data,
                db=db,
                credential=credential,
                workspace_id=workspace_id,
                transport=self._transport,
            )
            use_user_proj = infer_firebase_auth_mode(cred_data) == "oauth2_pkce"
            info = await probe_firebase_hosting_sites(
                token,
                project_id,
                site_id,
                use_user_project_header=use_user_proj,
                transport=self._transport,
            )
        except FirebaseHostingError as exc:
            return ProbeResult(
                target_id=target_id,
                provider=self.provider_id,
                kind=self.kind,
                ok=False,
                status="error",
                message=exc.user_message,
                details={"code": exc.code, "status_code": exc.status_code},
            )
        return ProbeResult(
            target_id=target_id or info["site_id"],
            provider=self.provider_id,
            kind=self.kind,
            ok=True,
            status="active",
            message=f"Connected to Firebase Hosting site '{info['site_id']}' ({info['default_url']}).",
            details=info,
        )

    async def deploy_preview(
        self,
        cred_data: Mapping[str, Any],
        files: Mapping[str, bytes],
        *,
        channel_or_branch: str,
        expire_ttl: str = "7d",
        release_message: Optional[str] = None,
        db: Any = None,
        credential: Any = None,
        workspace_id: Any = None,
    ) -> PreviewDeployOutput:
        """Deploy a static file bundle to an isolated Firebase Hosting preview channel."""
        executor, _, _ = await self._build_executor(
            cred_data, db=db, credential=credential, workspace_id=workspace_id
        )
        res = await executor.deploy_preview(
            files,
            channel_id=channel_or_branch,
            expire_ttl=expire_ttl,
            release_message=release_message,
        )
        return PreviewDeployOutput(
            provider=self.provider_id,
            target_ref=res.site_id,
            channel_or_branch=res.channel_id,
            version_ref=res.version_name,
            preview_url=res.preview_url,
            release_ref=res.release_name,
            file_count=res.file_count,
            uploaded_count=res.uploaded_count,
            content_manifest_sha256=res.content_manifest_sha256,
        )

    async def promote_live(
        self,
        cred_data: Mapping[str, Any],
        preview: PreviewDeployOutput,
        *,
        requested_version_ref: str,
        approval_grant: Optional[PromotionApproval],
        db: Any = None,
        credential: Any = None,
        workspace_id: Any = None,
    ) -> LivePromoteOutput:
        """Promote the exact approved Firebase preview version to the live channel."""
        executor, project_id, site_id = await self._build_executor(
            cred_data, db=db, credential=credential, workspace_id=workspace_id
        )
        if preview.target_ref != site_id:
            raise FirebaseHostingError(
                "SITE_MISMATCH",
                "Preview result does not match the credential-pinned Firebase Hosting site.",
            )
        preview_result = PreviewDeployResult(
            project_id=validate_project_id(project_id),
            site_id=validate_site_id(preview.target_ref),
            channel_id=preview.channel_or_branch,
            version_name=preview.version_ref,
            preview_url=preview.preview_url,
            release_name=preview.release_ref,
            file_count=preview.file_count,
            uploaded_count=preview.uploaded_count,
            content_manifest_sha256=preview.content_manifest_sha256,
        )
        live = await executor.promote_live(
            preview_result,
            requested_version_name=requested_version_ref,
            approval_grant=approval_grant,
        )
        return LivePromoteOutput(
            provider=self.provider_id,
            target_ref=live.site_id,
            version_ref=live.version_name,
            live_url=live.live_url,
            release_ref=live.release_name,
        )

    async def get_channel_release_info(
        self,
        cred_data: Mapping[str, Any],
        channel_or_branch: str,
        *,
        db: Any = None,
        credential: Any = None,
        workspace_id: Any = None,
    ) -> Tuple[str, Optional[Dict[str, str]]]:
        """Read current preview channel release metadata for idempotent workflow retry checks."""
        executor, _, site_id = await self._build_executor(
            cred_data, db=db, credential=credential, workspace_id=workspace_id
        )
        info = await executor.get_channel_release_info(channel_or_branch)
        return site_id, info

    async def get_live_release_info(
        self,
        cred_data: Mapping[str, Any],
        *,
        db: Any = None,
        credential: Any = None,
        workspace_id: Any = None,
    ) -> Tuple[str, Optional[Dict[str, str]]]:
        """Read current live release metadata for crash-recovery workflow probes."""
        executor, _, site_id = await self._build_executor(
            cred_data, db=db, credential=credential, workspace_id=workspace_id
        )
        info = await executor.get_live_release_info()
        return site_id, info

    def summarize_credential(
        self,
        credential: Any,
        cred_data: Optional[Mapping[str, Any]] = None,
    ) -> DeployTargetSummary:
        """Build a secret-free ``DeployTargetSummary`` for a Firebase Hosting ``Credential``."""
        project_id, site_id, auth_mode = _safe_firebase_coordinates(cred_data)
        metadata: Dict[str, Any] = {
            "credential_id": int(credential.id),
            "environment": getattr(credential, "environment", None),
            "source_kind": getattr(credential, "source_kind", None),
            "test_status": getattr(credential, "test_status", None),
        }
        if project_id:
            metadata["project_id"] = project_id
        if site_id:
            metadata["site_id"] = site_id
        if auth_mode:
            metadata["auth_mode"] = auth_mode
        return DeployTargetSummary(
            id=str(credential.id),
            provider=self.provider_id,
            kind=self.kind,
            name=str(getattr(credential, "name", "") or site_id or f"Firebase #{credential.id}"),
            status=_credential_status(credential),
            region_or_location=project_id or "global",
            url_or_endpoint=f"https://{site_id}.web.app" if site_id else None,
            capabilities=_FIREBASE_CAPABILITIES,
            metadata=metadata,
            created_at=_iso(getattr(credential, "created_at", None)),
            updated_at=_iso(getattr(credential, "updated_at", None)),
        )


__all__ = ["FIREBASE_CONNECT_HREF", "FIREBASE_PROVIDER_ID", "FirebaseHostingProvider"]
