"""PRD-327 Wave 2 (US-203) — Pure HTTPS zero-S3 AWS Amplify Hosting DeployTargetProvider."""
from __future__ import annotations

import asyncio
import hashlib
import io
import posixpath
import time
import zipfile
from collections import OrderedDict
from datetime import datetime
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import boto3
import httpx
from botocore.exceptions import BotoCoreError, ClientError

from services.deploy_targets.aws_amplify_auth import (
    infer_aws_auth_mode,
    resolve_amplify_session_credentials,
    send_pinned_aws_put,
)
from services.deploy_targets.aws_amplify_errors import (
    AwsAmplifyHostingError,
    translate_aws_error,
    validate_amplify_app_id,
    validate_amplify_branch_name,
    validate_aws_region,
    validate_domain_name,
)
from services.deploy_targets.protocol import (
    KIND_CLOUD_HOSTING,
    DeployTargetKind,
    DeployTargetSummary,
    LivePromoteOutput,
    PreviewDeployOutput,
    ProbeResult,
    PromotionApproval,
)

AWS_AMPLIFY_PROVIDER_ID = "aws_amplify_hosting"
AWS_AMPLIFY_CONNECT_HREF = "/tools?capability=deploy_target&connect=aws_amplify_hosting"
_AMPLIFY_CAPABILITIES = ("static_bundle", "preview_branch", "live_promote", "custom_domain")

MAX_DEPLOY_FILES = 200
MAX_SINGLE_FILE_BYTES = 5 * 1024 * 1024
MAX_TOTAL_DEPLOY_BYTES = 20 * 1024 * 1024
ZIP_FIXED_TIMESTAMP = (2026, 1, 1, 0, 0, 0)
DEFAULT_PREVIEW_BRANCH = "preview"
DEFAULT_LIVE_BRANCH = "main"
JOB_POLL_INTERVAL_SECONDS = 1.5
JOB_POLL_TIMEOUT_SECONDS = 90.0
_MAX_CACHED_BUNDLES = 16


def _iso(dt: Optional[datetime]) -> Optional[str]:
    return dt.isoformat() if isinstance(dt, datetime) else None


def _credential_status(credential: Any) -> str:
    if not bool(getattr(credential, "is_active", True)):
        return "inactive"
    test_status = str(getattr(credential, "test_status", "") or "").strip().lower()
    return "expired" if test_status == "expired" else ("error" if test_status in {"failed", "error"} else "active")


def normalize_amplify_zip_path(raw_path: str) -> str:
    """Validate and normalize a static asset path to a safe relative POSIX path for zipping."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise AwsAmplifyHostingError("INVALID_FILE_PATH", "Deploy file path cannot be empty.")
    if "\x00" in raw_path or "\\" in raw_path or any(ord(c) < 0x20 or ord(c) == 0x7F for c in raw_path):
        raise AwsAmplifyHostingError("INVALID_FILE_PATH", "Deploy file path contains forbidden characters.")
    stripped = raw_path.strip()
    if stripped.startswith("/"):
        raise AwsAmplifyHostingError("INVALID_FILE_PATH", "Deploy file path cannot be absolute.")
    norm = posixpath.normpath(stripped)
    if not norm or norm in (".", "..") or norm.startswith("../") or "/../" in f"/{norm}/":
        raise AwsAmplifyHostingError("INVALID_FILE_PATH", "Deploy file path cannot traverse parent directories.")
    if any(seg.startswith(".") for seg in norm.split("/") if seg):
        raise AwsAmplifyHostingError("FORBIDDEN_FILE_PATH", "Hidden dotfiles and dot-directories cannot be deployed.")
    return norm


def build_deterministic_zip(files: Mapping[str, bytes]) -> Tuple[bytes, str, int]:
    """Build a deterministic ZIP_DEFLATED archive (fixed timestamp) -> ``(zip_bytes, sha256, count)``."""
    if not files:
        raise AwsAmplifyHostingError("EMPTY_BUNDLE", "At least one file is required to deploy.")
    if len(files) > MAX_DEPLOY_FILES:
        raise AwsAmplifyHostingError("TOO_MANY_FILES", f"Bundle exceeds the maximum of {MAX_DEPLOY_FILES} files.")

    normalized: Dict[str, bytes] = {}
    total_bytes = 0
    for raw_path, raw_bytes in files.items():
        if not isinstance(raw_bytes, (bytes, bytearray)):
            raise AwsAmplifyHostingError("INVALID_FILE_CONTENT", "Every deploy file must be raw bytes.")
        data = bytes(raw_bytes)
        if len(data) > MAX_SINGLE_FILE_BYTES:
            raise AwsAmplifyHostingError("FILE_TOO_LARGE", "A deploy file exceeds the 5 MiB per-file limit.")
        total_bytes += len(data)
        if total_bytes > MAX_TOTAL_DEPLOY_BYTES:
            raise AwsAmplifyHostingError("BUNDLE_TOO_LARGE", "Total deploy bundle exceeds the 20 MiB limit.")
        clean_path = normalize_amplify_zip_path(raw_path)
        if clean_path in normalized:
            raise AwsAmplifyHostingError("DUPLICATE_FILE_PATH", "Duplicate normalized path detected in deploy bundle.")
        normalized[clean_path] = data

    buf = io.BytesIO()
    manifest_parts: List[str] = []
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for clean_path in sorted(normalized):
            data = normalized[clean_path]
            info = zipfile.ZipInfo(filename=clean_path, date_time=ZIP_FIXED_TIMESTAMP)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, data)
            manifest_parts.append(f"{clean_path}:{hashlib.sha256(data).hexdigest()}")

    manifest_sha = hashlib.sha256("\n".join(manifest_parts).encode("utf-8")).hexdigest()
    return buf.getvalue(), manifest_sha, len(normalized)


def _parse_dns_record_line(raw_record: str, *, domain_name: str, purpose: str) -> Optional[Dict[str, str]]:
    cleaned = str(raw_record or "").strip()
    if not cleaned:
        return None
    parts = cleaned.split()
    if len(parts) == 2 and parts[0].upper() in {"CNAME", "A", "AAAA", "ANAME", "ALIAS", "TXT"}:
        rec_type, name, target = parts[0].upper(), domain_name, parts[1].rstrip(".")
    elif len(parts) >= 3:
        name, rec_type, target = parts[0].rstrip("."), parts[1].upper(), parts[2].rstrip(".")
        if not name or name == "@":
            name = domain_name
        elif "." not in name:
            name = f"{name}.{domain_name}"
    else:
        return None
    return {"type": rec_type, "name": name, "target": target, "purpose": purpose}


def _extract_domain_cname_rows(assoc: Mapping[str, Any], domain_name: str) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    cert_rec = assoc.get("certificateVerificationDNSRecord")
    if isinstance(cert_rec, str):
        parsed = _parse_dns_record_line(cert_rec, domain_name=domain_name, purpose="acm_verification")
        if parsed:
            rows.append(parsed)
    for sub in assoc.get("subDomains") or ():
        if not isinstance(sub, Mapping):
            continue
        setting = sub.get("subDomainSetting") if isinstance(sub.get("subDomainSetting"), Mapping) else {}
        branch = str(setting.get("branchName") or "").strip()
        prefix = str(setting.get("prefix") or "").strip()
        purpose = f"branch:{branch}" if branch else "subdomain_routing"
        parsed = _parse_dns_record_line(str(sub.get("dnsRecord") or ""), domain_name=domain_name, purpose=purpose)
        if parsed:
            if prefix and not parsed["name"].startswith(f"{prefix}."):
                parsed["name"] = f"{prefix}.{domain_name}"
            rows.append(parsed)
    return rows


def _resolve_pinned_coordinates(cred_data: Mapping[str, Any]) -> Tuple[str, str, str, str, Optional[str]]:
    region = validate_aws_region(cred_data.get("region"))
    app_id = validate_amplify_app_id(cred_data.get("app_id"))
    preview_branch = validate_amplify_branch_name(cred_data.get("preview_branch") or DEFAULT_PREVIEW_BRANCH)
    live_branch = validate_amplify_branch_name(cred_data.get("live_branch") or DEFAULT_LIVE_BRANCH)
    if preview_branch == live_branch:
        raise AwsAmplifyHostingError(
            "INVALID_AMPLIFY_BRANCH",
            "Preview branch and live branch must be distinct.",
            status_code=400,
        )
    raw_domain = str(cred_data.get("custom_domain") or "").strip()
    return region, app_id, preview_branch, live_branch, (validate_domain_name(raw_domain) if raw_domain else None)


def _safe_amplify_summary_fields(cred_data: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    if not isinstance(cred_data, Mapping):
        return {}
    out: Dict[str, Any] = {
        key: str(cred_data[key]).strip()
        for key in ("region", "app_id", "preview_branch", "live_branch", "custom_domain")
        if str(cred_data.get(key) or "").strip()
    }
    out.setdefault("preview_branch", DEFAULT_PREVIEW_BRANCH)
    out.setdefault("live_branch", DEFAULT_LIVE_BRANCH)
    try:
        out["auth_mode"] = infer_aws_auth_mode(cred_data)
    except AwsAmplifyHostingError:
        pass
    return out


def _assert_promotion_approved(
    approval_grant: Optional[PromotionApproval],
    preview: PreviewDeployOutput,
    *,
    app_id: str,
    requested_version_ref: str,
) -> PromotionApproval:
    if (
        approval_grant is None
        or not approval_grant.approved
        or not str(approval_grant.grant_id or "").strip()
        or not str(approval_grant.workspace_id or "").strip()
        or approval_grant.workspace_id != approval_grant.expected_workspace_id
    ):
        raise AwsAmplifyHostingError(
            "APPROVAL_REQUIRED",
            "Live promotion requires a valid granted workspace approval before deploying to live.",
            status_code=403,
        )
    if not str(preview.target_ref or "").strip() or preview.target_ref != app_id:
        raise AwsAmplifyHostingError(
            "APP_ID_MISMATCH",
            "Preview result does not match the credential-pinned AWS Amplify App ID.",
            status_code=400,
        )
    if (
        not str(requested_version_ref or "").strip()
        or not str(preview.version_ref or "").strip()
        or requested_version_ref != preview.version_ref
    ):
        raise AwsAmplifyHostingError(
            "VERSION_MISMATCH",
            "Requested live version does not match the approved preview job.",
            status_code=400,
        )
    return approval_grant


class AwsAmplifyHostingProvider:
    """Pure-HTTPS zero-S3 ``DeployTargetProvider`` for AWS Amplify Hosting (PRD-327 Wave 2)."""

    provider_id: str = AWS_AMPLIFY_PROVIDER_ID
    display_name: str = "AWS Amplify Hosting"
    kind: DeployTargetKind = KIND_CLOUD_HOSTING
    supports_static_bundle: bool = True
    connect_href: str = AWS_AMPLIFY_CONNECT_HREF

    def __init__(
        self,
        *,
        client_factory: Optional[Callable[[Dict[str, Any]], Any]] = None,
        sts_client_factory: Optional[Callable[[str], Any]] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        poll_interval: float = JOB_POLL_INTERVAL_SECONDS,
        poll_timeout: float = JOB_POLL_TIMEOUT_SECONDS,
    ) -> None:
        self._client_factory = client_factory
        self._sts_client_factory = sts_client_factory
        self._transport = transport
        self._poll_interval = poll_interval
        self._poll_timeout = poll_timeout
        self._bundle_cache: "OrderedDict[Tuple[str, str], Tuple[bytes, str]]" = OrderedDict()

    def _cache_bundle(self, app_id: str, job_id: str, zip_bytes: bytes, manifest_sha: str) -> None:
        key = (app_id, job_id)
        self._bundle_cache[key] = (zip_bytes, manifest_sha)
        self._bundle_cache.move_to_end(key)
        while len(self._bundle_cache) > _MAX_CACHED_BUNDLES:
            self._bundle_cache.popitem(last=False)

    def _create_amplify_client_sync(self, cred_data: Mapping[str, Any], workspace_id: Any) -> Tuple[Any, str]:
        region = validate_aws_region(cred_data.get("region"))
        sts = self._sts_client_factory(region) if self._sts_client_factory is not None else None
        session_creds = resolve_amplify_session_credentials(cred_data, workspace_id, sts_client=sts)
        if self._client_factory is not None:
            return self._client_factory(session_creds), region
        kwargs: Dict[str, Any] = {
            "region_name": session_creds["region_name"],
            "aws_access_key_id": session_creds["aws_access_key_id"],
            "aws_secret_access_key": session_creds["aws_secret_access_key"],
        }
        if session_creds.get("aws_session_token"):
            kwargs["aws_session_token"] = session_creds["aws_session_token"]
        return boto3.client("amplify", **kwargs), region

    async def _poll_deployment_job(self, client: Any, region: str, app_id: str, branch: str, job_id: str) -> None:
        deadline = time.monotonic() + self._poll_timeout
        while True:
            try:
                job_resp = await asyncio.to_thread(client.get_job, appId=app_id, branchName=branch, jobId=job_id)
            except (ClientError, BotoCoreError) as exc:
                raise translate_aws_error(exc, region=region) from exc
            summary = (job_resp.get("job") or {}).get("summary") if isinstance(job_resp, Mapping) else {}
            status = str((summary or {}).get("status") or "").upper()
            if status == "SUCCEED":
                return
            if status in {"FAILED", "CANCELLED"}:
                raise AwsAmplifyHostingError(
                    "AMPLIFY_DEPLOY_FAILED",
                    f"AWS Amplify deployment job '{job_id}' on branch '{branch}' ended with status '{status}'.",
                    status_code=502,
                )
            if time.monotonic() >= deadline:
                raise AwsAmplifyHostingError(
                    "AMPLIFY_DEPLOY_TIMEOUT",
                    f"Timed out waiting for AWS Amplify deployment job '{job_id}' on branch '{branch}'.",
                    status_code=504,
                    transient=True,
                )
            await asyncio.sleep(self._poll_interval)

    async def _deploy_zip_to_branch(
        self, client: Any, region: str, app_id: str, branch: str, zip_bytes: bytes
    ) -> str:
        try:
            created = await asyncio.to_thread(client.create_deployment, appId=app_id, branchName=branch)
        except (ClientError, BotoCoreError) as exc:
            raise translate_aws_error(exc, region=region) from exc
        job_id = str(created.get("jobId") or "").strip() if isinstance(created, Mapping) else ""
        upload_url = str(created.get("zipUploadUrl") or "").strip() if isinstance(created, Mapping) else ""
        if not job_id or not upload_url:
            raise AwsAmplifyHostingError(
                "AMPLIFY_INVALID_RESPONSE",
                "AWS Amplify CreateDeployment did not return jobId and zipUploadUrl.",
                status_code=502,
            )
        put_resp = await send_pinned_aws_put(upload_url, zip_bytes, transport=self._transport)
        if not 200 <= put_resp.status_code < 300:
            raise AwsAmplifyHostingError(
                "AMPLIFY_UPLOAD_FAILED",
                f"Uploading static zip bundle to AWS Amplify failed (HTTP {put_resp.status_code}).",
                status_code=put_resp.status_code if 400 <= put_resp.status_code < 600 else 502,
                transient=put_resp.status_code >= 500,
            )
        try:
            await asyncio.to_thread(client.start_deployment, appId=app_id, branchName=branch, jobId=job_id)
        except (ClientError, BotoCoreError) as exc:
            raise translate_aws_error(exc, region=region) from exc
        await self._poll_deployment_job(client, region, app_id, branch, job_id)
        return job_id

    async def validate_credential(
        self, cred_data: Mapping[str, Any], *, db: Any = None, credential: Any = None, workspace_id: Any = None
    ) -> ProbeResult:
        """Verify AWS Amplify auth, pinned App ID, and preview/live branches via ``asyncio.to_thread``."""
        _ = db
        target_id = str(getattr(credential, "id", "") or cred_data.get("app_id") or "")
        effective_ws = workspace_id or getattr(credential, "workspace_id", None)
        try:
            region, app_id, preview_branch, live_branch, _ = _resolve_pinned_coordinates(cred_data)
            client, _ = await asyncio.to_thread(self._create_amplify_client_sync, cred_data, effective_ws)
            try:
                app_resp = await asyncio.to_thread(client.get_app, appId=app_id)
                await asyncio.to_thread(client.get_branch, appId=app_id, branchName=preview_branch)
                await asyncio.to_thread(client.get_branch, appId=app_id, branchName=live_branch)
            except (ClientError, BotoCoreError) as exc:
                raise translate_aws_error(exc, region=region) from exc
        except AwsAmplifyHostingError as exc:
            return ProbeResult(
                target_id=target_id, provider=self.provider_id, kind=self.kind, ok=False, status="error",
                message=exc.user_message,
                details={"code": exc.code, "status_code": exc.status_code, "hint": exc.hint},
            )
        app_obj = app_resp.get("app") if isinstance(app_resp, Mapping) else {}
        app_name = str((app_obj or {}).get("name") or app_id)
        return ProbeResult(
            target_id=target_id or app_id, provider=self.provider_id, kind=self.kind, ok=True, status="active",
            message=f"Connected to AWS Amplify app '{app_name}' ({app_id}) in {region}.",
            details={
                "app_id": app_id, "app_name": app_name, "region": region,
                "preview_branch": preview_branch, "live_branch": live_branch,
                "live_url": f"https://{live_branch}.{app_id}.amplifyapp.com",
            },
        )

    async def deploy_preview(
        self, cred_data: Mapping[str, Any], files: Mapping[str, bytes], *,
        channel_or_branch: str = DEFAULT_PREVIEW_BRANCH, expire_ttl: str = "7d",
        release_message: Optional[str] = None, db: Any = None, credential: Any = None, workspace_id: Any = None,
    ) -> PreviewDeployOutput:
        """Deploy a deterministic static zip bundle to the credential-pinned preview branch."""
        _ = (channel_or_branch, expire_ttl, release_message, db)
        region, app_id, preview_branch, _, _ = _resolve_pinned_coordinates(cred_data)
        zip_bytes, manifest_sha, file_count = build_deterministic_zip(files)
        effective_ws = workspace_id or getattr(credential, "workspace_id", None)
        client, _ = await asyncio.to_thread(self._create_amplify_client_sync, cred_data, effective_ws)
        job_id = await self._deploy_zip_to_branch(client, region, app_id, preview_branch, zip_bytes)
        self._cache_bundle(app_id, job_id, zip_bytes, manifest_sha)
        return PreviewDeployOutput(
            provider=self.provider_id, target_ref=app_id, channel_or_branch=preview_branch,
            version_ref=job_id, preview_url=f"https://{preview_branch}.{app_id}.amplifyapp.com/",
            release_ref=f"apps/{app_id}/branches/{preview_branch}/jobs/{job_id}",
            file_count=file_count, uploaded_count=file_count, content_manifest_sha256=manifest_sha,
        )

    def _resolve_verified_promote_bundle(
        self, app_id: str, version_ref: str, files: Optional[Mapping[str, bytes]], expected_sha: str
    ) -> bytes:
        if files is not None:
            zip_bytes, actual_sha, _ = build_deterministic_zip(files)
        else:
            cached = self._bundle_cache.get((app_id, version_ref))
            if cached is None:
                raise AwsAmplifyHostingError(
                    "BUNDLE_REQUIRED",
                    "Static bundle bytes are required to verify SHA-256 integrity before live promotion.",
                    status_code=400,
                )
            zip_bytes, actual_sha = cached
        cleaned_expected = str(expected_sha or "").strip()
        if not cleaned_expected or actual_sha != cleaned_expected:
            raise AwsAmplifyHostingError(
                "MANIFEST_MISMATCH",
                "Bundle content SHA-256 is missing or does not match the approved preview manifest; refusing live promotion.",
                status_code=409,
            )
        return zip_bytes

    async def promote_live(
        self, cred_data: Mapping[str, Any], preview: PreviewDeployOutput, *,
        requested_version_ref: str, approval_grant: Optional[PromotionApproval],
        files: Optional[Mapping[str, bytes]] = None, expected_manifest_sha256: Optional[str] = None,
        db: Any = None, credential: Any = None, workspace_id: Any = None,
    ) -> LivePromoteOutput:
        """Promote the verified static bundle to the pinned live branch (strictly fail-closed)."""
        _ = db
        region, app_id, _, live_branch, _ = _resolve_pinned_coordinates(cred_data)
        grant = _assert_promotion_approved(
            approval_grant, preview, app_id=app_id, requested_version_ref=requested_version_ref
        )
        expected_sha = str(expected_manifest_sha256 or preview.content_manifest_sha256 or "").strip()
        zip_bytes = self._resolve_verified_promote_bundle(
            app_id, requested_version_ref or preview.version_ref, files, expected_sha
        )
        effective_ws = workspace_id or getattr(credential, "workspace_id", None) or grant.workspace_id
        client, _ = await asyncio.to_thread(self._create_amplify_client_sync, cred_data, effective_ws)
        live_job_id = await self._deploy_zip_to_branch(client, region, app_id, live_branch, zip_bytes)
        return LivePromoteOutput(
            provider=self.provider_id, target_ref=app_id, version_ref=live_job_id,
            live_url=f"https://{live_branch}.{app_id}.amplifyapp.com/",
            release_ref=f"apps/{app_id}/branches/{live_branch}/jobs/{live_job_id}",
        )

    async def get_custom_domain_cnames(
        self, cred_data: Mapping[str, Any], *, domain_name: Optional[str] = None, workspace_id: Any = None
    ) -> Dict[str, Any]:
        """Fetch Amplify custom-domain association and parse ACM verification & subdomain CNAME rows."""
        region, app_id, _, _, pinned_domain = _resolve_pinned_coordinates(cred_data)
        target_domain = validate_domain_name(domain_name or pinned_domain or "")
        client, _ = await asyncio.to_thread(self._create_amplify_client_sync, cred_data, workspace_id)
        try:
            resp = await asyncio.to_thread(client.get_domain_association, appId=app_id, domainName=target_domain)
        except (ClientError, BotoCoreError) as exc:
            raise translate_aws_error(exc, region=region) from exc
        assoc = resp.get("domainAssociation") if isinstance(resp, Mapping) else {}
        assoc_map = assoc if isinstance(assoc, Mapping) else {}
        return {
            "domain_name": target_domain,
            "domain_status": str(assoc_map.get("domainStatus") or "UNKNOWN"),
            "records": _extract_domain_cname_rows(assoc_map, target_domain),
        }

    def summarize_credential(
        self, credential: Any, cred_data: Optional[Mapping[str, Any]] = None
    ) -> DeployTargetSummary:
        """Build a secret-free ``DeployTargetSummary`` exposing only non-secret Amplify coordinates."""
        coords = _safe_amplify_summary_fields(cred_data)
        app_id, region = coords.get("app_id"), coords.get("region")
        live_branch = coords.get("live_branch", DEFAULT_LIVE_BRANCH)
        metadata: Dict[str, Any] = {
            "credential_id": int(credential.id), "environment": getattr(credential, "environment", None),
            "source_kind": getattr(credential, "source_kind", None),
            "test_status": getattr(credential, "test_status", None), **coords,
        }
        return DeployTargetSummary(
            id=str(credential.id), provider=self.provider_id, kind=self.kind,
            name=str(getattr(credential, "name", "") or app_id or f"AWS Amplify #{credential.id}"),
            status=_credential_status(credential), region_or_location=region or "aws",
            url_or_endpoint=f"https://{live_branch}.{app_id}.amplifyapp.com" if app_id else None,
            capabilities=_AMPLIFY_CAPABILITIES, metadata=metadata,
            created_at=_iso(getattr(credential, "created_at", None)),
            updated_at=_iso(getattr(credential, "updated_at", None)),
        )


__all__ = [
    "AWS_AMPLIFY_CONNECT_HREF", "AWS_AMPLIFY_PROVIDER_ID", "AwsAmplifyHostingProvider",
    "DEFAULT_LIVE_BRANCH", "DEFAULT_PREVIEW_BRANCH", "JOB_POLL_INTERVAL_SECONDS",
    "JOB_POLL_TIMEOUT_SECONDS", "MAX_DEPLOY_FILES", "MAX_SINGLE_FILE_BYTES",
    "MAX_TOTAL_DEPLOY_BYTES", "ZIP_FIXED_TIMESTAMP", "build_deterministic_zip",
    "normalize_amplify_zip_path",
]
