"""PRD-322 Wave 2 (US-203) — Pure HTTPS Firebase Hosting REST v1beta1 deploy & promote executor.

Zero CLI, zero Docker. Verified live on ``$0`` Spark Firebase Hosting (``EXP-058``):
- Deterministic ``gzip(mtime=0)`` + SHA-256 ``:populateFiles``
- REST v1beta1 ``ServingConfig.Rewrite`` uses ``"path"`` (NOT CLI ``"destination"``)
- Missing preview channels return HTTP 400 (``"doesn't exist"``) or 404 -> auto-create + retry
- Existing preview channel releases omit ``.url`` -> fetch ``GET /sites/{site}/channels/{channel}``
- Upload URL strictly pinned to Google Firebase Hosting hosts via DNS-pinned ``web_access``
- Immutable ``project_id`` / ``site_id`` locked to the workspace credential (no runtime override)
"""
from __future__ import annotations

import asyncio
import gzip
import hashlib
import posixpath
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple
from urllib.parse import quote, urlparse

import httpx

from services.deploy_targets.firebase_auth import (
    FIREBASE_HOSTING_API_BASE,
    send_pinned_google_request,
)
from services.deploy_targets.firebase_errors import (
    FirebaseHostingError,
    parse_expire_ttl_seconds,
    translate_gcp_error,
    validate_channel_id,
    validate_project_id,
    validate_site_id,
    validate_version_name,
)

MAX_DEPLOY_FILES = 200
MAX_SINGLE_FILE_BYTES = 5 * 1024 * 1024
MAX_TOTAL_DEPLOY_BYTES = 20 * 1024 * 1024
MAX_UPLOAD_CONCURRENCY = 8
DEPLOY_TIMEOUT_SECONDS = 30.0

ALLOWED_UPLOAD_HOSTS = frozenset({
    "upload-firebasehosting.googleapis.com",
    "firebasehosting.googleapis.com",
})
ALLOWED_PREVIEW_HOST_SUFFIXES = (".web.app", ".firebaseapp.com")
_DEFAULT_REWRITES = ({"glob": "**", "path": "/index.html"},)


@dataclass(frozen=True)
class PreviewDeployResult:
    """Immutable result of deploying a static bundle to a Firebase Hosting preview channel."""

    project_id: str
    site_id: str
    channel_id: str
    version_name: str
    preview_url: str
    release_name: str
    file_count: int
    uploaded_count: int
    content_manifest_sha256: str


@dataclass(frozen=True)
class LivePromoteResult:
    """Result of promoting an exact previewed version to the live channel."""

    project_id: str
    site_id: str
    version_name: str
    live_url: str
    release_name: str


@dataclass(frozen=True)
class PromotionApproval:
    """Verified approval evidence required before ``promote_live`` executes any outbound call."""

    grant_id: str
    approved: bool
    workspace_id: str
    expected_workspace_id: str


def normalize_hosting_path(raw_path: str) -> str:
    """Validate and normalize a static asset path to a safe leading-slash POSIX path."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise FirebaseHostingError("INVALID_FILE_PATH", "Deploy file path cannot be empty.")
    if "\x00" in raw_path or "\\" in raw_path or any(ord(c) < 0x20 or ord(c) == 0x7F for c in raw_path):
        raise FirebaseHostingError("INVALID_FILE_PATH", "Deploy file path contains forbidden characters.")
    stripped = raw_path.strip().lstrip("/")
    norm = posixpath.normpath(stripped)
    if not norm or norm in (".", "..") or norm.startswith("../") or "/../" in f"/{norm}/":
        raise FirebaseHostingError("INVALID_FILE_PATH", "Deploy file path cannot traverse parent directories.")
    segments = [seg for seg in norm.split("/") if seg]
    if any(seg.startswith(".") for seg in segments):
        raise FirebaseHostingError("FORBIDDEN_FILE_PATH", "Hidden dotfiles and dot-directories cannot be deployed.")
    return f"/{norm}"


def prepare_gzipped_bundle(files: Mapping[str, bytes]) -> Tuple[Dict[str, str], Dict[str, bytes], str]:
    """Validate DoS caps, deterministically gzip files (mtime=0), and compute SHA-256 manifest."""
    if not files:
        raise FirebaseHostingError("EMPTY_BUNDLE", "At least one file is required to deploy.")
    if len(files) > MAX_DEPLOY_FILES:
        raise FirebaseHostingError("TOO_MANY_FILES", f"Bundle exceeds the maximum of {MAX_DEPLOY_FILES} files.")
    total_bytes = 0
    path_to_hash: Dict[str, str] = {}
    hash_to_gz: Dict[str, bytes] = {}
    for raw_path, raw_bytes in files.items():
        if not isinstance(raw_bytes, (bytes, bytearray)):
            raise FirebaseHostingError("INVALID_FILE_CONTENT", "Every deploy file must be raw bytes.")
        data = bytes(raw_bytes)
        if len(data) > MAX_SINGLE_FILE_BYTES:
            raise FirebaseHostingError("FILE_TOO_LARGE", "A deploy file exceeds the 5 MiB per-file limit.")
        total_bytes += len(data)
        if total_bytes > MAX_TOTAL_DEPLOY_BYTES:
            raise FirebaseHostingError("BUNDLE_TOO_LARGE", "Total deploy bundle exceeds the 20 MiB limit.")
        clean_path = normalize_hosting_path(raw_path)
        if clean_path in path_to_hash:
            raise FirebaseHostingError("DUPLICATE_FILE_PATH", "Duplicate normalized path detected in deploy bundle.")
        gz = gzip.compress(data, mtime=0)
        digest = hashlib.sha256(gz).hexdigest()
        path_to_hash[clean_path] = digest
        hash_to_gz[digest] = gz
    manifest_lines = "\n".join(f"{p}:{path_to_hash[p]}" for p in sorted(path_to_hash))
    manifest_sha = hashlib.sha256(manifest_lines.encode("utf-8")).hexdigest()
    return path_to_hash, hash_to_gz, manifest_sha


def validate_upload_url(raw_url: str) -> str:
    """Pin Firebase Hosting uploadUrl strictly to official HTTPS Google hosts on port 443."""
    cleaned = str(raw_url or "").strip().rstrip("/")
    try:
        parsed = urlparse(cleaned)
        port = parsed.port
    except ValueError as exc:
        raise FirebaseHostingError(
            "UNTRUSTED_UPLOAD_URL",
            "Firebase Hosting returned an untrusted upload URL; refusing to transmit files.",
        ) from exc
    if (
        parsed.scheme != "https"
        or (parsed.hostname or "").lower() not in ALLOWED_UPLOAD_HOSTS
        or port not in (None, 443)
        or "@" in parsed.netloc
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise FirebaseHostingError(
            "UNTRUSTED_UPLOAD_URL",
            "Firebase Hosting returned an untrusted upload URL; refusing to transmit files.",
        )
    return cleaned


def _validate_hosting_url(raw_url: str, fallback: str, *, site_id: str) -> str:
    cleaned = str(raw_url or "").strip()
    if not cleaned:
        return fallback
    try:
        parsed = urlparse(cleaned)
        port = parsed.port
    except ValueError:
        return fallback
    host = (parsed.hostname or "").lower()
    allowed_exact = {f"{site_id}{suffix}" for suffix in ALLOWED_PREVIEW_HOST_SUFFIXES}
    is_site_channel = host.startswith(f"{site_id}--") and host.endswith(ALLOWED_PREVIEW_HOST_SUFFIXES)
    if (
        parsed.scheme == "https"
        and port in (None, 443)
        and "@" not in parsed.netloc
        and (host in allowed_exact or is_site_channel)
    ):
        return cleaned
    return fallback


class FirebaseHostingDeployExecutor:
    """Stateless pure-HTTPS executor bound to one immutable ``(project_id, site_id)`` credential."""

    def __init__(
        self,
        *,
        access_token: str,
        project_id: str,
        site_id: Optional[str] = None,
        use_user_project_header: bool = False,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        token = str(access_token or "").strip()
        if not token:
            raise FirebaseHostingError("MISSING_ACCESS_TOKEN", "A valid Google access token is required.")
        self._access_token = token
        self.project_id = validate_project_id(project_id)
        self.site_id = validate_site_id(site_id or "", fallback_project_id=self.project_id)
        self._use_user_project_header = use_user_project_header
        self._transport = transport

    def _auth_headers(self, *, content_type: Optional[str] = None) -> Dict[str, str]:
        headers = {"Authorization": f"Bearer {self._access_token}", "Accept": "application/json"}
        if self._use_user_project_header:
            headers["X-Goog-User-Project"] = self.project_id
        if content_type:
            headers["Content-Type"] = content_type
        return headers

    async def _api_request(
        self,
        method: str,
        url: str,
        *,
        json_body: Optional[Dict[str, Any]] = None,
        content: Optional[bytes] = None,
        content_type: Optional[str] = None,
    ) -> httpx.Response:
        try:
            return await send_pinned_google_request(
                method,
                url,
                headers=self._auth_headers(content_type=content_type),
                json_body=json_body,
                content=content,
                timeout=DEPLOY_TIMEOUT_SECONDS,
                transport=self._transport,
            )
        except FirebaseHostingError:
            raise
        except httpx.HTTPError as exc:
            raise FirebaseHostingError("FIREBASE_NETWORK_ERROR", "Network error communicating with Firebase Hosting.") from exc

    async def _create_version(self) -> str:
        url = f"{FIREBASE_HOSTING_API_BASE}/sites/{self.site_id}/versions"
        body = {"config": {"rewrites": list(_DEFAULT_REWRITES)}}
        resp = await self._api_request("POST", url, json_body=body)
        if not 200 <= resp.status_code < 300:
            raise translate_gcp_error(resp.status_code, resp.text)
        data = resp.json() if resp.content else {}
        return validate_version_name(self.site_id, str(data.get("name") or ""))

    async def _populate_and_upload(
        self, version_name: str, path_to_hash: Dict[str, str], hash_to_gz: Dict[str, bytes]
    ) -> int:
        pop_url = f"{FIREBASE_HOSTING_API_BASE}/{version_name}:populateFiles"
        resp = await self._api_request("POST", pop_url, json_body={"files": path_to_hash})
        if not 200 <= resp.status_code < 300:
            raise translate_gcp_error(resp.status_code, resp.text)
        data = resp.json() if resp.content else {}
        required: Iterable[str] = data.get("uploadRequiredHashes") or []
        needed = [str(h) for h in required if str(h) in hash_to_gz]
        if not needed:
            return 0
        upload_base = validate_upload_url(str(data.get("uploadUrl") or ""))
        sem = asyncio.Semaphore(MAX_UPLOAD_CONCURRENCY)

        async def _upload_one(digest: str) -> None:
            async with sem:
                up = await self._api_request(
                    "POST",
                    f"{upload_base}/{quote(digest, safe='')}",
                    content=hash_to_gz[digest],
                    content_type="application/octet-stream",
                )
                if not 200 <= up.status_code < 300:
                    raise translate_gcp_error(up.status_code, up.text)

        await asyncio.gather(*(_upload_one(h) for h in needed))
        return len(needed)

    async def _finalize_version(self, version_name: str) -> None:
        url = f"{FIREBASE_HOSTING_API_BASE}/{version_name}?updateMask=status"
        resp = await self._api_request("PATCH", url, json_body={"status": "FINALIZED"})
        if not 200 <= resp.status_code < 300:
            raise translate_gcp_error(resp.status_code, resp.text)

    async def _release_to_channel(
        self,
        channel_id: str,
        version_name: str,
        *,
        ttl_seconds: Optional[int] = None,
        release_message: Optional[str] = None,
    ) -> Dict[str, Any]:
        rel_url = (
            f"{FIREBASE_HOSTING_API_BASE}/sites/{self.site_id}/channels/{channel_id}/releases"
            f"?versionName={quote(version_name, safe='/')}"
        )
        rel_body: Dict[str, Any] = {"message": release_message[:256]} if release_message else {}
        resp = await self._api_request("POST", rel_url, json_body=rel_body)
        if 200 <= resp.status_code < 300:
            return resp.json() if resp.content else {}
        missing_channel = channel_id != "live" and (
            resp.status_code == 404
            or (resp.status_code == 400 and ("doesn't exist" in resp.text.lower() or "not found" in resp.text.lower()))
        )
        if not missing_channel:
            raise translate_gcp_error(resp.status_code, resp.text)
        create_url = f"{FIREBASE_HOSTING_API_BASE}/sites/{self.site_id}/channels?channelId={quote(channel_id, safe='')}"
        create_body = {"ttl": f"{ttl_seconds or 7 * 86400}s"}
        created = await self._api_request("POST", create_url, json_body=create_body)
        if not 200 <= created.status_code < 300:
            raise translate_gcp_error(created.status_code, created.text)
        retry = await self._api_request("POST", rel_url, json_body=rel_body)
        if not 200 <= retry.status_code < 300:
            raise translate_gcp_error(retry.status_code, retry.text)
        return retry.json() if retry.content else {}

    async def get_channel_release_info(self, channel_id: str) -> Optional[Dict[str, str]]:
        """Read a Firebase Hosting channel's active release metadata (returns None only on 404/empty)."""
        url = f"{FIREBASE_HOSTING_API_BASE}/sites/{self.site_id}/channels/{channel_id}"
        resp = await self._api_request("GET", url)
        if resp.status_code == 404:
            return None
        if not 200 <= resp.status_code < 300:
            raise translate_gcp_error(resp.status_code, resp.text)
        try:
            data = resp.json() if resp.content else {}
        except ValueError as exc:
            raise FirebaseHostingError("FIREBASE_API_ERROR", "Firebase Hosting returned invalid JSON.") from exc
        rel = data.get("release") if isinstance(data, Mapping) else None
        if not isinstance(rel, Mapping):
            return None
        ver = rel.get("version") if isinstance(rel.get("version"), Mapping) else {}
        ver_name = str(ver.get("name") or "").strip()
        if not ver_name:
            return None
        raw_url = str(data.get("url") or "").strip()
        safe_url = _validate_hosting_url(raw_url, "", site_id=self.site_id)
        return {
            "version_name": ver_name,
            "release_name": str(rel.get("name") or ""),
            "url": safe_url,
            "message": str(rel.get("message") or ""),
        }

    async def _fetch_channel_url(self, channel_id: str) -> str:
        """Fetch Firebase's real randomized preview URL (bounded retries; never guess a broken URL)."""
        url = f"{FIREBASE_HOSTING_API_BASE}/sites/{self.site_id}/channels/{channel_id}"
        last_status = 503
        for attempt in range(3):
            resp = await self._api_request("GET", url)
            last_status = resp.status_code
            if 200 <= resp.status_code < 300:
                try:
                    data = resp.json() if resp.content else {}
                except ValueError:
                    data = {}
                safe = _validate_hosting_url(str(data.get("url") or ""), "", site_id=self.site_id)
                if safe:
                    return safe
            elif resp.status_code not in (404, 429) and resp.status_code < 500:
                raise translate_gcp_error(resp.status_code, resp.text)
            if attempt < 2:
                await asyncio.sleep(0.5 * (attempt + 1))
        raise FirebaseHostingError(
            "FIREBASE_NETWORK_ERROR",
            "Preview release succeeded, but Firebase did not return the preview channel URL yet. Retry shortly.",
            status_code=last_status if last_status >= 400 else 503,
        )

    async def get_live_release_info(self) -> Optional[Dict[str, str]]:
        """Read the currently live Firebase Hosting version/release for idempotent retry checks."""
        info = await self.get_channel_release_info("live")
        if info is None:
            return None
        return {
            "version_name": info["version_name"],
            "release_name": info["release_name"],
            "live_url": info["url"] or f"https://{self.site_id}.web.app",
        }

    async def deploy_preview(
        self,
        files: Mapping[str, bytes],
        *,
        channel_id: str,
        expire_ttl: str = "7d",
        release_message: Optional[str] = None,
    ) -> PreviewDeployResult:
        """Deploy a static file bundle to an isolated Firebase Hosting preview channel."""
        clean_channel = validate_channel_id(channel_id)
        ttl_seconds = parse_expire_ttl_seconds(expire_ttl)
        path_to_hash, hash_to_gz, manifest_sha = prepare_gzipped_bundle(files)
        version_name = await self._create_version()
        uploaded_count = await self._populate_and_upload(version_name, path_to_hash, hash_to_gz)
        await self._finalize_version(version_name)
        release = await self._release_to_channel(
            clean_channel, version_name, ttl_seconds=ttl_seconds, release_message=release_message
        )
        preview_url = await self._fetch_channel_url(clean_channel)
        return PreviewDeployResult(
            project_id=self.project_id,
            site_id=self.site_id,
            channel_id=clean_channel,
            version_name=version_name,
            preview_url=preview_url,
            release_name=str(release.get("name") or ""),
            file_count=len(path_to_hash),
            uploaded_count=uploaded_count,
            content_manifest_sha256=manifest_sha,
        )

    async def promote_live(
        self,
        preview_result: PreviewDeployResult,
        *,
        requested_version_name: str,
        approval_grant: Optional[PromotionApproval],
    ) -> LivePromoteResult:
        """Promote the exact approved preview version to live (zero re-upload, fail-closed)."""
        if (
            approval_grant is None
            or not approval_grant.approved
            or not approval_grant.grant_id
            or approval_grant.workspace_id != approval_grant.expected_workspace_id
        ):
            raise FirebaseHostingError(
                "APPROVAL_REQUIRED",
                "Live promotion requires a valid granted workspace approval before releasing.",
            )
        if preview_result.site_id != self.site_id or preview_result.project_id != self.project_id:
            raise FirebaseHostingError(
                "SITE_MISMATCH",
                "Preview result does not match the credential-pinned Firebase Hosting site.",
            )
        clean_version = validate_version_name(self.site_id, requested_version_name)
        if clean_version != preview_result.version_name:
            raise FirebaseHostingError(
                "VERSION_MISMATCH",
                "Requested live version does not match the previewed immutable version.",
            )
        release = await self._release_to_channel("live", clean_version)
        return LivePromoteResult(
            project_id=self.project_id,
            site_id=self.site_id,
            version_name=clean_version,
            live_url=f"https://{self.site_id}.web.app",
            release_name=str(release.get("name") or ""),
        )
