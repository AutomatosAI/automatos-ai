"""PRD-322 Wave 2 (US-202) — Pure-cryptography RS256 Service Account + Google OAuth2 PKCE auth."""
from __future__ import annotations

import base64
import json
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

import httpx
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa

from core.security import web_access
from services.deploy_targets.firebase_errors import (
    FirebaseHostingError,
    translate_gcp_error,
    validate_project_id,
    validate_site_id,
)

GOOGLE_TOKEN_URI = "https://oauth2.googleapis.com/token"
GOOGLE_AUTHORIZE_URI = "https://accounts.google.com/o/oauth2/v2/auth"
FIREBASE_HOSTING_API_BASE = "https://firebasehosting.googleapis.com/v1beta1"
FIREBASE_HOSTING_SCOPE = "https://www.googleapis.com/auth/firebase.hosting"
MAX_SERVICE_ACCOUNT_JSON_BYTES = 32 * 1024
MIN_RSA_KEY_BITS = 2048
AUTH_TIMEOUT_SECONDS = 15.0

_SA_EMAIL_RE = re.compile(
    r"^[a-z0-9][a-z0-9._-]{0,127}@(?:[a-z0-9-]+\.iam|developer|appspot)\.gserviceaccount\.com$"
)


def infer_firebase_auth_mode(cred_data: Mapping[str, Any]) -> str:
    """Consistently infer Firebase Hosting auth mode across tester, deploy checks, and auth resolver."""
    explicit = str(cred_data.get("auth_mode") or "").strip().lower()
    if explicit:
        return explicit
    return "service_account" if cred_data.get("service_account_json") else "oauth2_pkce"


def firebase_oauth_server_overrides() -> Dict[str, str]:
    """Server-pinned Google OAuth2 parameters (never stored in or trusted from per-tenant encrypted_data)."""
    from config import config

    return {
        "token_url": GOOGLE_TOKEN_URI,
        "authorize_url": GOOGLE_AUTHORIZE_URI,
        "client_id": str(getattr(config, "GOOGLE_FIREBASE_OAUTH_CLIENT_ID", "") or "").strip(),
        "client_secret": str(getattr(config, "GOOGLE_FIREBASE_OAUTH_CLIENT_SECRET", "") or "").strip(),
        "required_scope": FIREBASE_HOSTING_SCOPE,
    }


@dataclass(frozen=True)
class ServiceAccountInfo:
    """Validated Google Cloud service account key material."""

    project_id: str
    client_email: str
    private_key: rsa.RSAPrivateKey
    token_uri: str = GOOGLE_TOKEN_URI


def _b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _parse_sa_payload(raw_json: Any) -> Dict[str, Any]:
    if isinstance(raw_json, Mapping):
        serialized = json.dumps(dict(raw_json)).encode("utf-8")
        if len(serialized) > MAX_SERVICE_ACCOUNT_JSON_BYTES:
            raise FirebaseHostingError("INVALID_SERVICE_ACCOUNT", "Service account JSON exceeds 32 KiB limit.")
        return dict(raw_json)
    if not isinstance(raw_json, str) or not raw_json.strip():
        raise FirebaseHostingError("INVALID_SERVICE_ACCOUNT", "Service account JSON is required.")
    encoded = raw_json.encode("utf-8")
    if len(encoded) > MAX_SERVICE_ACCOUNT_JSON_BYTES:
        raise FirebaseHostingError("INVALID_SERVICE_ACCOUNT", "Service account JSON exceeds 32 KiB limit.")
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise FirebaseHostingError("INVALID_SERVICE_ACCOUNT", "Service account JSON is not valid JSON.") from exc
    if not isinstance(parsed, dict):
        raise FirebaseHostingError("INVALID_SERVICE_ACCOUNT", "Service account JSON must be a JSON object.")
    return parsed


def parse_and_validate_service_account(
    raw_json: Any, *, expected_project_id: Optional[str] = None
) -> ServiceAccountInfo:
    """Strictly validate a GCP service account JSON key without leaking key material."""
    data = _parse_sa_payload(raw_json)
    if data.get("type") != "service_account":
        raise FirebaseHostingError("INVALID_SERVICE_ACCOUNT", "JSON key must have type='service_account'.")
    sa_project = validate_project_id(str(data.get("project_id") or ""))
    if expected_project_id:
        expected_clean = validate_project_id(expected_project_id)
        if sa_project != expected_clean:
            raise FirebaseHostingError(
                "PROJECT_ID_MISMATCH",
                "Service account project_id does not match the configured Firebase project_id.",
            )
    email = str(data.get("client_email") or "").strip().lower()
    if not _SA_EMAIL_RE.fullmatch(email):
        raise FirebaseHostingError("INVALID_SERVICE_ACCOUNT", "Service account client_email is not a valid GCP service account address.")
    token_uri = str(data.get("token_uri") or GOOGLE_TOKEN_URI).strip()
    if token_uri != GOOGLE_TOKEN_URI:
        raise FirebaseHostingError("INVALID_TOKEN_URI", f"Service account token_uri must be exactly {GOOGLE_TOKEN_URI}.")
    pem = str(data.get("private_key") or "").strip()
    if not pem:
        raise FirebaseHostingError("INVALID_SERVICE_ACCOUNT", "Service account JSON is missing private_key.")
    try:
        key = serialization.load_pem_private_key(pem.encode("utf-8"), password=None)
    except Exception as exc:
        raise FirebaseHostingError("INVALID_PRIVATE_KEY", "Service account private_key is not a valid unencrypted RSA PEM key.") from exc
    if not isinstance(key, rsa.RSAPrivateKey) or key.key_size < MIN_RSA_KEY_BITS:
        raise FirebaseHostingError("WEAK_PRIVATE_KEY", "Service account private_key must be an RSA key of at least 2048 bits.")
    return ServiceAccountInfo(project_id=sa_project, client_email=email, private_key=key, token_uri=GOOGLE_TOKEN_URI)


def build_rs256_jwt(
    sa: ServiceAccountInfo,
    *,
    scope: str = FIREBASE_HOSTING_SCOPE,
    now: Optional[int] = None,
    ttl_seconds: int = 300,
) -> str:
    """Sign a Google OAuth 2.0 JWT bearer assertion using pure-cryptography RS256."""
    iat = int(time.time()) if now is None else int(now)
    header = _b64url(json.dumps({"alg": "RS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8"))
    claims = _b64url(
        json.dumps(
            {
                "iss": sa.client_email,
                "scope": scope,
                "aud": GOOGLE_TOKEN_URI,
                "iat": iat,
                "exp": iat + ttl_seconds,
            },
            separators=(",", ":"),
        ).encode("utf-8")
    )
    signing_input = f"{header}.{claims}".encode("ascii")
    sig = sa.private_key.sign(signing_input, padding.PKCS1v15(), hashes.SHA256())
    return f"{header}.{claims}.{_b64url(sig)}"


async def send_pinned_google_request(
    method: str,
    url: str,
    *,
    headers: Optional[Dict[str, str]] = None,
    data: Optional[Dict[str, str]] = None,
    json_body: Optional[Dict[str, Any]] = None,
    content: Optional[bytes] = None,
    timeout: float = AUTH_TIMEOUT_SECONDS,
    transport: Optional[httpx.AsyncBaseTransport] = None,
) -> httpx.Response:
    """Send an HTTPS request to a Google API using DNS-pinned web_access (no redirects, no env proxy)."""
    if transport is not None:
        async with httpx.AsyncClient(
            transport=transport, timeout=timeout, follow_redirects=False, trust_env=False
        ) as client:
            return await client.request(
                method, url, headers=headers, data=data, json=json_body, content=content
            )
    target = await web_access.resolve_outbound_async(url, purpose="partner", enforce_switch=False)
    if not target.ok:
        raise FirebaseHostingError("OUTBOUND_REFUSED", "Outbound request to Google API was refused by network policy.")
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=False, trust_env=False) as client:
        req = web_access.build_pinned_request(
            client, method, url, target, headers=headers, data=data, json=json_body, content=content
        )
        return await client.send(req)


async def exchange_service_account_token(
    sa: ServiceAccountInfo,
    *,
    scope: str = FIREBASE_HOSTING_SCOPE,
    transport: Optional[httpx.AsyncBaseTransport] = None,
) -> str:
    """Exchange a signed RS256 JWT assertion for a short-lived Google OAuth2 access token."""
    assertion = build_rs256_jwt(sa, scope=scope)
    try:
        resp = await send_pinned_google_request(
            "POST",
            GOOGLE_TOKEN_URI,
            headers={"Accept": "application/json", "Content-Type": "application/x-www-form-urlencoded"},
            data={
                "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
                "assertion": assertion,
            },
            transport=transport,
        )
    except FirebaseHostingError:
        raise
    except httpx.HTTPError as exc:
        raise FirebaseHostingError("TOKEN_EXCHANGE_NETWORK", "Could not reach Google OAuth token endpoint.") from exc
    if not 200 <= resp.status_code < 300:
        raise translate_gcp_error(resp.status_code, resp.text)
    try:
        payload = resp.json()
    except ValueError as exc:
        raise FirebaseHostingError("TOKEN_EXCHANGE_INVALID", "Google OAuth token endpoint returned invalid JSON.") from exc
    token = str(payload.get("access_token") or "").strip()
    if not token:
        raise FirebaseHostingError("TOKEN_EXCHANGE_EMPTY", "Google OAuth token endpoint returned no access token.")
    return token


async def resolve_firebase_access_token(
    cred_data: Mapping[str, Any],
    *,
    db: Any = None,
    credential: Any = None,
    workspace_id: Any = None,
    acting_user_id: Optional[str] = None,
    transport: Optional[httpx.AsyncBaseTransport] = None,
) -> Tuple[str, str, str]:
    """Return ``(access_token, project_id, site_id)`` from either Service Account JSON or OAuth2 PKCE."""
    project_id = validate_project_id(str(cred_data.get("project_id") or ""))
    site_id = validate_site_id(str(cred_data.get("site_id") or ""), fallback_project_id=project_id)
    auth_mode = infer_firebase_auth_mode(cred_data)

    if auth_mode == "service_account":
        sa = parse_and_validate_service_account(
            cred_data.get("service_account_json"), expected_project_id=project_id
        )
        token = await exchange_service_account_token(sa, transport=transport)
        return token, project_id, site_id

    if auth_mode == "oauth2_pkce":
        if db is not None and credential is not None and workspace_id is not None:
            from core.credentials.drivers.oauth2_pkce import (
                OAuth2DriverError,
                OAuthScopeIsolationError,
                OAuthTokenExpiredError,
                get_or_refresh_access_token,
            )

            try:
                token = await get_or_refresh_access_token(
                    db,
                    credential=credential,
                    workspace_id=workspace_id,
                    acting_user_id=acting_user_id,
                    server_overrides=firebase_oauth_server_overrides(),
                    transport=transport,
                )
            except OAuthTokenExpiredError as exc:
                raise FirebaseHostingError("OAUTH_TOKEN_EXPIRED", str(exc), status_code=401) from exc
            except OAuthScopeIsolationError as exc:
                raise FirebaseHostingError("PERMISSION_DENIED", str(exc), status_code=403) from exc
            except OAuth2DriverError as exc:
                raise FirebaseHostingError("OAUTH_TRANSIENT_ERROR", str(exc), status_code=503) from exc
            return token, project_id, site_id
        raw_token = str(cred_data.get("access_token") or "").strip()
        if not raw_token:
            raise FirebaseHostingError(
                "OAUTH_NOT_AUTHORIZED",
                "Google OAuth sign-in is incomplete. Sign in with Google or provide a Service Account JSON.",
            )
        return raw_token, project_id, site_id

    raise FirebaseHostingError("INVALID_AUTH_MODE", "auth_mode must be 'service_account' or 'oauth2_pkce'.")


def _extract_verified_site_ids(payload: Any, clean_project: str, clean_site: str) -> list[str]:
    sites = payload.get("sites") if isinstance(payload, dict) else []
    site_ids = [
        str(s.get("name") or "").rsplit("/", 1)[-1]
        for s in (sites or [])
        if isinstance(s, Mapping) and s.get("name")
    ]
    if not site_ids:
        raise FirebaseHostingError(
            "FIREBASE_NOT_INITIALIZED",
            f"No Firebase Hosting sites exist yet in project '{clean_project}'. Open https://console.firebase.google.com/ and initialize Hosting on the $0 Spark plan.",
            status_code=404,
        )
    if clean_site not in site_ids:
        raise FirebaseHostingError(
            "SITE_NOT_FOUND",
            f"Hosting site '{clean_site}' was not found in Firebase project '{clean_project}'.",
            status_code=404,
        )
    return site_ids


async def probe_firebase_hosting_sites(
    access_token: str,
    project_id: str,
    site_id: str,
    *,
    use_user_project_header: bool = False,
    transport: Optional[httpx.AsyncBaseTransport] = None,
) -> Dict[str, Any]:
    """Probe ``GET /v1beta1/projects/{project_id}/sites`` to verify auth and Firebase initialization."""
    clean_project = validate_project_id(project_id)
    clean_site = validate_site_id(site_id, fallback_project_id=clean_project)
    url = f"{FIREBASE_HOSTING_API_BASE}/projects/{clean_project}/sites"
    headers = {"Authorization": f"Bearer {access_token}", "Accept": "application/json"}
    if use_user_project_header:
        headers["X-Goog-User-Project"] = clean_project
    try:
        resp = await send_pinned_google_request("GET", url, headers=headers, transport=transport)
    except FirebaseHostingError:
        raise
    except httpx.HTTPError as exc:
        raise FirebaseHostingError("FIREBASE_NETWORK_ERROR", "Could not reach Firebase Hosting API.") from exc
    if not 200 <= resp.status_code < 300:
        raise translate_gcp_error(resp.status_code, resp.text)
    try:
        payload = resp.json() if resp.content else {}
    except ValueError as exc:
        raise FirebaseHostingError("FIREBASE_API_ERROR", "Firebase Hosting returned invalid JSON.") from exc
    site_ids = _extract_verified_site_ids(payload, clean_project, clean_site)
    return {
        "project_id": clean_project,
        "site_id": clean_site,
        "sites_count": len(site_ids),
        "default_url": f"https://{clean_site}.web.app",
    }
