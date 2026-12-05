"""Entra ID / AKS Workload Identity token provider (ENT-016).

Acquires short-lived Microsoft Entra ID OAuth2 bearer tokens from a pod's projected
Kubernetes ServiceAccount JWT (``AZURE_FEDERATED_TOKEN_FILE``, ``AZURE_CLIENT_ID``,
``AZURE_TENANT_ID``) via standard RFC 7523 ``client_credentials`` assertion exchange,
using ``httpx`` (already locked in the orchestrator) with zero extra SDK dependencies.

Tokens are cached in memory per scope and refreshed automatically before expiry.
Token values and JWT assertions are never logged or included in error messages.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional

import httpx

from config import config

logger = logging.getLogger(__name__)

FOUNDRY_SCOPE = "https://cognitiveservices.azure.com/.default"
STORAGE_SCOPE = "https://storage.azure.com/.default"
JWT_BEARER_ASSERTION_TYPE = "urn:ietf:params:oauth:client-assertion-type:jwt-bearer"
DEFAULT_AUTHORITY_HOST = "https://login.microsoftonline.com"
TOKEN_REFRESH_MARGIN_SECONDS = 300.0
DEFAULT_EXPIRES_IN_SECONDS = 3600.0
TOKEN_TIMEOUT_SECONDS = 10.0


class AzureIdentityError(RuntimeError):
    """Raised when an Entra Workload Identity token cannot be acquired."""


@dataclass(frozen=True)
class _CachedToken:
    access_token: str
    expires_at: float


_lock = threading.Lock()
_cache: Dict[str, _CachedToken] = {}


def azure_workload_identity_enabled() -> bool:
    """True when Azure AKS Workload Identity auth is opted in."""
    return bool(config.AZURE_USE_WORKLOAD_IDENTITY)


def _identity_settings() -> tuple[str, str, str, str]:
    """Read and validate the AKS Workload Identity settings from ``config``."""
    tenant_id = (config.AZURE_TENANT_ID or "").strip()
    client_id = (config.AZURE_CLIENT_ID or "").strip()
    token_file = (config.AZURE_FEDERATED_TOKEN_FILE or "").strip()
    authority = (config.AZURE_AUTHORITY_HOST or DEFAULT_AUTHORITY_HOST).strip().rstrip("/")
    missing = [
        name
        for name, val in (
            ("AZURE_TENANT_ID", tenant_id),
            ("AZURE_CLIENT_ID", client_id),
            ("AZURE_FEDERATED_TOKEN_FILE", token_file),
        )
        if not val
    ]
    if missing:
        raise AzureIdentityError(
            f"Azure Workload Identity requires {', '.join(missing)} to be set by the pod environment."
        )
    return tenant_id, client_id, token_file, authority


def _read_federated_assertion(token_file: str) -> str:
    """Read the projected Kubernetes ServiceAccount JWT from ``token_file``."""
    try:
        assertion = Path(token_file).read_text(encoding="utf-8").strip()
    except OSError as exc:
        logger.error("Failed reading AZURE_FEDERATED_TOKEN_FILE [%s]", type(exc).__name__)
        raise AzureIdentityError("Could not read AZURE_FEDERATED_TOKEN_FILE for Azure Workload Identity.") from None
    if not assertion:
        raise AzureIdentityError("AZURE_FEDERATED_TOKEN_FILE is empty.")
    return assertion


def _entra_error_detail(response: httpx.Response) -> str:
    """Extract non-secret Entra OAuth error code and AADSTS error_codes for diagnostics."""
    try:
        body = response.json()
    except ValueError:
        return ""
    if not isinstance(body, dict):
        return ""
    parts = []
    err = body.get("error")
    if isinstance(err, str) and err:
        parts.append(f"error={err}")
    codes = body.get("error_codes")
    if isinstance(codes, list) and codes:
        parts.append("codes=" + ",".join(f"AADSTS{c}" for c in codes[:5]))
    return f" ({', '.join(parts)})" if parts else ""


def _exchange_token(scope: str) -> _CachedToken:
    """Exchange the pod's projected JWT for a scoped Entra access token."""
    tenant_id, client_id, token_file, authority = _identity_settings()
    assertion = _read_federated_assertion(token_file)
    token_url = f"{authority}/{tenant_id}/oauth2/v2.0/token"
    payload = {
        "client_id": client_id,
        "client_assertion_type": JWT_BEARER_ASSERTION_TYPE,
        "client_assertion": assertion,
        "grant_type": "client_credentials",
        "scope": scope,
    }
    try:
        response = httpx.post(token_url, data=payload, timeout=TOKEN_TIMEOUT_SECONDS)
    except httpx.HTTPError as exc:
        logger.error("Entra Workload Identity token request failed for scope %s [%s]", scope, type(exc).__name__)
        raise AzureIdentityError(f"Entra token request failed ({type(exc).__name__}).") from None
    if response.status_code != 200:
        detail = _entra_error_detail(response)
        logger.error(
            "Entra Workload Identity token endpoint returned HTTP %s for scope %s%s",
            response.status_code, scope, detail,
        )
        raise AzureIdentityError(f"Entra token exchange failed with HTTP {response.status_code}{detail}.")
    try:
        data = response.json()
    except ValueError:
        raise AzureIdentityError("Entra token endpoint returned a non-JSON response.") from None
    if not isinstance(data, dict):
        raise AzureIdentityError("Entra token endpoint returned a non-object JSON response.")
    access_token = str(data.get("access_token") or "")
    if not access_token:
        raise AzureIdentityError("Entra token response did not contain an access_token.")
    expires_in = float(data.get("expires_in") or DEFAULT_EXPIRES_IN_SECONDS)
    return _CachedToken(access_token=access_token, expires_at=time.monotonic() + expires_in)


def get_azure_token(scope: str, *, force_refresh: bool = False) -> str:
    """Return a valid Entra bearer token for ``scope``, cached until near expiry."""
    now = time.monotonic()
    cached: Optional[_CachedToken] = None if force_refresh else _cache.get(scope)
    if cached is not None and now < cached.expires_at - TOKEN_REFRESH_MARGIN_SECONDS:
        return cached.access_token
    with _lock:
        cached = None if force_refresh else _cache.get(scope)
        if cached is not None and time.monotonic() < cached.expires_at - TOKEN_REFRESH_MARGIN_SECONDS:
            return cached.access_token
        fresh = _exchange_token(scope)
        _cache[scope] = fresh
        return fresh.access_token


def foundry_token_provider() -> Callable[[], str]:
    """Callable suitable for ``OpenAI(api_key=...)`` against Microsoft Foundry."""
    return lambda: get_azure_token(FOUNDRY_SCOPE)


def storage_token_provider() -> Callable[[], str]:
    """Callable returning a bearer token for Azure Blob Storage data-plane calls."""
    return lambda: get_azure_token(STORAGE_SCOPE)


def reset_azure_token_cache() -> None:
    """Clear all cached Entra tokens (tests)."""
    with _lock:
        _cache.clear()


__all__ = [
    "AzureIdentityError",
    "DEFAULT_AUTHORITY_HOST",
    "FOUNDRY_SCOPE",
    "STORAGE_SCOPE",
    "azure_workload_identity_enabled",
    "foundry_token_provider",
    "get_azure_token",
    "reset_azure_token_cache",
    "storage_token_provider",
]
