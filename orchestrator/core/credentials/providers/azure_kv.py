"""PRD-309 Wave 1: Azure Key Vault external secret source provider (AKS OIDC Workload Identity).

Exchanges the pod's projected OIDC federated token (``AZURE_FEDERATED_TOKEN_FILE``) for an Azure
Key Vault access token over pinned HTTPS (``follow_redirects=False``), then fetches the secret from
``https://<vault>.vault.azure.net`` over pinned outbound HTTP (``purpose="vault"``).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Tuple
from urllib.parse import urlencode

import httpx

from config import config

from core.credentials.external_sources import (
    ExternalSourceValidationError,
    map_remote_secret_to_fields,
)
from core.security.pinned_http import PinnedTransport
from core.security.web_access import build_pinned_request, resolve_outbound_async

logger = logging.getLogger(__name__)

_AZURE_KV_API_VERSION = "7.4"
_AZURE_KV_SCOPE = "https://vault.azure.net/.default"
_TOKEN_TIMEOUT = 10.0


def _read_workload_identity_env() -> Tuple[str, str, str]:
    tenant_id = (config.AZURE_TENANT_ID or "").strip()
    client_id = (config.AZURE_CLIENT_ID or "").strip()
    token_file = (config.AZURE_FEDERATED_TOKEN_FILE or "").strip()
    if not (tenant_id and client_id and token_file):
        raise ExternalSourceValidationError(
            "AKS Workload Identity is not configured (AZURE_TENANT_ID, AZURE_CLIENT_ID, "
            "and AZURE_FEDERATED_TOKEN_FILE are required for azure_key_vault)"
        )
    token_path = Path(token_file)
    if not token_path.is_file():
        raise ExternalSourceValidationError("AZURE_FEDERATED_TOKEN_FILE does not exist")
    assertion = token_path.read_text(encoding="utf-8").strip()
    if not assertion:
        raise ExternalSourceValidationError("AZURE_FEDERATED_TOKEN_FILE is empty")
    return tenant_id, client_id, assertion


def _secret_endpoint_url(cfg: Dict[str, Any]) -> str:
    base = cfg["vault_url"].rstrip("/")
    name = cfg["secret_name"]
    version = cfg.get("secret_version")
    if version:
        return f"{base}/secrets/{name}/{version}?api-version={_AZURE_KV_API_VERSION}"
    return f"{base}/secrets/{name}?api-version={_AZURE_KV_API_VERSION}"


def _token_request_payload(tenant_id: str, client_id: str, assertion: str) -> Tuple[str, bytes]:
    token_url = f"https://login.microsoftonline.com/{tenant_id}/oauth2/v2.0/token"
    body = urlencode({
        "client_id": client_id,
        "client_assertion_type": "urn:ietf:params:oauth:client-assertion-type:jwt-bearer",
        "client_assertion": assertion,
        "grant_type": "client_credentials",
        "scope": _AZURE_KV_SCOPE,
    }).encode("utf-8")
    return token_url, body


def _parse_json_field(resp: httpx.Response, field: str, label: str) -> str:
    try:
        payload = resp.json()
    except (ValueError, AttributeError) as exc:
        raise ExternalSourceValidationError(f"{label} returned invalid JSON") from exc
    if not isinstance(payload, dict) or payload.get(field) is None:
        raise ExternalSourceValidationError(f"{label} response missing {field}")
    value = str(payload[field])
    if field == "access_token" and not value:
        raise ExternalSourceValidationError(f"{label} response missing {field}")
    return value


def fetch_azure_secret_sync(
    cfg: Dict[str, Any],
    schema_definition: Any,
) -> Dict[str, Any]:
    """Fetch a secret from Azure Key Vault synchronously via pinned HTTPS."""
    tenant_id, client_id, assertion = _read_workload_identity_env()
    token_url, body = _token_request_payload(tenant_id, client_id, assertion)
    secret_url = _secret_endpoint_url(cfg)

    with httpx.Client(
        transport=PinnedTransport(purpose="identity"),
        timeout=_TOKEN_TIMEOUT,
        follow_redirects=False,
    ) as auth_client:
        tok_resp = auth_client.post(
            token_url,
            content=body,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
    if tok_resp.status_code != 200:
        raise ExternalSourceValidationError(
            f"Azure Workload Identity token exchange failed (HTTP {tok_resp.status_code})"
        )
    access_token = _parse_json_field(tok_resp, "access_token", "Azure token")

    with httpx.Client(
        transport=PinnedTransport(purpose="vault"),
        timeout=_TOKEN_TIMEOUT,
        follow_redirects=False,
    ) as kv_client:
        kv_resp = kv_client.get(
            secret_url,
            headers={"Authorization": f"Bearer {access_token}"},
        )
    if kv_resp.status_code != 200:
        raise ExternalSourceValidationError(
            f"Azure Key Vault secret read failed (HTTP {kv_resp.status_code})"
        )
    val = _parse_json_field(kv_resp, "value", "Azure Key Vault")
    return map_remote_secret_to_fields(val, cfg, schema_definition)


async def fetch_azure_secret_async(
    cfg: Dict[str, Any],
    schema_definition: Any,
) -> Dict[str, Any]:
    """Fetch a secret from Azure Key Vault asynchronously via pinned HTTPS."""
    tenant_id, client_id, assertion = _read_workload_identity_env()
    token_url, body = _token_request_payload(tenant_id, client_id, assertion)
    secret_url = _secret_endpoint_url(cfg)

    tok_target = await resolve_outbound_async(token_url, purpose="identity", enforce_switch=False)
    if not tok_target.ok:
        raise ExternalSourceValidationError(f"Azure token endpoint refused: {tok_target.reason}")
    kv_target = await resolve_outbound_async(secret_url, purpose="vault", enforce_switch=False)
    if not kv_target.ok:
        raise ExternalSourceValidationError(f"Azure Key Vault endpoint refused: {kv_target.reason}")

    async with httpx.AsyncClient(timeout=_TOKEN_TIMEOUT, follow_redirects=False) as client:
        tok_req = build_pinned_request(
            client,
            "POST",
            token_url,
            tok_target,
            content=body,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        tok_resp = await client.send(tok_req)
        if tok_resp.status_code != 200:
            raise ExternalSourceValidationError(
                f"Azure Workload Identity token exchange failed (HTTP {tok_resp.status_code})"
            )
        access_token = _parse_json_field(tok_resp, "access_token", "Azure token")

        kv_req = build_pinned_request(
            client,
            "GET",
            secret_url,
            kv_target,
            headers={"Authorization": f"Bearer {access_token}"},
        )
        kv_resp = await client.send(kv_req)

    if kv_resp.status_code != 200:
        raise ExternalSourceValidationError(
            f"Azure Key Vault secret read failed (HTTP {kv_resp.status_code})"
        )
    val = _parse_json_field(kv_resp, "value", "Azure Key Vault")
    return map_remote_secret_to_fields(val, cfg, schema_definition)
