"""EXP-010 (IDEA-033) spike: vendor-neutral ExternalAIGateway lock and per-agent attribution headers.

Complements ``bedrock`` (PRD-284) and ``own_server`` (PRD-285) by letting regulated enterprise
installs lock 100% of outbound LLM and federated MCP-Out traffic behind a customer-owned AI gateway
(Foundry APIM, AWS Bedrock AgentCore Gateway, Kong, LiteLLM, Envoy) with deterministic FinOps/DLP
attribution headers and W3C ``traceparent`` propagation.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple
from urllib.parse import urlparse

from core.edition_start_up import EditionNotReady

AI_GATEWAY = "ai_gateway"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_HEADER_SAFE_RE = re.compile(r"[^\x20-\x7e]")
_TRACEPARENT_RE = re.compile(r"^[0-9a-f]{2}-[0-9a-f]{32}-[0-9a-f]{16}-[0-9a-f]{2}$")
_VALID_AUTH_MODES = frozenset({"bearer", "managed_identity", "api_key_header", "none"})


@dataclass(frozen=True)
class AttributionContext:
    """Actor/workload lineage attached to every outbound LLM and MCP-Out request."""

    workspace_id: str
    agent_id: Optional[str] = None
    role: Optional[str] = None
    actor_id: Optional[str] = None
    traceparent: Optional[str] = None


@dataclass(frozen=True)
class ExternalAIGatewayConfig:
    """Validated gateway endpoints and routing lock configuration."""

    base_url: str
    mcp_base_url: Optional[str]
    auth_mode: str
    allowed_models: Tuple[str, ...]
    default_model: str
    system_model: str


def _trimmed(env: Mapping[str, Any], name: str) -> str:
    return str(env.get(name) or "").strip()


def _validate_gateway_url(raw: str, env_name: str) -> str:
    cleaned = (raw or "").strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise EditionNotReady(f"{env_name} must be a valid https:// URL (got {raw!r}).")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise EditionNotReady(f"{env_name} must not contain embedded credentials, query, or fragment.")
    if parsed.scheme == "http" and parsed.hostname.lower() not in _LOOPBACK_HOSTS:
        raise EditionNotReady(f"{env_name} must use https:// off loopback (got http://{parsed.hostname}).")
    return cleaned


def _sanitize_header_value(raw: Optional[str], max_len: int = 128) -> Optional[str]:
    if not raw:
        return None
    cleaned = _HEADER_SAFE_RE.sub("", str(raw)).strip()[:max_len]
    return cleaned or None


def build_attribution_headers(
    ctx: AttributionContext,
    *,
    header_map: Optional[Mapping[str, str]] = None,
) -> Dict[str, str]:
    """Produce sanitized FinOps/DLP attribution headers and valid W3C ``traceparent``."""
    names = {
        "workspace_id": "X-Automatos-Workspace",
        "agent_id": "X-Automatos-Agent",
        "role": "X-Automatos-Role",
        "actor_id": "X-Automatos-Actor",
    }
    if header_map:
        for field, custom in header_map.items():
            if field in names and custom and not _HEADER_SAFE_RE.search(custom):
                names[field] = custom.strip()

    headers: Dict[str, str] = {}
    for field, header_name in names.items():
        val = _sanitize_header_value(getattr(ctx, field, None))
        if val is not None:
            headers[header_name] = val
    tp = _sanitize_header_value(ctx.traceparent, max_len=64)
    if tp and _TRACEPARENT_RE.match(tp):
        headers["traceparent"] = tp
    return headers


def validate_ai_gateway_lock(env: Mapping[str, Any]) -> ExternalAIGatewayConfig:
    """Validate ``ENTERPRISE_LLM_PROVIDER=ai_gateway`` startup settings (fail-closed)."""
    raw_url = _trimmed(env, "ENTERPRISE_AI_GATEWAY_URL")
    if not raw_url:
        raise EditionNotReady("ENTERPRISE_LLM_PROVIDER=ai_gateway requires ENTERPRISE_AI_GATEWAY_URL.")
    base_url = _validate_gateway_url(raw_url, "ENTERPRISE_AI_GATEWAY_URL")

    raw_mcp = _trimmed(env, "ENTERPRISE_AI_GATEWAY_MCP_URL")
    mcp_base_url = _validate_gateway_url(raw_mcp, "ENTERPRISE_AI_GATEWAY_MCP_URL") if raw_mcp else None

    auth_mode = (_trimmed(env, "ENTERPRISE_AI_GATEWAY_AUTH_MODE") or "managed_identity").lower()
    if auth_mode not in _VALID_AUTH_MODES:
        raise EditionNotReady(
            f"ENTERPRISE_AI_GATEWAY_AUTH_MODE must be one of {', '.join(sorted(_VALID_AUTH_MODES))}."
        )

    raw_models = _trimmed(env, "ENTERPRISE_ALLOWED_MODELS")
    allowed = tuple(dict.fromkeys(m.strip() for m in raw_models.split(",") if m.strip()))
    if not allowed:
        raise EditionNotReady("ENTERPRISE_LLM_PROVIDER=ai_gateway requires ENTERPRISE_ALLOWED_MODELS.")
    default_model = _trimmed(env, "ENTERPRISE_DEFAULT_MODEL")
    system_model = _trimmed(env, "ENTERPRISE_SYSTEM_MODEL") or default_model
    if default_model not in allowed or system_model not in allowed:
        raise EditionNotReady("ENTERPRISE_DEFAULT_MODEL and ENTERPRISE_SYSTEM_MODEL must be in ENTERPRISE_ALLOWED_MODELS.")

    return ExternalAIGatewayConfig(
        base_url=base_url,
        mcp_base_url=mcp_base_url,
        auth_mode=auth_mode,
        allowed_models=allowed,
        default_model=default_model,
        system_model=system_model,
    )
