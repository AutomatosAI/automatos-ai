"""Typed configuration for the standalone outbound-only Cluster Agent."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Mapping, Optional
from urllib.parse import urlparse

from agent import __version__

RESERVED_IDENTITY_SECRET = "automatos-agent-identity"
HELM_RELEASE_SECRET_PREFIX = "sh.helm.release."

DEFAULT_AGENT_NAMESPACE = "automatos-agent"
DEFAULT_ROLLOUT_TIMEOUT_SECONDS = 180
DEFAULT_POLL_INTERVAL_SECONDS = 5.0
DEFAULT_REPLAY_CACHE_TTL_SECONDS = 360
MIN_REPLAY_CACHE_TTL_SECONDS = 300
DEFAULT_HTTP_TIMEOUT_SECONDS = 30.0
MIN_ROLLOUT_TIMEOUT_SECONDS = 5
MAX_ROLLOUT_TIMEOUT_SECONDS = 1800
MIN_POLL_INTERVAL_SECONDS = 0.5
MAX_POLL_INTERVAL_SECONDS = 300.0


def is_forbidden_secret_name(name: str) -> bool:
    """Return True if a secret name is reserved, wildcarded, or forbidden for writes."""
    cleaned = name.strip()
    if not cleaned or "*" in cleaned or "?" in cleaned:
        return True
    if cleaned == RESERVED_IDENTITY_SECRET:
        return True
    return cleaned.startswith(HELM_RELEASE_SECRET_PREFIX)


def _parse_bool(raw: Optional[str], default: bool = False) -> bool:
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_str_tuple(raw: Optional[str]) -> tuple[str, ...]:
    if raw is None or not raw.strip():
        return ()
    text = raw.strip()
    if text.startswith("["):
        parsed = json.loads(text)
        if not isinstance(parsed, list):
            raise ValueError("Expected JSON list of strings")
        items = [str(item).strip() for item in parsed if str(item).strip()]
    else:
        items = [part.strip() for part in text.split(",") if part.strip()]
    return tuple(dict.fromkeys(items))


def _validate_control_plane_url(url: str, allow_insecure_http: bool) -> str:
    cleaned = url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if not parsed.netloc:
        raise ValueError("AUTOMATOS_CONTROL_PLANE_URL must include a host")
    if parsed.scheme == "https":
        return cleaned
    if parsed.scheme == "http" and allow_insecure_http:
        return cleaned
    raise ValueError(
        "AUTOMATOS_CONTROL_PLANE_URL must use https:// "
        "(set AUTOMATOS_ALLOW_INSECURE_HTTP=true only for local dev)"
    )


def _validate_secret_allowlist(names: tuple[str, ...]) -> None:
    for secret_name in names:
        if is_forbidden_secret_name(secret_name):
            raise ValueError(
                f"Forbidden secret name in AUTOMATOS_MANAGED_SECRET_NAMES: {secret_name!r}"
            )


def _validate_numeric_bounds(
    rollout_timeout: int,
    poll_interval: float,
    replay_ttl: int,
) -> None:
    if not (MIN_ROLLOUT_TIMEOUT_SECONDS <= rollout_timeout <= MAX_ROLLOUT_TIMEOUT_SECONDS):
        raise ValueError(
            f"rollout_timeout_seconds must be between {MIN_ROLLOUT_TIMEOUT_SECONDS} "
            f"and {MAX_ROLLOUT_TIMEOUT_SECONDS}"
        )
    if not (MIN_POLL_INTERVAL_SECONDS <= poll_interval <= MAX_POLL_INTERVAL_SECONDS):
        raise ValueError(
            f"poll_interval_seconds must be between {MIN_POLL_INTERVAL_SECONDS} "
            f"and {MAX_POLL_INTERVAL_SECONDS}"
        )
    if replay_ttl < MIN_REPLAY_CACHE_TTL_SECONDS:
        raise ValueError(
            f"replay_cache_ttl_seconds must be >= {MIN_REPLAY_CACHE_TTL_SECONDS}"
        )


@dataclass(frozen=True)
class AgentConfig:
    """Validated runtime settings for the outbound-only Cluster Agent."""

    control_plane_url: str
    cluster_slug: str
    allowed_namespaces: tuple[str, ...]
    managed_secret_names: tuple[str, ...]
    bootstrap_token: Optional[str] = None
    agent_namespace: str = DEFAULT_AGENT_NAMESPACE
    identity_secret_name: str = RESERVED_IDENTITY_SECRET
    sandbox_namespace: Optional[str] = None
    rollout_timeout_seconds: int = DEFAULT_ROLLOUT_TIMEOUT_SECONDS
    poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS
    replay_cache_ttl_seconds: int = DEFAULT_REPLAY_CACHE_TTL_SECONDS
    http_timeout_seconds: float = DEFAULT_HTTP_TIMEOUT_SECONDS
    ca_bundle_path: Optional[str] = None
    control_plane_public_key_ed25519: Optional[str] = None
    control_plane_hmac_key: Optional[str] = None
    agent_version: str = __version__
    allow_insecure_http: bool = False

    def __post_init__(self) -> None:
        normalized_url = _validate_control_plane_url(
            self.control_plane_url, self.allow_insecure_http
        )
        object.__setattr__(self, "control_plane_url", normalized_url)
        if not self.cluster_slug.strip():
            raise ValueError("cluster_slug must not be empty")
        _validate_secret_allowlist(self.managed_secret_names)
        _validate_numeric_bounds(
            self.rollout_timeout_seconds,
            self.poll_interval_seconds,
            self.replay_cache_ttl_seconds,
        )
        if self.sandbox_namespace and self.sandbox_namespace in self.allowed_namespaces:
            raise ValueError(
                "sandbox_namespace must be isolated from allowed_namespaces"
            )


def load_config(env: Optional[Mapping[str, str]] = None) -> AgentConfig:
    """Load and validate AgentConfig from environment variables."""
    source = os.environ if env is None else env
    allow_insecure = _parse_bool(source.get("AUTOMATOS_ALLOW_INSECURE_HTTP"), False)
    control_plane_url = source.get("AUTOMATOS_CONTROL_PLANE_URL", "")
    cluster_slug = source.get("AUTOMATOS_CLUSTER_SLUG", "").strip()
    sandbox_raw = source.get("AUTOMATOS_SANDBOX_NAMESPACE", "").strip() or None
    return AgentConfig(
        control_plane_url=control_plane_url,
        cluster_slug=cluster_slug,
        bootstrap_token=source.get("AUTOMATOS_BOOTSTRAP_TOKEN") or None,
        agent_namespace=source.get("AUTOMATOS_AGENT_NAMESPACE", DEFAULT_AGENT_NAMESPACE).strip(),
        allowed_namespaces=_parse_str_tuple(source.get("AUTOMATOS_ALLOWED_NAMESPACES")),
        managed_secret_names=_parse_str_tuple(source.get("AUTOMATOS_MANAGED_SECRET_NAMES")),
        sandbox_namespace=sandbox_raw,
        rollout_timeout_seconds=int(
            source.get("AUTOMATOS_ROLLOUT_TIMEOUT_SECONDS", str(DEFAULT_ROLLOUT_TIMEOUT_SECONDS))
        ),
        poll_interval_seconds=float(
            source.get("AUTOMATOS_POLL_INTERVAL_SECONDS", str(DEFAULT_POLL_INTERVAL_SECONDS))
        ),
        replay_cache_ttl_seconds=int(
            source.get("AUTOMATOS_REPLAY_CACHE_TTL_SECONDS", str(DEFAULT_REPLAY_CACHE_TTL_SECONDS))
        ),
        http_timeout_seconds=float(
            source.get("AUTOMATOS_HTTP_TIMEOUT_SECONDS", str(DEFAULT_HTTP_TIMEOUT_SECONDS))
        ),
        ca_bundle_path=source.get("AUTOMATOS_CA_BUNDLE_PATH") or None,
        control_plane_public_key_ed25519=(
            source.get("AUTOMATOS_CONTROL_PLANE_PUBLIC_KEY_ED25519") or None
        ),
        control_plane_hmac_key=source.get("AUTOMATOS_CONTROL_PLANE_HMAC_KEY") or None,
        agent_version=source.get("AUTOMATOS_AGENT_VERSION", __version__).strip(),
        allow_insecure_http=allow_insecure,
    )
