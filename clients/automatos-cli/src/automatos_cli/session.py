"""Origin-bound human CLI session storage (PRD-309 Wave 4, D9).

Stores human sessions (Enterprise ``ams_`` tokens or Local operator profiles) in
``$XDG_CONFIG_HOME/automatos/session.json`` with ``0700`` parent directory and atomic ``0600``
permissions, optionally delegating the raw token to the OS keyring when ``keyring`` is installed.
"""
from __future__ import annotations

import json
import os
import re
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional
from urllib.parse import urlparse

from automatos_cli.config import (
    DEFAULT_PROFILE_NAME,
    ENV_ALLOW_INSECURE_CONFIG,
    ENV_ALLOW_INSECURE_HTTP,
    ENV_PROFILE,
    ENV_URL,
    LOCAL_HOSTS,
    default_config_path,
    env_truthy,
    load_config,
    resolve_timeout,
    url_origin,
    validate_profile_name,
)
from automatos_cli.errors import ConfigError

ENV_SESSION_TOKEN = "AUTOMATOS_SESSION_TOKEN"
ENV_WORKSPACE_ID = "AUTOMATOS_WORKSPACE_ID"
_TOKEN_RE = re.compile(r"^[\x21-\x7E]{1,4096}$")
_WS_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


def validate_workspace_id(workspace_id: Optional[str]) -> Optional[str]:
    cleaned = (workspace_id or "").strip()
    if not cleaned:
        return None
    if not _WS_ID_RE.fullmatch(cleaned):
        raise ConfigError(f"Invalid workspace ID '{workspace_id}'.")
    return cleaned


def validate_session_token(token: str) -> str:
    """Validate a human session bearer token (printable ASCII, no whitespace/control chars, never ak_srv_)."""
    cleaned = (token or "").strip()
    if not cleaned or not _TOKEN_RE.fullmatch(cleaned):
        raise ConfigError("Session token must be non-empty printable ASCII without spaces or control characters.")
    if cleaned.startswith("ak_srv_"):
        raise ConfigError(
            "Server keys (ak_srv_) cannot be used for human credential/datasource routes. "
            "Run 'automatos auth login --user'."
        )
    return cleaned


@dataclass(frozen=True)
class HumanSession:
    """One stored human CLI session bound to a single ``(scheme, host, port)`` origin."""

    profile: str
    url: str
    mode: str  # "oidc_broker" | "local_operator" | "local_paired"
    session_token: str = ""
    email: Optional[str] = None
    workspace_id: Optional[str] = None
    device_id: Optional[str] = None
    idle_expires_at: Optional[str] = None
    absolute_expires_at: Optional[str] = None
    allow_insecure_http: bool = False


@dataclass(frozen=True)
class ResolvedHumanConnection:
    """Resolved base API URL, human session token, workspace binding, and transport settings for REST commands."""

    base_url: str
    session_token: Optional[str]
    mode: str
    profile_name: Optional[str]
    timeout: float
    allow_insecure_http: bool
    workspace_id: Optional[str] = None


def default_session_path(
    config_path: Optional[Path] = None,
    env: Optional[Mapping[str, str]] = None,
) -> Path:
    """Return ``session.json`` beside ``config.toml``."""
    cfg_path = config_path or default_config_path(env)
    return cfg_path.parent / "session.json"


def normalize_api_base_url(url: str, *, allow_insecure_http: bool = False) -> str:
    """Normalize an Automatos server URL to its root origin/base without trailing ``/api/v1/mcp``."""
    cleaned = (url or "").strip().rstrip("/")
    try:
        parsed = urlparse(cleaned)
    except ValueError as exc:
        raise ConfigError(f"Invalid URL '{url}': {exc}") from exc
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if scheme not in ("http", "https") or not host:
        raise ConfigError(f"Invalid URL '{url}': expected https://<host>.")
    try:
        _ = parsed.port
    except ValueError as exc:
        raise ConfigError(f"Invalid port in URL '{url}': {exc}") from exc
    if parsed.username is not None or parsed.password is not None:
        raise ConfigError("URL must not contain embedded userinfo credentials.")
    if parsed.query or parsed.fragment:
        raise ConfigError("Automatos URL must not include a query string or fragment.")
    if scheme == "http" and host not in LOCAL_HOSTS and not allow_insecure_http:
        raise ConfigError(
            f"Refusing non-HTTPS URL '{cleaned}'. Use https://, or pass --allow-insecure-http for dev hosts."
        )
    if cleaned.endswith("/api/v1/mcp"):
        cleaned = cleaned[: -len("/api/v1/mcp")]
    return cleaned.rstrip("/")


def _check_session_permissions(path: Path, env: Mapping[str, str]) -> None:
    if os.name == "nt" or env_truthy(env.get(ENV_ALLOW_INSECURE_CONFIG)):
        return
    mode = stat.S_IMODE(path.stat().st_mode)
    if mode & 0o077:
        raise ConfigError(
            f"Session file '{path}' has insecure permissions ({oct(mode)}). "
            f"Run: chmod 600 '{path}' (or set {ENV_ALLOW_INSECURE_CONFIG}=1)."
        )


def load_sessions(
    path: Optional[Path] = None,
    *,
    env: Optional[Mapping[str, str]] = None,
) -> Dict[str, HumanSession]:
    """Load stored human sessions from ``session.json`` (enforcing POSIX ``0600``)."""
    environ = env if env is not None else os.environ
    sess_path = path or default_session_path(env=environ)
    if not sess_path.exists():
        return {}
    _check_session_permissions(sess_path, environ)
    try:
        raw = json.loads(sess_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"Could not read session file '{sess_path}': {exc}") from exc
    if not isinstance(raw, dict):
        return {}
    raw_sessions = raw.get("sessions")
    if not isinstance(raw_sessions, dict):
        return {}
    out: Dict[str, HumanSession] = {}
    for name, entry in raw_sessions.items():
        if not isinstance(entry, dict):
            continue
        out[str(name)] = HumanSession(
            profile=str(name),
            url=str(entry.get("url") or ""),
            mode=str(entry.get("mode") or "oidc_broker"),
            session_token=str(entry.get("session_token") or ""),
            email=entry.get("email"),
            workspace_id=entry.get("workspace_id"),
            device_id=entry["device_id"] if isinstance(entry.get("device_id"), str) else None,
            idle_expires_at=entry.get("idle_expires_at"),
            absolute_expires_at=entry.get("absolute_expires_at"),
            allow_insecure_http=entry.get("allow_insecure_http") is True,
        )
    return out


def save_sessions(
    sessions_map: Mapping[str, HumanSession],
    path: Optional[Path] = None,
    *,
    env: Optional[Mapping[str, str]] = None,
) -> Path:
    """Atomically persist ``session.json`` with ``0700`` parent dir and ``0600`` mode."""
    environ = env if env is not None else os.environ
    sess_path = path or default_session_path(env=environ)
    sess_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if os.name != "nt":
        os.chmod(sess_path.parent, 0o700)
    serialized: Dict[str, Any] = {}
    for name in sorted(sessions_map):
        s = sessions_map[name]
        serialized[name] = {
            "url": s.url,
            "mode": s.mode,
            "session_token": s.session_token,
            "email": s.email,
            "workspace_id": s.workspace_id,
            "device_id": s.device_id,
            "idle_expires_at": s.idle_expires_at,
            "absolute_expires_at": s.absolute_expires_at,
            "allow_insecure_http": s.allow_insecure_http,
        }
    content = json.dumps({"sessions": serialized}, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".session.", suffix=".tmp", dir=str(sess_path.parent))
    tmp_path = Path(tmp_name)
    try:
        if os.name != "nt":
            os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, sess_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return sess_path


def _stored_allows_insecure_http(stored: Optional[HumanSession], chosen_url: str) -> bool:
    if not (stored and stored.allow_insecure_http and stored.url):
        return False
    try:
        return url_origin(chosen_url) == url_origin(stored.url)
    except (ConfigError, ValueError):
        return False


def _resolve_stored_human_connection(
    stored: Optional[HumanSession],
    *,
    base_url: str,
    profile_name: str,
    timeout: float,
    allow_http: bool,
    explicit_ws: Optional[str],
) -> ResolvedHumanConnection:
    if stored is None:
        raise ConfigError(
            f"No human user session stored for profile '{profile_name}'. "
            f"Run 'automatos auth login --user --url {base_url}'."
        )
    if stored.url and url_origin(base_url) != url_origin(stored.url):
        raise ConfigError(
            f"Refusing to send stored human session for '{profile_name}' ({stored.url}) to a different origin ({base_url})."
        )
    if stored.mode in ("oidc_broker", "local_paired") and not stored.session_token:
        raise ConfigError(f"Human session for '{profile_name}' is empty. Run 'automatos auth login --user --url {base_url}'.")
    if stored.session_token:
        validate_session_token(stored.session_token)
    ws_id = explicit_ws or validate_workspace_id(stored.workspace_id)
    return ResolvedHumanConnection(
        base_url=base_url,
        session_token=stored.session_token or None,
        mode=stored.mode,
        profile_name=profile_name,
        timeout=timeout,
        allow_insecure_http=allow_http,
        workspace_id=ws_id,
    )


def resolve_human_connection(
    *,
    url_flag: Optional[str] = None,
    profile_flag: Optional[str] = None,
    timeout_flag: Optional[float] = None,
    allow_insecure_http_flag: bool = False,
    config_path: Optional[Path] = None,
    env: Optional[Mapping[str, str]] = None,
    workspace_flag: Optional[str] = None,
) -> ResolvedHumanConnection:
    """Resolve an authenticated human REST connection (strictly host-bound, never using ``ak_srv_``)."""
    environ = env if env is not None else os.environ
    explicit_url = (url_flag or "").strip() or (environ.get(ENV_URL) or "").strip() or None
    raw_env_token = environ.get(ENV_SESSION_TOKEN)
    env_token = validate_session_token(raw_env_token) if (raw_env_token or "").strip() else None
    cfg = load_config(config_path, env=environ)
    profile_name = validate_profile_name(
        profile_flag or environ.get(ENV_PROFILE) or cfg.default_profile or DEFAULT_PROFILE_NAME
    )
    sess_path = default_session_path(config_path, environ)
    stored = load_sessions(sess_path, env=environ).get(profile_name)

    chosen_url = explicit_url or (stored.url if stored else "") or (
        cfg.profiles[profile_name].url if profile_name in cfg.profiles else ""
    )
    if not chosen_url:
        raise ConfigError(
            "No Automatos URL configured. Run 'automatos auth login --user --url <url>' first."
        )
    explicit_http = allow_insecure_http_flag or env_truthy(environ.get(ENV_ALLOW_INSECURE_HTTP))
    allow_http = explicit_http or _stored_allows_insecure_http(stored, chosen_url)
    base_url = normalize_api_base_url(chosen_url, allow_insecure_http=allow_http)
    timeout = resolve_timeout(timeout_flag, environ)
    explicit_ws = validate_workspace_id(workspace_flag or environ.get(ENV_WORKSPACE_ID))

    if env_token:
        ws_id = explicit_ws or (
            validate_workspace_id(stored.workspace_id)
            if stored and stored.url and _stored_allows_same_origin(stored.url, base_url)
            else None
        )
        return ResolvedHumanConnection(base_url, env_token, "oidc_broker", None, timeout, allow_http, workspace_id=ws_id)

    return _resolve_stored_human_connection(
        stored,
        base_url=base_url,
        profile_name=profile_name,
        timeout=timeout,
        allow_http=allow_http,
        explicit_ws=explicit_ws,
    )


def _stored_allows_same_origin(stored_url: str, base_url: str) -> bool:
    try:
        return url_origin(stored_url) == url_origin(base_url)
    except (ConfigError, ValueError):
        return False
