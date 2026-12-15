"""Origin-bound human CLI session storage (PRD-309 Wave 4, D9).

Stores human sessions (Enterprise ``ams_`` tokens or Local operator profiles) in
``$XDG_CONFIG_HOME/automatos/session.json`` with ``0700`` parent directory and atomic ``0600``
permissions, optionally delegating the raw token to the OS keyring when ``keyring`` is installed.
"""
from __future__ import annotations

import json
import os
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

KEYRING_SERVICE = "automatos-cli-session"
ENV_SESSION_TOKEN = "AUTOMATOS_SESSION_TOKEN"


@dataclass(frozen=True)
class HumanSession:
    """One stored human CLI session bound to a single ``(scheme, host, port)`` origin."""

    profile: str
    url: str
    mode: str  # "oidc_broker" | "local_operator" | "local_paired"
    session_token: str = ""
    email: Optional[str] = None
    workspace_id: Optional[str] = None
    idle_expires_at: Optional[str] = None
    absolute_expires_at: Optional[str] = None
    allow_insecure_http: bool = False


@dataclass(frozen=True)
class ResolvedHumanConnection:
    """Resolved base API URL, human session token, and transport settings for REST commands."""

    base_url: str
    session_token: Optional[str]
    mode: str
    profile_name: Optional[str]
    timeout: float
    allow_insecure_http: bool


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
    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if scheme not in ("http", "https") or not host:
        raise ConfigError(f"Invalid URL '{url}': expected https://<host>.")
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


def _keyring_load(profile: str) -> Optional[str]:
    try:
        import keyring  # type: ignore[import-not-found]

        return keyring.get_password(KEYRING_SERVICE, profile)
    except Exception:  # noqa: BLE001 — optional dependency / headless Linux without secret service
        return None


def _keyring_save(profile: str, token: str) -> bool:
    try:
        import keyring  # type: ignore[import-not-found]

        if token:
            keyring.set_password(KEYRING_SERVICE, profile, token)
        else:
            keyring.delete_password(KEYRING_SERVICE, profile)
        return True
    except Exception:  # noqa: BLE001
        return False


def load_sessions(
    path: Optional[Path] = None,
    *,
    env: Optional[Mapping[str, str]] = None,
    use_keyring: bool = False,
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
    out: Dict[str, HumanSession] = {}
    for name, entry in (raw.get("sessions") or {}).items():
        if not isinstance(entry, dict):
            continue
        token = str(entry.get("session_token") or "")
        if not token and use_keyring and entry.get("token_in_keyring") is True:
            token = _keyring_load(str(name)) or ""
        out[str(name)] = HumanSession(
            profile=str(name),
            url=str(entry.get("url") or ""),
            mode=str(entry.get("mode") or "oidc_broker"),
            session_token=token,
            email=entry.get("email"),
            workspace_id=entry.get("workspace_id"),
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
    use_keyring: bool = False,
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
        stored_in_keyring = bool(use_keyring and s.session_token and _keyring_save(name, s.session_token))
        serialized[name] = {
            "url": s.url,
            "mode": s.mode,
            "session_token": "" if stored_in_keyring else s.session_token,
            "token_in_keyring": stored_in_keyring,
            "email": s.email,
            "workspace_id": s.workspace_id,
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


def resolve_human_connection(
    *,
    url_flag: Optional[str] = None,
    profile_flag: Optional[str] = None,
    timeout_flag: Optional[float] = None,
    allow_insecure_http_flag: bool = False,
    config_path: Optional[Path] = None,
    env: Optional[Mapping[str, str]] = None,
) -> ResolvedHumanConnection:
    """Resolve an authenticated human REST connection (strictly host-bound, never using ``ak_srv_``)."""
    environ = env if env is not None else os.environ
    explicit_url = (url_flag or "").strip() or (environ.get(ENV_URL) or "").strip() or None
    env_token = (environ.get(ENV_SESSION_TOKEN) or "").strip() or None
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
    allow_http = explicit_http or bool(stored and stored.allow_insecure_http)
    base_url = normalize_api_base_url(chosen_url, allow_insecure_http=allow_http)
    timeout = resolve_timeout(timeout_flag, environ)

    if env_token:
        if env_token.startswith("ak_srv_"):
            raise ConfigError("Server keys (ak_srv_) cannot be used for human credential/datasource routes. Run 'automatos auth login --user'.")
        return ResolvedHumanConnection(base_url, env_token, "oidc_broker", None, timeout, allow_http)

    if stored is None:
        raise ConfigError(
            f"No human user session stored for profile '{profile_name}'. "
            f"Run 'automatos auth login --user --url {base_url}'."
        )
    if stored.url and url_origin(base_url) != url_origin(stored.url):
        raise ConfigError(
            f"Refusing to send stored human session for '{profile_name}' ({stored.url}) to a different origin ({base_url})."
        )
    if stored.mode == "oidc_broker" and not stored.session_token:
        raise ConfigError(f"Human session for '{profile_name}' is empty. Run 'automatos auth login --user --url {base_url}'.")
    return ResolvedHumanConnection(
        base_url=base_url,
        session_token=stored.session_token or None,
        mode=stored.mode,
        profile_name=profile_name,
        timeout=timeout,
        allow_insecure_http=allow_http,
    )
