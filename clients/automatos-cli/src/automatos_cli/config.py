"""Host-bound profile configuration and credential safety (PRD-302 §5.3, D5)."""
from __future__ import annotations

import json
import math
import os
import re
import stat
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple
from urllib.parse import urlparse

from automatos_cli.errors import ConfigError

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover — Python 3.10 fallback
    import tomli as tomllib

ENV_URL = "AUTOMATOS_URL"
ENV_API_KEY = "AUTOMATOS_API_KEY"
ENV_PROFILE = "AUTOMATOS_PROFILE"
ENV_TIMEOUT = "AUTOMATOS_TIMEOUT"
ENV_OUTPUT = "AUTOMATOS_OUTPUT"
ENV_ALLOW_INSECURE_HTTP = "AUTOMATOS_ALLOW_INSECURE_HTTP"
ENV_ALLOW_INSECURE_CONFIG = "AUTOMATOS_ALLOW_INSECURE_CONFIG"
DEFAULT_PROFILE_NAME = "default"
DEFAULT_TIMEOUT_SECONDS = 30.0
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_PROFILE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


@dataclass(frozen=True)
class Profile:
    """One named connection profile in ``config.toml``."""

    name: str
    url: str
    api_key: str
    allow_insecure_http: bool = False


@dataclass
class ConfigFile:
    """Parsed contents of ``config.toml``."""

    default_profile: Optional[str] = None
    profiles: Dict[str, Profile] = field(default_factory=dict)


@dataclass(frozen=True)
class ResolvedConnection:
    """Resolved endpoint, key, and transport settings for one CLI invocation."""

    url: str
    api_key: str
    profile_name: Optional[str]
    timeout: float
    allow_insecure_http: bool


def default_config_path(env: Optional[Mapping[str, str]] = None) -> Path:
    """Return ``$XDG_CONFIG_HOME/automatos/config.toml`` (or ``%APPDATA%`` on Windows)."""
    environ = env if env is not None else os.environ
    if os.name == "nt":
        appdata = environ.get("APPDATA")
        base = Path(appdata) if appdata else Path.home() / "AppData" / "Roaming"
        return base / "automatos" / "config.toml"
    xdg = environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else Path.home() / ".config"
    return base / "automatos" / "config.toml"


def env_truthy(val: Optional[str]) -> bool:
    return (val or "").strip().lower() in ("1", "true", "yes", "on")


def _check_config_permissions(path: Path, env: Mapping[str, str]) -> None:
    if os.name == "nt" or env_truthy(env.get(ENV_ALLOW_INSECURE_CONFIG)):
        return
    mode = stat.S_IMODE(path.stat().st_mode)
    if mode & 0o077:
        raise ConfigError(
            f"Config file '{path}' has insecure permissions ({oct(mode)}). "
            f"Run: chmod 600 '{path}' (or set {ENV_ALLOW_INSECURE_CONFIG}=1)."
        )


def load_config(path: Optional[Path] = None, *, env: Optional[Mapping[str, str]] = None) -> ConfigFile:
    """Load ``config.toml``, enforcing POSIX 0600 permissions before reading secrets."""
    environ = env if env is not None else os.environ
    cfg_path = path or default_config_path(environ)
    if not cfg_path.exists():
        return ConfigFile()
    _check_config_permissions(cfg_path, environ)
    try:
        raw = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"Could not read config file '{cfg_path}': {exc}") from exc
    raw_default = raw.get("default_profile")
    default_name = raw_default if isinstance(raw_default, str) and raw_default else None
    profiles: Dict[str, Profile] = {}
    for name, entry in (raw.get("profiles") or {}).items():
        if not isinstance(entry, dict):
            continue
        profiles[str(name)] = Profile(
            name=str(name),
            url=str(entry.get("url") or ""),
            api_key=str(entry.get("api_key") or ""),
            allow_insecure_http=entry.get("allow_insecure_http") is True,
        )
    return ConfigFile(default_profile=default_name, profiles=profiles)


def _toml_str(value: str) -> str:
    return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")


def serialize_config(cfg: ConfigFile) -> str:
    """Render ``ConfigFile`` as clean, deterministic TOML with quoted profile keys."""
    lines: list[str] = []
    if cfg.default_profile:
        lines.extend([f"default_profile = {_toml_str(cfg.default_profile)}", ""])
    for name in sorted(cfg.profiles):
        prof = cfg.profiles[name]
        lines.append(f"[profiles.{_toml_str(name)}]")
        lines.append(f"url = {_toml_str(prof.url)}")
        lines.append(f"api_key = {_toml_str(prof.api_key)}")
        if prof.allow_insecure_http:
            lines.append("allow_insecure_http = true")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n" if lines else ""


def validate_profile_name(name: str) -> str:
    if not _PROFILE_NAME_RE.fullmatch(name):
        raise ConfigError(
            f"Invalid profile name '{name}'. Use letters, digits, '.', '_', or '-' (max 64 chars)."
        )
    return name


def validate_api_key(api_key: str) -> str:
    """Ensure a server key is non-empty printable ASCII without whitespace or control chars."""
    if not api_key:
        raise ConfigError("Server key cannot be empty.")
    if any(ord(ch) < 0x21 or ord(ch) > 0x7E for ch in api_key):
        raise ConfigError(
            "Invalid API key: must contain only printable ASCII characters with no spaces or line breaks."
        )
    return api_key


def save_config(cfg: ConfigFile, path: Optional[Path] = None, *, env: Optional[Mapping[str, str]] = None) -> Path:
    """Atomically write ``config.toml`` with 0700 parent dir and exclusive 0600 temp file."""
    environ = env if env is not None else os.environ
    cfg_path = path or default_config_path(environ)
    cfg_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if os.name != "nt":
        os.chmod(cfg_path.parent, 0o700)
    content = serialize_config(cfg)
    fd, tmp_name = tempfile.mkstemp(prefix=".config.", suffix=".tmp", dir=str(cfg_path.parent))
    tmp_path = Path(tmp_name)
    try:
        if os.name != "nt":
            os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, cfg_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return cfg_path


def _parse_validated_url(url: str) -> Tuple[str, str, int, str]:
    cleaned = url.strip()
    try:
        parsed = urlparse(cleaned)
    except ValueError as exc:
        raise ConfigError(f"Invalid URL '{url}': {exc}") from exc
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if not scheme or not host:
        raise ConfigError(f"Invalid URL '{url}': expected http(s)://<host>.")
    if parsed.username is not None or parsed.password is not None:
        raise ConfigError("URL must not contain embedded userinfo credentials.")
    if parsed.query or parsed.fragment:
        raise ConfigError("Automatos URL must not include a query string or fragment.")
    try:
        explicit_port = parsed.port
    except ValueError as exc:
        raise ConfigError(f"Invalid port in URL '{url}': {exc}") from exc
    if explicit_port is not None and explicit_port <= 0:
        raise ConfigError(f"Invalid port {explicit_port} in URL '{url}'.")
    default_port = 443 if scheme == "https" else 80
    return scheme, host, explicit_port if explicit_port is not None else default_port, cleaned.rstrip("/")


def url_origin(url: str) -> Tuple[str, str, int]:
    """Return canonical ``(scheme, host, port)`` for host-bound key comparison."""
    scheme, host, port, _cleaned = _parse_validated_url(url)
    return scheme, host, port


def normalize_mcp_url(url: str, *, allow_insecure_http: bool = False) -> str:
    """Normalize an API base URL or full MCP URL and enforce HTTPS outside localhost."""
    scheme, host, _port, cleaned = _parse_validated_url(url)
    if scheme not in ("http", "https"):
        raise ConfigError(f"Unsupported URL scheme '{scheme}': expected https:// or http://.")
    if scheme == "http" and host not in LOCAL_HOSTS and not allow_insecure_http:
        raise ConfigError(
            f"Refusing non-HTTPS URL '{cleaned}'. Use https://, or pass --allow-insecure-http for dev hosts."
        )
    return cleaned if cleaned.endswith("/api/v1/mcp") else f"{cleaned}/api/v1/mcp"


def resolve_timeout(
    timeout_flag: Optional[float],
    env: Optional[Mapping[str, str]] = None,
    default_timeout: float = DEFAULT_TIMEOUT_SECONDS,
    *,
    min_env_timeout: Optional[float] = None,
) -> float:
    environ = env if env is not None else os.environ
    if timeout_flag is not None:
        val = float(timeout_flag)
    elif environ.get(ENV_TIMEOUT):
        try:
            val = float(environ[ENV_TIMEOUT])
        except ValueError as exc:
            raise ConfigError(f"Invalid {ENV_TIMEOUT}: '{environ[ENV_TIMEOUT]}'") from exc
    else:
        val = default_timeout
    if not (math.isfinite(val) and val > 0):
        raise ConfigError("Timeout must be a finite positive number of seconds.")
    if timeout_flag is None and min_env_timeout is not None:
        val = max(val, min_env_timeout)
    return val


def _human_session_names(env: Mapping[str, str], config_path: Optional[Path] = None) -> list[str]:
    """Return sorted profile names stored in the human session store (best-effort, never leaks tokens)."""
    try:
        from automatos_cli.session import default_session_path, load_sessions

        sess_path = default_session_path(config_path=config_path, env=env)
        return sorted(load_sessions(sess_path, env=env).keys())
    except (ConfigError, OSError, ValueError, TypeError, AttributeError):
        return []


def _pick_profile(
    cfg: ConfigFile,
    profile_flag: Optional[str],
    env: Mapping[str, str],
    config_path: Optional[Path] = None,
) -> Optional[Profile]:
    explicit = profile_flag or env.get(ENV_PROFILE)
    if explicit:
        if explicit not in cfg.profiles:
            if explicit in _human_session_names(env, config_path):
                raise ConfigError(
                    f"Profile '{explicit}' is signed in as a human user session (used for credentials, datasources, "
                    f"and alerts), not a server-key MCP profile. Run 'automatos auth login --profile {explicit} "
                    f"--url <URL>' with a server key to use MCP commands."
                )
            raise ConfigError(f"Profile '{explicit}' not found. Run 'automatos profile list' to inspect profiles.")
        return cfg.profiles[explicit]
    if not cfg.default_profile:
        return None
    return cfg.profiles.get(cfg.default_profile)


def _profile_matches_origin(prof: Optional[Profile], chosen_url: str) -> bool:
    if not (prof and prof.url):
        return False
    return url_origin(chosen_url) == url_origin(prof.url)


def _safe_profile_origin_match(prof: Optional[Profile], chosen_url: str) -> bool:
    try:
        return _profile_matches_origin(prof, chosen_url)
    except ConfigError:
        return False


def _resolve_key_and_origin(
    env_key: Optional[str], prof: Optional[Profile], chosen_url: str, already_allows_http: bool,
) -> Tuple[str, bool]:
    if env_key:
        origin_matches = (
            False
            if already_allows_http or not (prof and prof.allow_insecure_http)
            else _safe_profile_origin_match(prof, chosen_url)
        )
        return validate_api_key(env_key), origin_matches
    if prof and prof.api_key:
        if not _safe_profile_origin_match(prof, chosen_url):
            raise ConfigError(
                f"Refusing to send stored key for profile '{prof.name}' ({prof.url or '<unset>'}) "
                f"to a different origin ({chosen_url}). Provide {ENV_API_KEY} explicitly or use a matching profile."
            )
        return validate_api_key(prof.api_key), True
    raise ConfigError(f"No API key configured. Run 'automatos auth login --url <url>' or set {ENV_API_KEY}.")


def resolve_connection(
    *,
    url_flag: Optional[str] = None,
    profile_flag: Optional[str] = None,
    timeout_flag: Optional[float] = None,
    allow_insecure_http_flag: bool = False,
    default_timeout: float = DEFAULT_TIMEOUT_SECONDS,
    min_env_timeout: Optional[float] = None,
    config_path: Optional[Path] = None,
    env: Optional[Mapping[str, str]] = None,
) -> ResolvedConnection:
    """Resolve URL, key, and timeout with strict precedence (flags > env > profile > default)
    and fail-closed host-bound credential checking."""
    environ = env if env is not None else os.environ
    explicit_url = (url_flag or "").strip() or (environ.get(ENV_URL) or "").strip() or None
    env_key = (environ.get(ENV_API_KEY) or "").strip() or None
    explicit_profile = profile_flag or environ.get(ENV_PROFILE)
    # Pure flag/env auth (both URL and key supplied, no profile selected) does not touch config.toml.
    if explicit_url and env_key and not explicit_profile:
        cfg, prof = ConfigFile(), None
    else:
        cfg = load_config(config_path, env=environ)
        prof = _pick_profile(cfg, profile_flag, environ, config_path=config_path)

    chosen_url = explicit_url or (prof.url if prof else "")
    if not chosen_url:
        if cfg.profiles and not cfg.default_profile:
            raise ConfigError(
                "No default profile is active. Pass --profile <name> or run 'automatos profile use <name>'."
            )
        human_profiles = _human_session_names(environ, config_path)
        if human_profiles:
            shown = ", ".join(f"'{p}'" for p in human_profiles[:5])
            if len(human_profiles) > 5:
                shown = f"{shown} (+{len(human_profiles) - 5} more)"
            raise ConfigError(
                f"No server-key MCP profile is configured (human session(s) found for {shown}, which are for "
                f"credentials, datasources, and alerts). Run 'automatos auth login --url <url>' with a server key "
                f"or set {ENV_URL} and {ENV_API_KEY}."
            )
        raise ConfigError(f"No Automatos URL configured. Run 'automatos auth login --url <url>' or set {ENV_URL}.")

    explicit_allow_http = allow_insecure_http_flag or env_truthy(environ.get(ENV_ALLOW_INSECURE_HTTP))
    api_key, origin_matches = _resolve_key_and_origin(env_key, prof, chosen_url, explicit_allow_http)
    allow_http = explicit_allow_http or bool(origin_matches and prof and prof.allow_insecure_http)
    mcp_url = normalize_mcp_url(chosen_url, allow_insecure_http=allow_http)
    timeout = resolve_timeout(timeout_flag, environ, default_timeout, min_env_timeout=min_env_timeout)
    return ResolvedConnection(
        url=mcp_url,
        api_key=api_key,
        profile_name=prof.name if prof and not env_key else None,
        timeout=timeout,
        allow_insecure_http=allow_http,
    )


def mask_key(api_key: str) -> str:
    """Return a safe display prefix without exposing full short keys."""
    if len(api_key) < 18:
        return "***"
    return f"{api_key[:8]}...{api_key[-4:]}"


def redact_secret(text: str, secret: Optional[str]) -> str:
    """Scrub raw and escaped repr forms of ``secret`` from logs, errors, or tracebacks."""
    if not secret:
        return text
    variants = (
        secret,
        repr(secret)[1:-1],
        repr(secret.encode("utf-8", errors="replace"))[2:-1],
    )
    out = text
    for variant in variants:
        if variant:
            out = out.replace(variant, "[REDACTED]")
    return out


__all__ = [
    "ConfigFile",
    "DEFAULT_PROFILE_NAME",
    "DEFAULT_TIMEOUT_SECONDS",
    "ENV_ALLOW_INSECURE_CONFIG",
    "ENV_ALLOW_INSECURE_HTTP",
    "ENV_API_KEY",
    "ENV_OUTPUT",
    "ENV_PROFILE",
    "ENV_TIMEOUT",
    "ENV_URL",
    "Profile",
    "ResolvedConnection",
    "default_config_path",
    "env_truthy",
    "load_config",
    "mask_key",
    "normalize_mcp_url",
    "redact_secret",
    "resolve_connection",
    "resolve_timeout",
    "save_config",
    "serialize_config",
    "url_origin",
    "validate_api_key",
    "validate_profile_name",
]
