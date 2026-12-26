"""Caps and idle teardown for workspace sessions (``mount_workspace=True``).

A workspace session is one long-lived container per workspace. Without a cap a
busy install would start one per workspace and keep each until its TTL. The
runner therefore:

- refuses a new workspace session once ``SANDBOX_MAX_WORKSPACE_SESSIONS`` are live
  (HTTP 429; re-creating a session that is already live does not count);
- destroys a workspace session nobody has used for ``SANDBOX_WORKSPACE_IDLE_SECONDS``,
  checked every ``SANDBOX_REAPER_INTERVAL_SECONDS``.

The count lives in this process. Sessions created before a runner restart are not
counted or reaped; they end at their TTL (the container's ``sleep <ttl>`` or the
pod's ``activeDeadlineSeconds``). PRD-296 task sessions are left to the
orchestrator's own manager and reaper.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional
from urllib.parse import urlparse

logger = logging.getLogger("sandbox-runner.limits")

_SAFE_ENV_NAME_RE = re.compile(r"^[A-Z_][A-Z0-9_]{0,63}$")
_MIRROR_FORBIDDEN_CHARS_RE = re.compile(r"[\x00-\x20\x7f,|;]")
OPERATOR_MIRROR_ENV_NAMES = frozenset({
    "AUTOMATOS_PACKAGE_MIRROR_URL",
    "PIP_INDEX_URL",
    "PIP_EXTRA_INDEX_URL",
    "UV_DEFAULT_INDEX",
    "UV_INDEX_URL",
    "NPM_CONFIG_REGISTRY",
    "YARN_NPM_REGISTRY_SERVER",
    "GOPROXY",
})
SIGNING_AND_REGISTRY_FORBIDDEN_ENV_NAMES = frozenset({
    "COSIGN_PASSWORD",
    "COSIGN_PRIVATE_KEY",
    "COSIGN_KEY",
    "COSIGN_YES",
    "DOCKER_AUTH_CONFIG",
    "DOCKER_CONFIG",
    "DOCKER_HOST",
    "BUILDKIT_HOST",
    "REGISTRY_PASSWORD",
    "REGISTRY_TOKEN",
    "REGISTRY_USERNAME",
    "SIGNING_KEY",
    "GPG_PRIVATE_KEY",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
})
FORBIDDEN_ENV_PREFIXES = (
    "COSIGN_",
    "NOTARY_",
    "SIGSTORE_",
    "SIGNING_",
    "GPG_PRIVATE_",
    "DOCKER_AUTH",
    "REGISTRY_PASS",
    "REGISTRY_TOKEN",
    "REGISTRY_SECRET",
    "AWS_SECRET_",
)
FORBIDDEN_ENV_NAMES = frozenset({
    "PATH",
    "HOME",
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
    "LD_AUDIT",
    "GCONV_PATH",
    "PYTHONPATH",
    "PYTHONSTARTUP",
    "PYTHONHOME",
    "NODE_OPTIONS",
    "NODE_TLS_REJECT_UNAUTHORIZED",
    "BASH_ENV",
    "ENV",
    "ZDOTDIR",
    "PROMPT_COMMAND",
    "SHELLOPTS",
    "IFS",
    "GIT_SSH_COMMAND",
    "GIT_EXEC_PATH",
    "GIT_CONFIG_PARAMETERS",
    "GIT_CONFIG_COUNT",
    "GIT_CONFIG_GLOBAL",
    "GIT_CONFIG_SYSTEM",
    "GIT_EXTERNAL_DIFF",
    "GIT_ASKPASS",
    "GIT_PROXY_COMMAND",
    "GIT_TEMPLATE_DIR",
    "GIT_SSL_NO_VERIFY",
    "GIT_SSL_CAINFO",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
}) | OPERATOR_MIRROR_ENV_NAMES | SIGNING_AND_REGISTRY_FORBIDDEN_ENV_NAMES


def is_forbidden_env_name(name: str) -> bool:
    """Return True if ``name`` is invalid or forbidden (runtime hijack, proxy, mirror, signing, or registry cred)."""
    if not _SAFE_ENV_NAME_RE.match(name):
        return True
    if name in FORBIDDEN_ENV_NAMES:
        return True
    return any(name.startswith(prefix) for prefix in FORBIDDEN_ENV_PREFIXES)


def validate_mirror_url(raw: str) -> str:
    """Validate an operator-configured package mirror URL (no SSRF/metadata/GOPROXY bypass)."""
    cleaned = str(raw or "").strip().rstrip("/")
    if not cleaned or _MIRROR_FORBIDDEN_CHARS_RE.search(cleaned):
        raise ValueError("package_mirror_url contains forbidden characters or whitespace.")
    try:
        parsed = urlparse(cleaned)
    except ValueError as exc:
        raise ValueError("package_mirror_url must be a valid http(s):// URL with a hostname.") from exc
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("package_mirror_url must be a valid http(s):// URL with a hostname.")
    if parsed.username or parsed.password or parsed.fragment:
        raise ValueError("package_mirror_url must not contain credentials or URL fragments.")
    host = parsed.hostname.strip().lower()
    if host in ("metadata.google.internal", "169.254.169.254"):
        raise ValueError("package_mirror_url must not target cloud metadata endpoints.")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if ip is not None and (ip.is_link_local or ip.is_unspecified or ip.is_multicast):
        raise ValueError("package_mirror_url must not target link-local, unspecified, or multicast IPs.")
    return cleaned


def collect_safe_env(raw_env: Any, *, mirror_url: Optional[str] = None) -> Dict[str, str]:
    """Validate caller env vars and overlay operator package mirror vars AFTER user env."""
    merged: Dict[str, str] = {}
    if isinstance(raw_env, Mapping):
        for k, v in raw_env.items():
            name = str(k or "").strip()
            if is_forbidden_env_name(name):
                raise ValueError(f"Sandbox env variable '{name}' is forbidden.")
            val = str(v)
            if "\x00" in val or any(ord(ch) < 32 or ord(ch) == 127 for ch in val):
                raise ValueError(f"Sandbox env variable '{name}' contains control characters.")
            merged[name] = val
    clean_mirror = validate_mirror_url(mirror_url) if mirror_url and str(mirror_url).strip() else None
    if clean_mirror:
        for key in (
            "AUTOMATOS_PACKAGE_MIRROR_URL",
            "PIP_INDEX_URL",
            "UV_DEFAULT_INDEX",
            "NPM_CONFIG_REGISTRY",
            "YARN_NPM_REGISTRY_SERVER",
            "GOPROXY",
        ):
            merged[key] = clean_mirror
    return merged


def evict_terminal_jobs(jobs: Dict[str, Dict[str, Any]], *, max_jobs: int = 200) -> None:
    """Keep bounded job history by evicting oldest finished jobs when over ``max_jobs``."""
    if len(jobs) <= max_jobs:
        return
    terminal = sorted(
        ((jid, float(job.get("started") or 0.0)) for jid, job in jobs.items() if job.get("status") != "running"),
        key=lambda item: item[1],
    )
    overflow = len(jobs) - max_jobs
    for jid, _ in terminal[:overflow]:
        jobs.pop(jid, None)

MAX_WORKSPACE_SESSIONS_ENV = "SANDBOX_MAX_WORKSPACE_SESSIONS"
WORKSPACE_IDLE_SECONDS_ENV = "SANDBOX_WORKSPACE_IDLE_SECONDS"
REAPER_INTERVAL_SECONDS_ENV = "SANDBOX_REAPER_INTERVAL_SECONDS"
DEFAULT_MAX_WORKSPACE_SESSIONS = 20
DEFAULT_WORKSPACE_IDLE_SECONDS = 900
DEFAULT_REAPER_INTERVAL_SECONDS = 60


class SessionCapacityError(RuntimeError):
    """The runner already holds its maximum number of workspace sessions."""


class SandboxSessionNotFound(LookupError):
    """The session's container or pod no longer exists (reaped or past its TTL)."""


def _positive_int(environ: Mapping[str, str], name: str, default: int) -> int:
    raw = (environ.get(name) or "").strip()
    return int(raw) if raw.isdigit() and int(raw) > 0 else default


@dataclass(frozen=True)
class RunnerLimits:
    max_workspace_sessions: int = DEFAULT_MAX_WORKSPACE_SESSIONS
    workspace_idle_seconds: int = DEFAULT_WORKSPACE_IDLE_SECONDS
    reaper_interval_seconds: int = DEFAULT_REAPER_INTERVAL_SECONDS

    @classmethod
    def from_env(cls, environ: Optional[Mapping[str, str]] = None) -> "RunnerLimits":
        env = os.environ if environ is None else environ
        return cls(
            max_workspace_sessions=_positive_int(env, MAX_WORKSPACE_SESSIONS_ENV, DEFAULT_MAX_WORKSPACE_SESSIONS),
            workspace_idle_seconds=_positive_int(env, WORKSPACE_IDLE_SECONDS_ENV, DEFAULT_WORKSPACE_IDLE_SECONDS),
            reaper_interval_seconds=_positive_int(env, REAPER_INTERVAL_SECONDS_ENV, DEFAULT_REAPER_INTERVAL_SECONDS),
        )


class WorkspaceSessionTracker:
    """Last-use times of the live workspace sessions this runner created."""

    def __init__(self, limits: RunnerLimits, clock: Callable[[], float] = time.monotonic) -> None:
        self._limits = limits
        self._clock = clock
        self._last_used: Dict[str, float] = {}
        self._generations: Dict[str, int] = {}
        self._gen_seq: int = 0

    def admit(self, session_id: str) -> int:
        """Reserve a slot for ``session_id`` and return its generation token."""
        if session_id not in self._last_used and len(self._last_used) >= self._limits.max_workspace_sessions:
            raise SessionCapacityError(
                f"Sandbox runner is at its limit of {self._limits.max_workspace_sessions} workspace sessions."
            )
        self._gen_seq += 1
        self._last_used[session_id] = self._clock()
        self._generations[session_id] = self._gen_seq
        return self._gen_seq

    def generation(self, session_id: str) -> Optional[int]:
        """Current admission generation token for ``session_id``, or None if untracked."""
        return self._generations.get(session_id)

    def touch(self, session_id: str) -> Optional[int]:
        if session_id in self._last_used:
            self._last_used[session_id] = self._clock()
        return self._generations.get(session_id)

    def forget(self, session_id: str, *, expected_generation: Optional[int] = None) -> None:
        if expected_generation is not None and self._generations.get(session_id) != expected_generation:
            return
        self._last_used.pop(session_id, None)
        self._generations.pop(session_id, None)

    def live_count(self) -> int:
        return len(self._last_used)

    def idle_sessions(self) -> List[str]:
        cutoff = self._clock() - self._limits.workspace_idle_seconds
        return [sid for sid, used in self._last_used.items() if used <= cutoff]


async def reap_idle_sessions(backend: Any, tracker: WorkspaceSessionTracker) -> List[str]:
    """Destroy every idle workspace session once; return the ids destroyed."""
    reaped: List[str] = []
    for session_id in tracker.idle_sessions():
        try:
            await backend.destroy_session(session_id)
        except Exception:  # a network or OS error too: the reaper must outlive any one session
            logger.exception("Idle teardown of sandbox session %s failed; retrying next pass", session_id)
            continue
        tracker.forget(session_id)
        reaped.append(session_id)
    return reaped


async def run_idle_reaper(backend: Any, tracker: WorkspaceSessionTracker, interval_s: int) -> None:
    """Reap idle workspace sessions every ``interval_s`` seconds until cancelled."""
    while True:
        await asyncio.sleep(interval_s)
        reaped = await reap_idle_sessions(backend, tracker)
        if reaped:
            logger.info("Destroyed %d idle workspace sandbox session(s)", len(reaped))
