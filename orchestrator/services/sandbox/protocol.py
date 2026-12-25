"""``SandboxConnector`` protocol, value objects, path guards, and output fencing (PRD-296 S2.1)."""

from __future__ import annotations

import ipaddress
import posixpath
import re
from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Protocol, Sequence, Tuple, runtime_checkable
from urllib.parse import urlparse

from services.git_proxy.grants import IssuedGitGrant

DEFAULT_EXEC_TIMEOUT_S = 300
MAX_EXEC_TIMEOUT_S = 900
DEFAULT_MAX_OUTPUT_BYTES = 64 * 1024
MAX_ARTIFACT_FILE_BYTES = 2 * 1024 * 1024
MAX_ARTIFACT_TOTAL_BYTES = 10 * 1024 * 1024
ALLOWED_EGRESS_MODES = frozenset({"none", "proxy_only", "mirror_allowlist"})
EXEC_JOB_STATUSES = frozenset({"running", "completed", "failed", "timed_out", "cancelled"})
EXEC_JOB_TERMINAL_STATUSES = frozenset({"completed", "failed", "timed_out", "cancelled"})
COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
_SAFE_ENV_NAME_RE = re.compile(r"^[A-Z_][A-Z0-9_]{0,63}$")
_MIRROR_FORBIDDEN_CHARS_RE = re.compile(r"[\x00-\x20\x7f,|;]")
_OPERATOR_MIRROR_ENV_NAMES = frozenset({
    "AUTOMATOS_PACKAGE_MIRROR_URL",
    "PIP_INDEX_URL",
    "PIP_EXTRA_INDEX_URL",
    "UV_DEFAULT_INDEX",
    "UV_INDEX_URL",
    "NPM_CONFIG_REGISTRY",
    "YARN_NPM_REGISTRY_SERVER",
    "GOPROXY",
})
_SIGNING_AND_REGISTRY_FORBIDDEN_ENV_NAMES = frozenset({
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
_FORBIDDEN_ENV_PREFIXES = (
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
_FORBIDDEN_ENV_NAMES = frozenset({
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
}) | _OPERATOR_MIRROR_ENV_NAMES | _SIGNING_AND_REGISTRY_FORBIDDEN_ENV_NAMES
REVOKED_GIT_REMOTE_URL = "https://revoked.invalid"


class SandboxError(RuntimeError):
    """Base error for coding sandbox operations."""


class SandboxPolicyError(PermissionError):
    """Raised when an edition capability, quota, or policy guard refuses sandbox use."""


class SandboxPathError(ValueError):
    """Raised when a sandbox file path attempts traversal or violates bounds."""


class SandboxTimeoutError(SandboxError):
    """Raised when a sandbox command exceeds its execution timeout."""


class SandboxSessionRecycledError(SandboxError):
    """Raised when the backing runtime recycled or replaced the sandbox microVM."""


@dataclass(frozen=True)
class SandboxSpec:
    """Specification passed to ``SandboxConnector.create_session``."""

    session_id: str
    workspace_id: str
    task_id: str
    image_ref: str
    egress_mode: str = "proxy_only"
    cpu_limit: float = 2.0
    memory_mb: int = 2048
    pids_limit: int = 256
    ttl_seconds: int = 3600
    git_proxy_url: Optional[str] = None
    package_mirror_url: Optional[str] = None
    allow_public_registries: bool = False
    env: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class SandboxHandle:
    """Opaque handle returned by a driver for an active sandbox session."""

    session_id: str
    driver: str
    external_ref: str
    source_ip: Optional[str] = None
    workdir: str = "/workspace/repo"


@dataclass(frozen=True)
class RepoSyncResult:
    """Result of cloning/checking out a clean ticket branch inside a sandbox."""

    repo: str
    branch: str
    base_ref: str
    head_sha: str
    workdir: str = "/workspace/repo"


@dataclass(frozen=True)
class ExecResult:
    """Bounded result from ``SandboxConnector.exec(argv)``."""

    exit_code: int
    stdout: str
    stderr: str
    duration_ms: int
    truncated: bool = False


@dataclass(frozen=True)
class ExecJobStart:
    """Handle returned when an asynchronous sandbox command is started (PRD-321 US-103)."""

    job_id: str
    status: str = "running"


@dataclass(frozen=True)
class ExecJobStatus:
    """Polling snapshot for an asynchronous sandbox command (PRD-321 US-103)."""

    job_id: str
    status: str
    exit_code: Optional[int] = None
    stdout: str = ""
    stderr: str = ""
    duration_ms: int = 0
    truncated: bool = False


@runtime_checkable
class SandboxConnector(Protocol):
    """Pluggable backend interface for ephemeral coding sandboxes (PRD-296 §5.2)."""

    driver_name: str

    async def create_session(self, spec: SandboxSpec) -> SandboxHandle: ...

    async def sync_repo(
        self,
        handle: SandboxHandle,
        grant: IssuedGitGrant,
        *,
        base_ref: str = "main",
        branch_name: Optional[str] = None,
        depth: Optional[int] = 1,
        checkout_commit: Optional[str] = None,
    ) -> RepoSyncResult: ...

    async def exec(
        self,
        handle: SandboxHandle,
        argv: Sequence[str],
        *,
        cwd: Optional[str] = None,
        timeout_s: int = DEFAULT_EXEC_TIMEOUT_S,
    ) -> ExecResult: ...

    async def start_exec(
        self,
        handle: SandboxHandle,
        argv: Sequence[str],
        *,
        cwd: Optional[str] = None,
        timeout_s: int = DEFAULT_EXEC_TIMEOUT_S,
        env: Optional[Mapping[str, str]] = None,
    ) -> ExecJobStart: ...

    async def poll_exec(self, handle: SandboxHandle, job_id: str) -> ExecJobStatus: ...

    async def cancel_exec(self, handle: SandboxHandle, job_id: str) -> None: ...

    async def copy_files(self, handle: SandboxHandle, files: Mapping[str, bytes]) -> None: ...

    async def read_artifacts(self, handle: SandboxHandle, paths: Sequence[str]) -> Dict[str, bytes]: ...

    async def destroy_session(self, handle: SandboxHandle) -> None: ...


def validate_commit_sha(commit: str) -> str:
    """Validate an exact full 40-char hexadecimal Git commit SHA."""
    cleaned = str(commit or "").strip()
    if not COMMIT_SHA_RE.match(cleaned):
        raise SandboxError(f"Invalid Git commit SHA: {commit!r} (expected 40 lowercase hex chars).")
    return cleaned


def validate_job_id(job_id: str) -> str:
    """Validate an async sandbox exec job identifier before URL interpolation."""
    cleaned = str(job_id or "").strip()
    if not JOB_ID_RE.match(cleaned):
        raise SandboxError(f"Invalid sandbox exec job_id: {job_id!r}")
    return cleaned


def validate_package_mirror_url(url: str) -> str:
    """Validate an operator-configured read-only package mirror/proxy URL."""
    cleaned = str(url or "").strip().rstrip("/")
    if not cleaned or _MIRROR_FORBIDDEN_CHARS_RE.search(cleaned):
        raise SandboxPolicyError("package_mirror_url contains forbidden characters or whitespace.")
    try:
        parsed = urlparse(cleaned)
    except ValueError as exc:
        raise SandboxPolicyError("package_mirror_url must be a valid http(s):// URL with a hostname.") from exc
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise SandboxPolicyError("package_mirror_url must be a valid http(s):// URL with a hostname.")
    if parsed.username or parsed.password or parsed.fragment:
        raise SandboxPolicyError("package_mirror_url must not contain credentials or URL fragments.")
    host = parsed.hostname.strip().lower()
    if host in ("metadata.google.internal", "169.254.169.254"):
        raise SandboxPolicyError("package_mirror_url must not target cloud metadata endpoints.")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if ip is not None and (ip.is_link_local or ip.is_unspecified or ip.is_multicast):
        raise SandboxPolicyError("package_mirror_url must not target link-local, unspecified, or multicast IPs.")
    return cleaned


def validate_sandbox_env(env: Optional[Mapping[str, str]]) -> Dict[str, str]:
    """Validate non-secret sandbox environment variables."""
    if not env:
        return {}
    cleaned: Dict[str, str] = {}
    for key, val in env.items():
        name = str(key or "").strip()
        if (
            not _SAFE_ENV_NAME_RE.match(name)
            or name in _FORBIDDEN_ENV_NAMES
            or any(name.startswith(prefix) for prefix in _FORBIDDEN_ENV_PREFIXES)
        ):
            raise SandboxPolicyError(f"Sandbox env variable '{name}' is not permitted.")
        text_val = str(val)
        if "\x00" in text_val or any(ord(ch) < 32 or ord(ch) == 127 for ch in text_val):
            raise SandboxPolicyError(f"Sandbox env variable '{name}' contains forbidden control characters.")
        cleaned[name] = text_val
    return cleaned


def build_package_mirror_env(package_mirror_url: Optional[str]) -> Dict[str, str]:
    """Return standard package-manager mirror env vars for an operator-configured mirror."""
    if not package_mirror_url:
        return {}
    url = validate_package_mirror_url(package_mirror_url)
    return {
        "AUTOMATOS_PACKAGE_MIRROR_URL": url,
        "PIP_INDEX_URL": url,
        "UV_DEFAULT_INDEX": url,
        "NPM_CONFIG_REGISTRY": url,
        "YARN_NPM_REGISTRY_SERVER": url,
        "GOPROXY": url,
    }


def validate_relative_sandbox_path(path: str) -> str:
    """Normalize a relative workspace path and refuse absolute paths or traversal."""
    raw = str(path or "").strip()
    if not raw or "\x00" in raw or "\\" in raw:
        raise SandboxPathError(f"Invalid sandbox path: {path!r}")
    if raw.startswith("/") or any(ord(c) < 32 or ord(c) == 127 for c in raw):
        raise SandboxPathError(f"Absolute or control-char sandbox path refused: {path!r}")
    norm = posixpath.normpath(raw)
    if norm in (".", "..") or norm.startswith("../") or norm.startswith("/"):
        raise SandboxPathError(f"Sandbox path traversal refused: {path!r}")
    return norm


def validate_exec_argv(argv: Sequence[str]) -> Tuple[str, ...]:
    """Require an explicit non-empty ``argv`` sequence (never a raw shell string)."""
    if isinstance(argv, (str, bytes)) or not isinstance(argv, Sequence) or len(argv) == 0:
        raise SandboxError("exec requires a non-empty argv sequence of strings (never a shell string).")
    cleaned = []
    for item in argv:
        if not isinstance(item, str) or "\x00" in item:
            raise SandboxError("Every argv element must be a string without NUL bytes.")
        cleaned.append(item)
    if not cleaned[0].strip():
        raise SandboxError("argv[0] must be a non-empty executable name.")
    return tuple(cleaned)


def validate_file_transfer(files: Mapping[str, bytes]) -> Dict[str, bytes]:
    """Validate relative paths and byte budgets for ``copy_files``."""
    total = 0
    cleaned: Dict[str, bytes] = {}
    for raw_path, payload in files.items():
        norm = validate_relative_sandbox_path(raw_path)
        data = bytes(payload)
        if len(data) > MAX_ARTIFACT_FILE_BYTES:
            raise SandboxPathError(f"File '{norm}' exceeds {MAX_ARTIFACT_FILE_BYTES} byte limit.")
        total += len(data)
        if total > MAX_ARTIFACT_TOTAL_BYTES:
            raise SandboxPathError(f"Total file transfer exceeds {MAX_ARTIFACT_TOTAL_BYTES} byte limit.")
        cleaned[norm] = data
    return cleaned


def truncate_output(text: str, max_bytes: int = DEFAULT_MAX_OUTPUT_BYTES) -> Tuple[str, bool]:
    """Cap output bytes while preserving head and tail context."""
    encoded = (text or "").encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return text or "", False
    if max_bytes < 128:
        return encoded[:max(0, max_bytes)].decode("utf-8", errors="ignore"), True
    half = max(16, (max_bytes - 64) // 2)
    head = encoded[:half].decode("utf-8", errors="ignore")
    tail = encoded[-half:].decode("utf-8", errors="ignore")
    omitted = len(encoded) - (2 * half)
    return f"{head}\n... [{omitted} bytes truncated] ...\n{tail}", True


def fence_sandbox_output(text: str, *, tool_name: str = "sandbox") -> str:
    """Fence untrusted sandbox output before returning it to an agent turn."""
    # Lazy import breaks services.sandbox -> modules.tools -> services.sandbox cycle.
    from modules.tools.untrusted_output import fence_external_tool_output

    return fence_external_tool_output(text or "", source=f"sandbox:{tool_name}", tool_name=tool_name)
