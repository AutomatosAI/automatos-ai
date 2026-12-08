"""``SandboxConnector`` protocol, value objects, path guards, and output fencing (PRD-296 S2.1)."""

from __future__ import annotations

import posixpath
from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Protocol, Sequence, Tuple, runtime_checkable

from services.git_proxy.grants import IssuedGitGrant

DEFAULT_EXEC_TIMEOUT_S = 300
MAX_EXEC_TIMEOUT_S = 900
DEFAULT_MAX_OUTPUT_BYTES = 64 * 1024
MAX_ARTIFACT_FILE_BYTES = 2 * 1024 * 1024
MAX_ARTIFACT_TOTAL_BYTES = 10 * 1024 * 1024
ALLOWED_EGRESS_MODES = frozenset({"proxy_only", "mirror_allowlist"})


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
    ) -> RepoSyncResult: ...

    async def exec(
        self,
        handle: SandboxHandle,
        argv: Sequence[str],
        *,
        cwd: Optional[str] = None,
        timeout_s: int = DEFAULT_EXEC_TIMEOUT_S,
    ) -> ExecResult: ...

    async def copy_files(self, handle: SandboxHandle, files: Mapping[str, bytes]) -> None: ...

    async def read_artifacts(self, handle: SandboxHandle, paths: Sequence[str]) -> Dict[str, bytes]: ...

    async def destroy_session(self, handle: SandboxHandle) -> None: ...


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
