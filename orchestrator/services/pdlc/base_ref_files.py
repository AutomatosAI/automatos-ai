"""PRD-325: Protected Base-Ref File Provider.

All governance-critical repository reads across Waves 1-3 MUST route through this
read-only abstraction pinned strictly to ``base_sha`` or the repository's protected
base branch — NEVER from an untrusted PR head commit or coding sandbox workspace.
"""

from __future__ import annotations

import base64
import re
import subprocess
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from uuid import UUID

from services.pdlc.app_yaml import AppYamlError, validate_branch_name

_HEX_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
_UNSAFE_PATH_RE = re.compile(r"[\x00-\x1f\x7f]")
MAX_BASE_FILE_BYTES = 256 * 1024


class BaseRefError(ValueError):
    """Raised when a base-ref or repository path fails protected-branch validation."""


def validate_protected_ref(ref: str) -> str:
    """Validate that ``ref`` is a commit SHA or safe branch name (never a PR head ref)."""
    cleaned = str(ref or "").strip()
    if not cleaned:
        raise BaseRefError("Protected base ref is required.")
    if cleaned.startswith("-"):
        raise BaseRefError(f"Ref '{cleaned}' must not start with '-'.")
    if cleaned.startswith(("refs/pull/", "pull/", "refs/merge-requests/")):
        raise BaseRefError(f"Ref '{cleaned}' is an untrusted PR/MR ref and is forbidden.")
    if _HEX_SHA_RE.fullmatch(cleaned):
        return cleaned.lower()
    try:
        return validate_branch_name(cleaned, field="base_ref")
    except AppYamlError as exc:
        raise BaseRefError(str(exc)) from None


def validate_repo_relpath(rel_path: str) -> str:
    """Normalize and reject traversal or absolute paths."""
    cleaned = str(rel_path or "").strip().replace("\\", "/")
    if not cleaned or cleaned.startswith("/") or _UNSAFE_PATH_RE.search(cleaned):
        raise BaseRefError(f"Invalid repository path '{rel_path}'.")
    parts = [p for p in cleaned.split("/") if p and p != "."]
    if not parts or any(p == ".." for p in parts):
        raise BaseRefError(f"Path '{rel_path}' escapes repository root.")
    return "/".join(parts)


class BaseRefFileProvider(ABC):
    """Read-only file access strictly pinned to a repository's protected base ref."""

    def __init__(self, base_ref: str) -> None:
        self._base_ref = validate_protected_ref(base_ref)

    @property
    def ref(self) -> str:
        return self._base_ref

    @abstractmethod
    def read_text(self, rel_path: str) -> Optional[str]:
        """Return UTF-8 text of ``rel_path`` at ``self.ref``, or None if absent."""

    @abstractmethod
    def list_files(self, prefixes: Sequence[str] = ()) -> List[str]:
        """List sorted relative file paths under ``prefixes`` at ``self.ref``."""

    def exists(self, rel_path: str) -> bool:
        return self.read_text(rel_path) is not None

    def close(self) -> None:
        """Release any underlying reader process or handle."""
        self._closed = True

    def __enter__(self) -> "BaseRefFileProvider":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class InMemoryBaseRefProvider(BaseRefFileProvider):
    """Read-only in-memory snapshot pinned to a validated protected ref (tests / prefetched blobs)."""

    def __init__(self, files: Mapping[str, str], *, base_ref: str = "main") -> None:
        super().__init__(base_ref)
        self._files: Dict[str, str] = {
            validate_repo_relpath(k): str(v) for k, v in files.items()
        }

    def read_text(self, rel_path: str) -> Optional[str]:
        return self._files.get(validate_repo_relpath(rel_path))

    def list_files(self, prefixes: Sequence[str] = ()) -> List[str]:
        keys = sorted(self._files)
        if not prefixes:
            return keys
        norm = tuple(p.strip("/") for p in prefixes if p.strip("/"))
        return [f for f in keys if any(f == pre or f.startswith(pre + "/") for pre in norm)]


class LocalGitBaseRefProvider(BaseRefFileProvider):
    """Read-only local clone provider using ``git cat-file --batch`` strictly at ``base_ref``."""

    def __init__(self, repo_root: Path | str, base_ref: str) -> None:
        super().__init__(base_ref)
        self.repo_root = Path(repo_root)
        self._file_list_cache: Optional[Tuple[str, ...]] = None
        self._content_cache: Dict[str, Optional[str]] = {}
        self._cat_file_proc: Optional[subprocess.Popen[bytes]] = None

    def _get_proc(self) -> subprocess.Popen[bytes]:
        if self._cat_file_proc is None or self._cat_file_proc.poll() is not None:
            self._cat_file_proc = subprocess.Popen(
                ["git", "-C", str(self.repo_root), "cat-file", "--batch"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        return self._cat_file_proc

    def close(self) -> None:
        proc = self._cat_file_proc
        self._cat_file_proc = None
        if proc is None or proc.poll() is not None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
            proc.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            proc.kill()

    def list_files(self, prefixes: Sequence[str] = ()) -> List[str]:
        if self._file_list_cache is None:
            res = subprocess.run(
                ["git", "-C", str(self.repo_root), "ls-tree", "-r", self._base_ref],
                capture_output=True,
                text=True,
                check=True,
            )
            regular: List[str] = []
            for line in res.stdout.splitlines():
                meta, sep, path = line.partition("\t")
                if not sep or not path:
                    continue
                parts = meta.split()
                if len(parts) >= 2 and parts[0] in ("100644", "100755") and parts[1] == "blob":
                    regular.append(path)
            self._file_list_cache = tuple(sorted(regular))
        if not prefixes:
            return list(self._file_list_cache)
        norm = tuple(p.strip("/") for p in prefixes if p.strip("/"))
        return [f for f in self._file_list_cache if any(f == pre or f.startswith(pre + "/") for pre in norm)]

    def read_text(self, rel_path: str) -> Optional[str]:
        clean = validate_repo_relpath(rel_path)
        if clean in self._content_cache:
            return self._content_cache[clean]
        proc = self._get_proc()
        if proc.stdin is None or proc.stdout is None:
            return None
        proc.stdin.write(f"{self._base_ref}:{clean}\n".encode("utf-8"))
        proc.stdin.flush()
        header = proc.stdout.readline().decode("utf-8", errors="replace").strip().split()
        if len(header) < 3 or header[1] != "blob":
            self._content_cache[clean] = None
            return None
        size = int(header[2])
        raw = proc.stdout.read(size)
        proc.stdout.read(1)
        if size > MAX_BASE_FILE_BYTES:
            raw = raw[:MAX_BASE_FILE_BYTES]
        text = raw.decode("utf-8", errors="replace")
        self._content_cache[clean] = text
        return text


def unwrap_github_payload(raw: Any) -> Optional[Mapping[str, Any]]:
    """Return a GitHub API JSON mapping from either a raw ``gh.reading`` dict or a Composio envelope.

    Fails closed (returns ``None``) whenever an envelope reports ``success=False``,
    ``successful=False``, or a truthy ``error``.
    """
    from services.workflow_engine.checks.github_pr import _payload_of

    if not isinstance(raw, Mapping):
        return None
    if raw.get("success") is False or raw.get("successful") is False or raw.get("error"):
        return None
    if "data" in raw and ("successful" in raw or "success" in raw or "error" in raw or len(raw) == 1):
        inner = raw.get("data")
        if isinstance(inner, Mapping) and (
            inner.get("success") is False or inner.get("successful") is False or inner.get("error")
        ):
            return None
        return _payload_of(raw)
    return raw


def _decode_github_blob(payload: Any) -> Optional[str]:
    if not isinstance(payload, Mapping):
        return None
    content = payload.get("content")
    if not isinstance(content, str):
        return None
    enc = str(payload.get("encoding") or "").lower()
    if enc == "base64":
        raw = base64.b64decode(content.encode("ascii"), validate=False)
        return raw[:MAX_BASE_FILE_BYTES].decode("utf-8", errors="replace")
    return content[:MAX_BASE_FILE_BYTES]


def _is_not_found_exc(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "404" in text or "not found" in text or "no commit found" in text or "does not exist" in text


async def fetch_github_base_files(
    workspace_id: UUID,
    owner: str,
    name: str,
    base_ref: str,
    paths: Sequence[str],
    *,
    raise_on_error: bool = False,
) -> InMemoryBaseRefProvider:
    """Fetch protected base-branch files from GitHub API into an ``InMemoryBaseRefProvider``."""
    from services.workflow_engine.checks import github as gh
    from services.workflow_engine.checks.github_pr import GET_FILE_CONTENT_ACTION

    safe_ref = validate_protected_ref(base_ref)
    fetched: Dict[str, str] = {}
    async with gh.reading(workspace_id) as ask:
        for rel in paths:
            clean = validate_repo_relpath(rel)
            try:
                res = await ask(
                    GET_FILE_CONTENT_ACTION,
                    {"owner": owner, "repo": name, "path": clean, "ref": safe_ref},
                )
            except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                if raise_on_error and not _is_not_found_exc(exc):
                    raise BaseRefError(f"Failed to read '{clean}' at {safe_ref[:12]}: {exc}") from None
                continue
            text = _decode_github_blob(unwrap_github_payload(res))
            if text is not None:
                fetched[clean] = text
    return InMemoryBaseRefProvider(fetched, base_ref=safe_ref)


async def fetch_gitlab_base_files(
    client: Any,
    repo: str,
    base_ref: str,
    paths: Sequence[str],
) -> InMemoryBaseRefProvider:
    """Fetch protected base-branch files from GitLab API into an ``InMemoryBaseRefProvider``."""
    safe_ref = validate_protected_ref(base_ref)
    fetched: Dict[str, str] = {}
    for rel in paths:
        clean = validate_repo_relpath(rel)
        try:
            text = await client.get_file_content(repo, clean, ref=safe_ref)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError):
            continue
        if isinstance(text, str):
            fetched[clean] = text[:MAX_BASE_FILE_BYTES]
    return InMemoryBaseRefProvider(fetched, base_ref=safe_ref)


__all__ = [
    "MAX_BASE_FILE_BYTES",
    "BaseRefError",
    "BaseRefFileProvider",
    "InMemoryBaseRefProvider",
    "LocalGitBaseRefProvider",
    "fetch_github_base_files",
    "fetch_gitlab_base_files",
    "validate_protected_ref",
    "validate_repo_relpath",
]
