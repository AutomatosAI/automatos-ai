"""
Centralized git URL and branch validation — PRD-70 FIX-01.

All git subprocess calls MUST use these functions. This prevents:
  - Command injection via --upload-pack, -c, etc.
  - SSRF via file://, ssh://, or arbitrary-domain URLs
  - Branch-name argument injection (leading dashes)

Usage:
    from core.security.git_sanitizer import (
        validate_git_url, validate_branch, build_git_clone_cmd,
    )
"""

import re
from typing import List, Optional, Tuple
from urllib.parse import urlparse

ALLOWED_GIT_DOMAINS: list[str] = [
    "github.com",
    "gitlab.com",
    "bitbucket.org",
]

# Git arguments that enable command execution
_DANGEROUS_GIT_FLAGS = frozenset({
    "--upload-pack",
    "--receive-pack",
    "-c",
    "--config",
    "--exec-path",
    "--template",
})

# Valid git branch/tag characters: alphanum, dot, slash, underscore, hyphen.
# Must NOT start with a dash.
_BRANCH_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._/\-]{0,254}$")


def validate_git_url(
    url: str,
    allowed_domains: list[str] | None = None,
) -> Tuple[bool, Optional[str]]:
    """Validate a git URL: HTTPS only, domain allowlist, no argument injection.

    Returns (True, None) on success or (False, reason) on failure.
    """
    if not url or not isinstance(url, str):
        return False, "URL is required"

    if url.startswith("-"):
        return False, "URL must not start with a dash"

    # A git flag is a word of its own. Inside the address the same letters are only part of
    # a name ("claude-code", "web-client"), so whole words are compared, never substrings.
    for word in url.lower().split()[1:]:
        flag = word.split("=", 1)[0]
        if flag in _DANGEROUS_GIT_FLAGS:
            return False, f"URL contains disallowed git flag: {flag}"

    # One address is one word: anything after a space is not part of it.
    if re.search(r"\s", url):
        return False, "URL must not contain spaces"

    try:
        parsed = urlparse(url)
    except Exception:
        return False, "Invalid URL format"

    if parsed.scheme not in ("https",):
        return False, f"Only HTTPS URLs are allowed (got: {parsed.scheme or 'none'})"

    if parsed.username or parsed.password:
        return False, "URL must not contain embedded credentials"

    hostname = (parsed.hostname or "").lower()
    domains = allowed_domains or ALLOWED_GIT_DOMAINS
    if not any(hostname == d or hostname.endswith("." + d) for d in domains):
        return False, f"Domain not in allowlist: {hostname}"

    return True, None


def validate_branch(branch: str) -> Tuple[bool, Optional[str]]:
    """Validate a git branch/tag name.

    Returns (True, None) on success or (False, reason) on failure.
    """
    if not branch or not isinstance(branch, str):
        return False, "Branch name is required"

    branch = branch.strip()

    if branch.startswith("-"):
        return False, "Branch name must not start with a dash"

    if ".." in branch:
        return False, "Branch name must not contain '..'"

    if "@{" in branch:
        return False, "Branch name must not contain '@{'"

    if not _BRANCH_PATTERN.match(branch):
        return False, "Branch contains invalid characters"

    return True, None


_COMMIT_SHA_PATTERN = re.compile(r"^[0-9a-f]{7,40}$")


def validate_commit_sha(sha: str) -> Tuple[bool, Optional[str]]:
    """Validate a git commit SHA (7-40 hex chars).

    Returns (True, None) on success or (False, reason) on failure.
    """
    if not sha or not isinstance(sha, str):
        return False, "Commit SHA is required"
    # The caller passes this value to git as it is: judge the whole of it (fullmatch, no strip).
    if not _COMMIT_SHA_PATTERN.fullmatch(sha):
        return False, f"Invalid commit SHA format: {sha!r}"
    return True, None


# A source name becomes a directory name under SkillLoaderConfig.SKILLS_BASE_DIR
# and is then passed to `git -C <dir>` (clone target, pull, checkout, rev-parse).
# It must never contain a path separator or traversal sequence: alnum, dot,
# underscore and hyphen only, must not start with a dot or dash, and at most 100
# characters: SkillSource.source_name is String(100) (CodeRabbit on #1448).
_SOURCE_NAME_MAX = 100
_SOURCE_NAME_PATTERN = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,%d}" % (_SOURCE_NAME_MAX - 1))


def validate_source_name(name: str) -> Tuple[bool, Optional[str]]:
    """Validate a skill-source name used to build a local clone directory.

    Returns (True, None) on success or (False, reason) on failure.
    """
    if not name or not isinstance(name, str):
        return False, "Source name is required"
    # The caller uses the value it passed (path, git -C, the DB row), so the whole value is
    # judged, never a stripped copy; fullmatch, as $ would let a trailing newline through.
    if ".." in name or "/" in name or "\\" in name:
        return False, "Source name must not contain a path separator or '..'"
    if not _SOURCE_NAME_PATTERN.fullmatch(name):
        return False, f"Source name must be letters, digits, '.', '_' or '-', at most {_SOURCE_NAME_MAX} characters"
    return True, None


def validate_skill_path(path: str, base_dir: str) -> Tuple[bool, Optional[str]]:
    """Validate that a skill file path does not escape the base directory.

    Prevents path traversal attacks (e.g. ../../../etc/passwd).

    NOTE: Uses os.path.realpath which resolves symlinks via the filesystem.
    For paths that may not exist on disk yet, this performs lexical
    normalization only. Use this for LOCAL filesystem paths (git clones,
    skill directories), NOT for S3 or remote paths.

    Returns (True, None) on success or (False, reason) on failure.
    """
    import os
    if not path or not isinstance(path, str):
        return False, "Path is required"

    # Reject obvious traversal patterns before hitting the filesystem
    normalized = os.path.normpath(path)
    if normalized.startswith("..") or os.sep + ".." + os.sep in normalized:
        return False, f"Path contains traversal sequence: {path!r}"

    # Resolve any symlinks / .. sequences
    resolved = os.path.realpath(os.path.join(base_dir, path))
    base_resolved = os.path.realpath(base_dir)

    if not resolved.startswith(base_resolved + os.sep) and resolved != base_resolved:
        return False, f"Path escapes base directory: {path!r}"

    return True, None


def build_git_clone_cmd(
    url: str,
    target_dir: str,
    branch: str | None = None,
    depth: int = 50,
) -> list[str]:
    """Build a safe git clone command with ``--`` separator.

    Callers MUST validate url and branch before calling this function.
    The ``--`` separator ensures no positional arg is parsed as a flag.
    """
    cmd = ["git", "clone", "--depth", str(depth)]
    if branch:
        cmd.extend(["--branch", branch])
    cmd.append("--")  # End of options
    cmd.extend([url, target_dir])
    return cmd
