"""Checks on a code graph project's repository address, and the bounds of its architecture answer.

- A repository address and branch are checked (``core.security.git_sanitizer``) before a project
  row is stored, so an address the clone would refuse is never kept.
- A project's address is answered without the user-info part of its authority (anything before an
  ``@``), for rows stored before the check.
- The architecture overview lists at most ``ARCHITECTURE_MAX_FILES`` files and
  ``ARCHITECTURE_MAX_SYMBOLS`` symbols, and says how many more there are.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Optional

from core.security.git_sanitizer import validate_branch, validate_git_url

ARCHITECTURE_MAX_FILES = 200
ARCHITECTURE_MAX_SYMBOLS = 2000

# An optional scheme and ``//``, then the authority's user-info: everything up to its last ``@``.
_USER_INFO = re.compile(r"^((?:[A-Za-z][A-Za-z0-9+.-]*:)?//)?[^/?#]*@")


def repository_refusal(github_url: str, branch: Optional[str]) -> Optional[str]:
    """The sentence that refuses this repository address or branch, or None when both are accepted."""
    ok, reason = validate_git_url(github_url)
    if not ok:
        return f"Repository address refused: {reason}."
    if branch:
        ok, reason = validate_branch(branch)
        if not ok:
            return f"Branch refused: {reason}."
    return None


def check_repository(github_url: str, branch: Optional[str]) -> None:
    """Raise ``ValueError`` with the refusal when the address or branch is not accepted."""
    refusal = repository_refusal(github_url, branch)
    if refusal:
        raise ValueError(refusal)


def public_source_url(source_url: Optional[str]) -> Optional[str]:
    """``source_url`` without the user-info part of its authority (a name or token before an ``@``)."""
    if not source_url:
        return source_url
    return _USER_INFO.sub(r"\1", source_url, count=1)


def architecture_files(files_map: Mapping[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """The first files by path, with their symbols, within the named bounds, and how many more there are."""
    shown: Dict[str, List[Dict[str, Any]]] = {}
    budget = ARCHITECTURE_MAX_SYMBOLS
    for path, symbols in sorted(files_map.items()):
        if len(shown) >= ARCHITECTURE_MAX_FILES or budget <= 0:
            break
        shown[path] = list(symbols[:budget])
        budget -= len(shown[path])
    total_symbols = sum(len(symbols) for symbols in files_map.values())
    shown_symbols = sum(len(symbols) for symbols in shown.values())
    return {
        "files": shown,
        "files_not_shown": len(files_map) - len(shown),
        "symbols_not_shown": total_symbols - shown_symbols,
    }
