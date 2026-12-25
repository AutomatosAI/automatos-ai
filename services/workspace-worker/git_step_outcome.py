"""What a task keeps of its git steps: whether each one worked, and no login from a remote's address.

Also tells a login in an address from the repository the address names.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional

GIT_STEPS = frozenset({"git_clone", "git_pull"})
MAX_ERROR_CHARS = 2000
# ``https://user:password@host``: everything between the scheme and the host.
_URL_LOGIN = re.compile(r"([a-z][a-z0-9+.-]*://)[^/\s'\"]+@", re.IGNORECASE)


def recordable(action: Optional[str], result: Dict[str, Any]) -> Dict[str, Any]:
    """``result`` as it may be stored: a git step's text with the login taken out of any address."""
    if action not in GIT_STEPS:
        return result
    return {key: _URL_LOGIN.sub(r"\1", value) if isinstance(value, str) else value for key, value in result.items()}


def _repository(address: str) -> str:
    """``address`` without its login, spelled one way."""
    return _URL_LOGIN.sub(r"\1", address).rstrip("/").removesuffix(".git")


def renews_login(url: str, recorded: str) -> bool:
    """Whether ``url`` is the ``recorded`` repository with another login, such as a newer short-lived token."""
    return bool(_URL_LOGIN.match(url)) and url != recorded and _repository(url) == _repository(recorded)


def git_failure(action: Optional[str], result: Dict[str, Any]) -> Optional[str]:
    """Why a git step failed, or None when it worked or is not a git step.

    git reports a failure through its exit code and stderr. The end of a long message is
    kept: git says what went wrong last.
    """
    if action not in GIT_STEPS:
        return None
    if result.get("error"):
        return str(result["error"])
    exit_code = result.get("exit_code")
    if exit_code == 0:
        return None
    said = str(result.get("stderr") or "").strip()
    return said[-MAX_ERROR_CHARS:] or f"{action} failed with exit code {exit_code}"
