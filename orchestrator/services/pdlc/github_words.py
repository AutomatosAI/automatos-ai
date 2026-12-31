"""What a person reads when GitHub does not do what we asked. What GitHub said itself goes to the log."""
from __future__ import annotations

import logging

from services.workflow_engine.checks.base import CheckFailed

logger = logging.getLogger(__name__)

NOT_CONNECTED = "GitHub is not connected. Connect it under Tools, and then try again."
MAY_NOT_WRITE = "GitHub does not let us do that. Someone has to give our connection the right to write on pull requests."
MAY_NOT_READ = "GitHub does not let us read that. Someone has to give our connection the right to read this repository."
NOT_FOUND = "GitHub can't find it, or does not let us see it."
NO_ANSWER = "GitHub did not answer. Try again in a moment."
NOT_TAKEN = "GitHub did not say that it took the comment, so nothing is noted here. Look there before you try again."


class GithubSaysNo(Exception):
    """GitHub did not do it. The message is for the person who asked. ``is_connected`` False: there is no connection to ask through."""

    def __init__(self, message: str, *, is_connected: bool = True) -> None:
        super().__init__(message)
        self.is_connected = is_connected


def in_words(problem: Exception) -> str:
    """Why GitHub could not be read. What it said itself goes to the log."""
    logger.warning("[pdlc] GitHub could not be read: %s", problem)
    return NOT_CONNECTED if isinstance(problem, CheckFailed) else words_for(str(problem), NO_ANSWER)


def words_for(error: str, otherwise: str, may_not: str = MAY_NOT_READ) -> str:
    low = error.lower()
    if any(one in low for one in ("403", "401", "not accessible", "permission", "forbidden")):
        return may_not
    return NOT_FOUND if "404" in low or "not found" in low else otherwise


__all__ = ["GithubSaysNo", "MAY_NOT_WRITE", "NOT_CONNECTED", "NOT_TAKEN", "NO_ANSWER", "in_words", "words_for"]
