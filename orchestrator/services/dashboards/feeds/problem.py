"""PRD-300 §5.5, §5.8: why a feed may not run in a workspace now, and the feed state that leads to.

``allowed.py`` answers it (and exports it under its own name, as the builders' interface sheet lists it); the
tool feed's checks (``tool_allowed.py``) build it too, so it lives in a module of its own.
"""
from __future__ import annotations

from dataclasses import dataclass

STATUS_NOT_CONNECTED = "not_connected"   # the app is not connected in the workspace
STATUS_UNAVAILABLE = "unavailable"       # the install, or the workspace, does not allow the source now
STATUS_FAILED = "failed"                 # the definition names something that is not there, or does not fit
PROBLEM_STATUSES = (STATUS_NOT_CONNECTED, STATUS_UNAVAILABLE, STATUS_FAILED)


@dataclass(frozen=True)
class FeedProblem:
    """Why a feed may not run: ``status``, the feed state it leads to (§5.8), and ``message``, a sentence for a
    person that names the feed and, where it is plain, what to do."""

    status: str
    message: str


__all__ = ["FeedProblem", "PROBLEM_STATUSES", "STATUS_FAILED", "STATUS_NOT_CONNECTED", "STATUS_UNAVAILABLE"]
