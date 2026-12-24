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
import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional

logger = logging.getLogger("sandbox-runner.limits")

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

    def admit(self, session_id: str) -> None:
        """Reserve a slot for ``session_id``; a session already live keeps its slot."""
        if session_id not in self._last_used and len(self._last_used) >= self._limits.max_workspace_sessions:
            raise SessionCapacityError(
                f"Sandbox runner is at its limit of {self._limits.max_workspace_sessions} workspace sessions."
            )
        self._last_used[session_id] = self._clock()

    def touch(self, session_id: str) -> None:
        if session_id in self._last_used:
            self._last_used[session_id] = self._clock()

    def forget(self, session_id: str) -> None:
        self._last_used.pop(session_id, None)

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
