"""A ticket's result the backend answers but will not take.

An outage is waited out: the host keeps the result and sends it again. A result the
backend refuses (its body too large, or not valid), or fails on every time while it
answers the host's other calls, never gets through, and a host asked to restart waits for
every held result before it exits. So after a refusal, or a bounded number of server
errors, the host writes the result to its state directory and sends a short error in its
place: the ticket says what happened and nothing is lost.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from . import state

log = logging.getLogger("automatos.cli_host")

# Answers about the result itself: sending the same bytes again cannot change them. Not
# 408, 409 or 429, which pass, and not 502 to 504, which a restarting backend gives.
REFUSED_STATUSES = frozenset({400, 413, 422})
SERVER_ERROR = 500
# The backend's limit on a request body (MAX_BODY_SIZE in orchestrator/main.py). It answers
# a larger one without reading it and closes the connection, which the host, still sending,
# sees as a lost connection and not as a 413: so the host measures the result itself.
MAX_RESULT_BYTES = 10 * 1024 * 1024
# A 500 can be a passing fault, so it is tried again with a growing wait, for about six
# minutes in all.
MAX_SERVER_ERRORS = 10
FIRST_RETRY_SECONDS = 5.0
LONGEST_RETRY_SECONDS = 60.0
RESULT_REFUSED = "result_refused"


@dataclass(frozen=True)
class _Tally:
    server_errors: int = 0
    retry_at: float = 0.0
    replaced: bool = False       # the short error has taken the result's place


class RefusedResults:
    """What to send next for a ticket whose result was not taken."""

    def __init__(self, directory: Path, clock: Callable[[], float] = time.time) -> None:
        self._directory = directory
        self._clock = clock
        self._tallies: Dict[str, _Tally] = {}

    def is_waiting(self, task_id: str) -> bool:
        """The ticket's next try is not due yet."""
        tally = self._tallies.get(task_id)
        return tally is not None and self._clock() < tally.retry_at

    def forget(self, task_id: str) -> None:
        self._tallies.pop(task_id, None)

    def sendable(self, task_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """The finished session's result, or the short error in its place when it is larger
        than the backend takes."""
        size = len(json.dumps(payload))        # ASCII, as the client sends it: characters are bytes
        if size <= MAX_RESULT_BYTES:
            return payload
        log.error("result for task %s is too large to send (%d bytes): the ticket gets an error instead", task_id, size)
        return self._replace(task_id, payload, "its result is too large for Automatos to accept")

    def next_payload(self, task_id: str, payload: Dict[str, Any], status: int, *,
                     backend_up: bool = True, leaving: bool = False) -> Optional[Dict[str, Any]]:
        """What to send for the ticket after the backend answered ``status``: the same
        payload, the short error in its place, or ``None`` when that was refused too.

        A 500 says something about the result only while the backend answers the host's
        other calls (``backend_up``). The short error is sent until it is taken; only a
        host waiting to exit (``leaving``) gives it up after ``MAX_SERVER_ERRORS``."""
        failed = status == SERVER_ERROR and backend_up
        if not failed and status not in REFUSED_STATUSES:
            return payload
        tally = self._tallies.get(task_id, _Tally())
        errors = min(tally.server_errors + 1, MAX_SERVER_ERRORS)
        if failed and (errors < MAX_SERVER_ERRORS or (tally.replaced and not leaving)):
            wait = min(LONGEST_RETRY_SECONDS, FIRST_RETRY_SECONDS * 2 ** (errors - 1))
            self._tallies[task_id] = replace(tally, server_errors=errors, retry_at=self._clock() + wait)
            return payload
        if tally.replaced:
            self.forget(task_id)
            return None
        return self._replace(task_id, payload, f"Automatos did not accept its result (HTTP {status})")

    def _replace(self, task_id: str, payload: Dict[str, Any], why: str) -> Dict[str, Any]:
        """Keep the full result on disk; the short error that goes in its place."""
        kept = self._keep(task_id, payload)
        self._tallies[task_id] = _Tally(replaced=True)
        return _error_result(payload, why, kept)

    def _keep(self, task_id: str, payload: Dict[str, Any]) -> Optional[Path]:
        path = self._directory / f"ticket-{task_id}-attempt-{payload.get('attempt') or 0}.json"
        try:
            state.save_refused_result(path, payload)
        except OSError:
            log.exception("could not keep the refused result of task %s in %s", task_id, path)
            return None
        return path


def _error_result(payload: Dict[str, Any], why: str, kept: Optional[Path]) -> Dict[str, Any]:
    """The result without the parts that can be refused: its text and its lists."""
    where = f"The full result is on that machine, in {kept}." if kept else "The full result could not be saved."
    return {
        "attempt": payload.get("attempt"),
        "status": "error",
        "error": f"The session ended ({payload.get('status')}), but {why}, "
                 f"so its answer and files are missing here. {where}",
        "result_text": "",
        "usage": payload.get("usage") or {},
        "files_touched": [],
        "permission_denials": [],
        "session_id": payload.get("session_id"),
        "exit_reason": RESULT_REFUSED,
    }


__all__ = ["RefusedResults"]
