"""One child process with a time limit, and nothing it started left running past it.

A command starts processes of its own: a shell its pipeline, npm its server, git its ssh.
Each command here therefore leads a session and process group of its own, and when its time
is up, or its caller is cancelled, the whole group is killed rather than the first process
alone. A command that ends within its time keeps whatever it left in the background.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence, Union

logger = logging.getLogger("workspace-worker")

# How long a killed command may take to be gone. asyncio can report a process as ended only
# once its pipes close, and one that moved to another session keeps them open past the kill.
KILL_WAIT_SECONDS = 5


@dataclass(frozen=True)
class Outcome:
    """How a process ended. ``exit_code`` is -1, with no output, when its time ran out."""

    exit_code: Optional[int]
    stdout: bytes = b""
    stderr: bytes = b""
    timed_out: bool = False


async def run_bounded(
    command: Union[str, Sequence[str]], *, cwd: str, env: Mapping[str, str], timeout: float,
) -> Outcome:
    """Run ``command`` for at most ``timeout`` seconds.

    A string is a shell command line, so the caller must have checked it; a sequence is a
    program and its arguments, which no shell reads.
    """
    pipe = asyncio.subprocess.PIPE
    if isinstance(command, str):
        proc = await asyncio.create_subprocess_shell(
            command, cwd=cwd, env=env, stdout=pipe, stderr=pipe, start_new_session=True)
    else:
        proc = await asyncio.create_subprocess_exec(
            *command, cwd=cwd, env=env, stdout=pipe, stderr=pipe, start_new_session=True)
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        await _stop(proc)
        return Outcome(exit_code=-1, timed_out=True)
    except asyncio.CancelledError:
        _kill_group(proc.pid)
        raise
    return Outcome(proc.returncode, stdout, stderr)


def _kill_group(group_id: int) -> None:
    try:
        os.killpg(group_id, signal.SIGKILL)
    except ProcessLookupError:
        logger.debug("Process group %d had already ended", group_id)


async def _stop(proc: asyncio.subprocess.Process) -> None:
    """Kill ``proc``'s group and wait for it, but never longer than ``KILL_WAIT_SECONDS``."""
    _kill_group(proc.pid)
    try:
        await asyncio.wait_for(proc.wait(), timeout=KILL_WAIT_SECONDS)
    except asyncio.TimeoutError:
        logger.warning("A process started by %d left its group and still holds its output", proc.pid)
        proc._transport.close()  # asyncio offers no public way to let go of the pipes
