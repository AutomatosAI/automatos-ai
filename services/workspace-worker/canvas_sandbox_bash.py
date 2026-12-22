"""Canvas SDK ``Bash`` in the workspace's sandbox container (opt-in).

Used by ``canvas_session_service`` only when a sandbox runner is configured. After
the human approves a Bash call, the command runs in the workspace's container. The
SDK still runs its Bash tool on the worker, so the approved input is rewritten to
``sandbox_replay.py <result file>``, which prints the container's stdout and stderr
and exits with its exit code. If the runner can't run it, the call is denied: it
never runs on the worker host.
"""

from __future__ import annotations

import json
import logging
import os
import shlex
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

from sandbox_client import (
    MAX_EXEC_TIMEOUT_S,
    SandboxUnavailableError,
    WorkspaceSandboxClient,
    get_sandbox_client,
)
from workspace_manager import WorkspaceManager

logger = logging.getLogger("workspace-worker.canvas")

REPLAY_SCRIPT = Path(__file__).resolve().with_name("sandbox_replay.py")
DEFAULT_BASH_TIMEOUT_S = 120
_MS_PER_S = 1000
DENY_CWD_OUTSIDE = "Bash cwd must be inside this workspace."
DENY_STAGING = "Could not stage the sandbox command output."


def sandbox_cwd(ws: WorkspaceManager, raw_cwd: Any) -> str:
    """The Bash ``cwd`` relative to the workspace root ("." if none).

    A relative cwd is taken from the workspace root, never from the worker's own
    working directory. Raises ValueError for a cwd outside the workspace.
    """
    if not isinstance(raw_cwd, str) or not raw_cwd.strip():
        return "."
    root = ws.root.resolve()
    given = Path(raw_cwd.strip())
    candidate = given if given.is_absolute() else root / given
    rel = candidate.resolve().relative_to(root)
    return str(rel) or "."


def _timeout_s(tool_input: Dict[str, Any]) -> int:
    raw = tool_input.get("timeout")
    if isinstance(raw, (int, float)) and raw > 0:
        return max(1, min(int(raw / _MS_PER_S), MAX_EXEC_TIMEOUT_S))
    return DEFAULT_BASH_TIMEOUT_S


def _stage_result(result: Dict[str, Any]) -> str:
    fd, path = tempfile.mkstemp(prefix="automatos-sbx-res-", suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(result, fh)
    return path


async def run_bash_in_sandbox(
    ws: WorkspaceManager,
    tool_input: Dict[str, Any],
    client: Optional[WorkspaceSandboxClient],
    allow_cls: Any,
    deny_cls: Any,
) -> Any:
    """Run an approved Bash call in the container; Allow a replay of it, or Deny."""
    try:
        cwd = sandbox_cwd(ws, tool_input.get("cwd"))
    except (ValueError, OSError):
        return deny_cls(message=DENY_CWD_OUTSIDE)
    sandbox = client or get_sandbox_client()
    try:
        result = await sandbox.execute_command(
            ws.workspace_id, str(tool_input.get("command") or ""),
            cwd=cwd, timeout=_timeout_s(tool_input), prepare=ws.prepare_for_sandbox,
        )
    except SandboxUnavailableError as exc:
        logger.error("Canvas Bash in sandbox failed for %s: %s", ws.workspace_id[:8], exc)
        return deny_cls(message=exc.public_message)
    try:
        result_path = _stage_result(result)
    except OSError:
        logger.exception("Could not stage sandbox output for %s", ws.workspace_id[:8])
        return deny_cls(message=DENY_STAGING)
    replay = " ".join(shlex.quote(part) for part in (sys.executable, str(REPLAY_SCRIPT), result_path))
    return allow_cls(updated_input={**tool_input, "command": replay})
