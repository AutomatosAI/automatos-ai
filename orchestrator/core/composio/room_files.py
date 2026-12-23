"""PRD-289 Wave 1 (§5.6): in a room's turn an app action is never handed a file from the workspace's volume.

An app action's file parameter may name a workspace path (``tool_executor.resolve_file_uploads``, the LinkedIn
image post): the platform reads that file from the volume and uploads it to the app. The volume holds a copy of
every uploaded spreadsheet, whatever its team or person limit, so in a room's turn
(``core.security.room_turn``) a call whose parameters name a workspace file is refused before anything runs,
with the sentence the workspace tools give (``room_reads.NOT_ON_THE_WORKSPACE``). A URL is not a workspace file.
``core.workspace_client.WorkspaceClient`` refuses every read in a room as well, whoever calls it.

In a room's later run no app action runs at all (``room_reads.LATER_READS_ONLY``): a later run reads and reports,
and nothing in the platform marks an app action a read (``composio_action.slug_reads`` guesses from the action's
words; it is not a marking), so every app action is refused there before anything runs. A turn a product's end
user asked for (PRD-303 D4) runs reads only too, so no app action runs in it either. Any other turn runs as
before.
"""
from __future__ import annotations

import functools
from typing import Any, Awaitable, Callable, Dict

from core.security.room_turn import in_a_room_turn, nobodys_authority

URL_PREFIXES = ("http://", "https://")

Execute = Callable[..., Awaitable[Dict[str, Any]]]


def names_a_workspace_file(value: Any) -> bool:
    """Whether ``value`` (a parameter, or any string inside it) is a workspace path the platform would read."""
    from core.composio.tool_executor import _is_file_reference

    if isinstance(value, str):
        return not value.startswith(URL_PREFIXES) and _is_file_reference(value)
    if isinstance(value, dict):
        return any(names_a_workspace_file(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(names_a_workspace_file(item) for item in value)
    return False


def _refused(error: str) -> Dict[str, Any]:
    """The answer for an app action refused in a room: nothing ran."""
    return {"success": False, "error": error, "data": None, "execution_time_ms": 0}


def no_workspace_files_in_a_room(execute: Execute) -> Execute:
    """Wrap ``ComposioToolExecutor.execute(self, action, params, ...)``: in a room's later run, and in a turn an end
    user asked for, every app action is refused; in a room's turn a call whose params name a workspace file is refused and nothing runs; on any other
    turn, and for any other call, it runs as before."""
    @functools.wraps(execute)
    async def wrapped(self: Any, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        if nobodys_authority():  # a later run, or a turn an end user asked for (PRD-303 D4)
            from modules.tools.discovery.room_reads import reads_only_said

            return _refused(reads_only_said())
        params = kwargs.get("params", args[1] if len(args) > 1 else None)
        if in_a_room_turn() and names_a_workspace_file(params):
            from modules.tools.discovery.room_reads import NOT_ON_THE_WORKSPACE

            return _refused(NOT_ON_THE_WORKSPACE)
        return await execute(self, *args, **kwargs)
    return wrapped


__all__ = ["names_a_workspace_file", "no_workspace_files_in_a_room"]
