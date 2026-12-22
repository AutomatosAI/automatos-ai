"""PRD-299 US-301 (the code graph): what a server key's turn reads through ``platform_codegraph_list_projects``.

A key holding ``codegraph:read`` reads the workspace's indexed code: a project's name, its language, its
counts, when it was last indexed and its status, and through the other code graph reads its symbols and
their relationships. A project's row also keeps the address its code was fetched from. That address is
how the workspace reaches its repository, not a part of the indexed code, so on a server key's turn the
row is given without it. The key names a project by its name in every other read, and reads it by that
name here.

Any other turn reads the answer exactly as before.
"""
from __future__ import annotations

import functools
from typing import Any, Awaitable, Callable, Dict, Mapping

Handler = Callable[..., Awaitable[Dict[str, Any]]]

PROJECTS = "projects"  # the rows, in the listing's answer
SOURCE_ADDRESS = "source_url"  # where the workspace fetched the project's code from


def _project_as_a_key_reads_it(project: Any) -> Any:
    """``project`` (one row of the listing) without its source address, in a new dict."""
    if not isinstance(project, Mapping):
        return project
    return {key: value for key, value in project.items() if key != SOURCE_ADDRESS}


def projects_as_a_key_reads_them(answer: Dict[str, Any]) -> Dict[str, Any]:
    """``answer`` (``platform_codegraph_list_projects``'s) as this turn reads it: on a server key's turn,
    each project without its source address, in a new dict; on any other turn, ``answer`` itself."""
    from core.security.surface import server_key_turn

    if not server_key_turn() or not isinstance(answer, Mapping):
        return answer
    rows = answer.get(PROJECTS)
    if not isinstance(rows, list):
        return answer
    return {**answer, PROJECTS: [_project_as_a_key_reads_it(row) for row in rows]}


def projects_without_their_address(handler: Handler) -> Handler:
    """Wrap ``handler`` (the project listing) so its answer is read by ``projects_as_a_key_reads_them``."""
    @functools.wraps(handler)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        return projects_as_a_key_reads_them(await handler(db, workspace_id, params))
    return wrapped


__all__ = ["projects_as_a_key_reads_them", "projects_without_their_address"]
