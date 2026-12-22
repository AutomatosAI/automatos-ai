"""PRD-299 Wave 4 (the code graph): ``platform_codegraph_delete_project``, under ``codegraph:write``.

Deleting a code project removes the project and everything indexed from it (its symbols, relationships, call graph
and file list), as ``DELETE /api/code-graph/projects/{project_id}`` does. It cannot be undone, so the registry asks
for confirmation of every caller, and on a server key's turn the call waits for a person. Before anyone is asked
the call is put to ``key_rule`` (run by ``key_pre_ask``), and the handler holds the same rule again on the run after
the yes (``held_to_the_keys_rule``), as the world may have changed:

- ``project`` is text of at most 255 characters (``codegraph_projects.name``) and names a project of the key's
  workspace; another workspace's project answers as one that does not exist (the code graph handlers' own words),
  and nobody is asked;
- a project being indexed now is refused: deleting it under a running index leaves half-written rows.

The card names the code project by its name and says it is deleted with everything indexed from it
(``card_targets``), on every turn: never its stored address. A project the call names that the workspace does not
have is never asked about (F091).

On a key's turn the answer never carries a project's stored address, and a run that does not succeed reads one
fixed sentence (``RUN_FAILED``). Every other turn reads the handler's answer as it is.
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Tuple

from starlette.concurrency import run_in_threadpool

from modules.tools.discovery.codegraph_key_view import SOURCE_ADDRESS
from modules.tools.discovery.codegraph_key_writes import (
    BEING_INDEXED,
    INDEXING,
    NAME_TOO_LONG,
    NOT_FOUND,
    PROJECT_NAME_MAX,
    PROJECT_REQUIRED,
)

logger = logging.getLogger(__name__)

Handler = Callable[..., Awaitable[Dict[str, Any]]]
Targets = Tuple[List[Any], List[Any]]

DELETE = "platform_codegraph_delete_project"
PROJECT = "project"
CODE_PROJECT = "code project"
DELETE_CALLED = "code project, to be deleted with everything indexed from it"
RULE_UNREAD = "The code project could not be checked just now, so nothing was asked. Try again later."
RUN_FAILED = "The code project could not be deleted. Its reason is not given to a server key."
# A workspace may hold two projects of one name: the most recently indexed is the one the rule, the card and the
# delete all act on (the order ``CodeGraphService.list_projects`` gives), and of two indexed together the newer row.
_PROJECT_ROW = ("SELECT id, status FROM codegraph_projects "
                "WHERE name = :name AND workspace_id = CAST(:ws AS uuid) "
                "ORDER BY last_indexed DESC NULLS LAST, id DESC LIMIT 1")


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


def _on_a_keys_turn() -> bool:
    from core.security.surface import server_key_turn

    return server_key_turn()


def project_said(params: Mapping[str, Any]) -> Any:
    """The project a call names: its stripped text, or the value as sent when it is not text."""
    value = params.get(PROJECT)
    return value.strip() if isinstance(value, str) else value


def project_row(db: Any, workspace_id: Any, project: str) -> Optional[Any]:
    """The workspace's project named ``project`` (its id and status), or None: the one row the key's rule checks,
    the card names and the handler deletes."""
    from sqlalchemy import text

    return db.execute(text(_PROJECT_ROW), {"name": project, "ws": str(workspace_id)}).first()


def _input_refusal(project: Any) -> Optional[str]:
    """Why the call's own ``project`` is refused, or None."""
    if not isinstance(project, str) or not project:
        return PROJECT_REQUIRED
    if len(project) > PROJECT_NAME_MAX:
        return NAME_TOO_LONG
    return None


def _refusal(db: Any, workspace_id: Any, params: Mapping[str, Any]) -> Optional[str]:
    """Why a key's delete is refused: its project's name, a project the workspace does not have, or one being
    indexed now."""
    project = project_said(params)
    said = _input_refusal(project)
    if said is not None:
        return said
    row = project_row(db, workspace_id, project)
    if row is None:
        return NOT_FOUND.format(project=project)
    if row.status == INDEXING:
        return BEING_INDEXED.format(project=project)
    return None


async def key_rule(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """PRD-299 Wave 4: the rule a key's code project delete meets before anyone is asked, and again before it
    runs. None when the call may go on; otherwise its refusal. Reads only the key's workspace's projects; fails
    closed."""
    if action != DELETE:
        return _failed(RULE_UNREAD)
    try:
        said = await run_in_threadpool(_refusal, db, workspace_id, dict(params or {}))
    except Exception:
        logger.exception("[codegraph-delete-key-rule] could not check a key's delete for workspace %s", workspace_id)
        return _failed(RULE_UNREAD)
    return _failed(said) if said is not None else None


def card_targets(db: Any, workspace_id: Any, params: Mapping[str, Any]) -> Targets:
    """``(found, missing)`` for a delete's card, on every turn: the code project by its name, and what happens to
    it; a project the workspace does not have is missing, so nobody is asked about it."""
    from modules.tools.execution.subject_targets import NAME_CHARS, Target

    project = project_said(params)
    if _input_refusal(project) is not None:
        return [], []
    if project_row(db, workspace_id, project) is None:
        return [], [Target(PROJECT, project[:NAME_CHARS], CODE_PROJECT, why=NOT_FOUND.format(project=project))]
    return [Target(PROJECT, project, CODE_PROJECT, project[:NAME_CHARS], DELETE_CALLED)], []


def answer_as_a_key_reads_it(answer: Any) -> Any:
    """A delete's answer as a key reads it: without a stored address, and a run that did not succeed as
    ``RUN_FAILED``. Pure: a new dict."""
    if not isinstance(answer, Mapping) or answer.get("success") is not True:
        return _failed(RUN_FAILED)
    return {key: value for key, value in answer.items() if key != SOURCE_ADDRESS}


def held_to_the_keys_rule(handler: Handler) -> Handler:
    """Wrap the delete's handler so that, on a server key's turn, the call meets ``key_rule`` again before it runs
    and its answer is read by ``answer_as_a_key_reads_it``. Any other turn runs the handler as it is."""
    @functools.wraps(handler)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        if not _on_a_keys_turn():
            return await handler(db, workspace_id, params)
        refusal = await key_rule(db, workspace_id, DELETE, params)
        if refusal is not None:
            return refusal
        return answer_as_a_key_reads_it(await handler(db, workspace_id, params))
    return wrapped


__all__ = ["DELETE", "DELETE_CALLED", "RULE_UNREAD", "RUN_FAILED", "answer_as_a_key_reads_it", "card_targets",
           "held_to_the_keys_rule", "key_rule", "project_row", "project_said"]
