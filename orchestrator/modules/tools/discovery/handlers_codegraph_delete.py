"""PRD-299 Wave 4: ``platform_codegraph_delete_project``, the platform action that deletes an indexed code project.

It calls the function ``DELETE /api/code-graph/projects/{project_id}`` calls
(``CodeGraphService.delete_project(project_id, workspace_id)``), with the project named by its name in the caller's
workspace: the row ``codegraph_delete_key_writes.project_row`` finds, the one a key's rule checked and the card named
(of two projects of one name, the most recently indexed, as the other code graph tools pick). The project goes with
everything indexed from it. The registry asks for confirmation of every caller; on a server key's turn the call
meets its rule again and is answered as a key reads it (``codegraph_delete_key_writes``).
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict
from uuid import UUID

from sqlalchemy.orm import Session

from modules.tools.discovery.codegraph_delete_key_writes import held_to_the_keys_rule, project_row

logger = logging.getLogger(__name__)

PROJECT_REQUIRED = "project is required"
NOT_FOUND = "Project '{project}' not found"  # the code graph handlers' own words
DELETE_FAILED = "The code project could not be deleted. Try again later."


async def _deleted(service: Any, project_id: int, workspace_id: str) -> Dict[str, Any]:
    """The delete, on a thread: it can wait long for a lock that an index run holds, and the event loop goes on.
    A call that is cancelled ends after the delete, which uses the caller's session until then."""
    deleting = asyncio.ensure_future(asyncio.to_thread(service.delete_project, project_id, workspace_id=workspace_id))
    try:
        return await asyncio.shield(deleting)
    except asyncio.CancelledError:
        await asyncio.wait({deleting})
        raise


@held_to_the_keys_rule  # PRD-299: a server key's call meets its rule again; no stored address, no raw failure
async def codegraph_delete_project(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Delete an indexed code project of this workspace, named by its name, and everything indexed from it."""
    from modules.tools.discovery.handlers_codegraph import _service

    raw = params.get("project")
    project = raw.strip() if isinstance(raw, str) else ""
    if not project:
        return {"success": False, "error": PROJECT_REQUIRED}
    try:
        service = _service(db)
        found = project_row(db, workspace_id, project)
        if found is None:
            return {"success": False, "error": NOT_FOUND.format(project=project)}
        result = await _deleted(service, found.id, str(workspace_id))
    except ValueError:
        logger.info("codegraph_delete_project: project '%s' was gone before it was deleted", project)
        return {"success": False, "error": NOT_FOUND.format(project=project)}
    except Exception:
        logger.exception("codegraph_delete_project failed for '%s' in workspace %s", project, workspace_id)
        return {"success": False, "error": DELETE_FAILED}
    return {"success": True, **(result if isinstance(result, dict) else {})}


__all__ = ["DELETE_FAILED", "NOT_FOUND", "PROJECT_REQUIRED", "codegraph_delete_project"]
