"""Module-page handlers for PlatformActionExecutor (PRD-288 D43).

Both tools call the module host's page service (``services.module_host.module_pages``), which runs the same
checks as the page routes: who may change a page, the lock, the catalogue and the module's own types. The
handlers add nothing to those rules. Who the call is made for comes from ``_driving_user_id``, which the
executor sets from the server's context and never from anything the model wrote. A refusal is returned as
``{"success": False, "error": sentence}``, never raised.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Mapping, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from core.auth import person as people
from modules.policy.roles import WorkspaceRole
from services.module_host.module_pages import PageCaller, PageProblem, read_page, save_page_version
from services.module_host.packages import package_of
from services.module_host.records.declared import declared_for
from services.module_host.records.store import type_view
from services.described_pages.catalogue import describe_catalogue

logger = logging.getLogger(__name__)

# What the person is told when the service fails in a way that has no sentence of its own.
NOT_READ = "The page could not be read just now, so nothing was changed. Try again in a moment."
NOT_SAVED = "The page could not be saved just now, so nothing was changed. Try again in a moment."
NEEDS_IDS = "Both module_id and page_id are required: the module's id and the page's id."
NEEDS_DOCUMENT = "document is required and must be the whole page document as an object."
NOTHING_SAVED = " Nothing was saved."
# The role a read is made with: this tool is not told who is asking, so it reads as a viewer.
READ_AS_ROLE = WorkspaceRole.VIEWER.value


def _refusal(sentence: str) -> Dict[str, Any]:
    """A refusal as the executor's callers read it."""
    return {"success": False, "error": sentence}


def _ids_of(params: Mapping[str, Any]) -> Optional[tuple]:
    """The module id and page id, each a non-empty string, or None."""
    module_id, page_id = params.get("module_id"), params.get("page_id")
    if isinstance(module_id, str) and module_id.strip() and isinstance(page_id, str) and page_id.strip():
        return module_id.strip(), page_id.strip()
    return None


def role_of_user(db: Session, workspace_id: UUID, user_id: Optional[int], super_admin: bool) -> Optional[str]:
    """The person's workspace role, resolved by ``users.id`` as ``resolve_workspace_role`` does for a request:
    the active member row's role, else owner by the workspace's legacy owner, else None. A platform super
    admin is an owner, as ``visible.caller_role`` treats one."""
    if super_admin:
        return WorkspaceRole.OWNER.value
    if user_id is None:
        return None
    person = people.by_user_pk(int(user_id))
    row = people.member_row(db, person, workspace_id)
    if row:
        return row[0]
    return WorkspaceRole.OWNER.value if people.owns_workspace(db, person, workspace_id) else None


def _types_and_actions(db: Session, module_id: str) -> Dict[str, Any]:
    """The module's record types (each through ``type_view``) and its actions, for the model to name."""
    package = package_of(db, module_id)
    declared = declared_for(package) if package is not None else None
    if declared is None:
        return {"record_types": [], "record_actions": []}
    return {
        "record_types": [type_view(record_type) for record_type in declared.types],
        "record_actions": [{"name": a.name, "label": a.label, "type": a.type} for a in declared.actions],
    }


async def read_module_page(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Read a module's page for Auto: the document, whether it can change, the catalogue, the types and actions."""
    ids = _ids_of(params)
    if ids is None:
        return _refusal(NEEDS_IDS)
    module_id, page_id = ids
    caller = PageCaller(workspace_id=workspace_id, user_id=None, role=READ_AS_ROLE)
    try:
        answer = read_page(db, caller, module_id, page_id)
        return {
            "success": True,
            "module_id": module_id,
            "page_id": page_id,
            "page": answer.get("page"),
            "document": answer.get("document"),
            "source": answer.get("source"),
            "locked": answer.get("locked"),
            "can_change": answer.get("can_change"),
            "waiting": answer.get("waiting"),
            "catalogue": describe_catalogue(),
            **_types_and_actions(db, module_id),
        }
    except PageProblem as problem:
        return _refusal(problem.message)
    except Exception as exc:
        logger.error("[module_pages] read failed: %s", exc, exc_info=True)
        return _refusal(NOT_READ)


def _saved_sentence(answer: Mapping[str, Any]) -> str:
    """One plain sentence on what the save did: shown now, or waiting for another manager."""
    if answer.get("waiting"):
        return "The new version of the page is saved and waits for another manager to approve it. Until then everyone sees the page as it was."
    return "The new version of the page is saved and shown now."


async def change_module_page(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Save the workspace's version of a module's page for the person the call is made for, and commit."""
    ids = _ids_of(params)
    if ids is None:
        return _refusal(NEEDS_IDS)
    document = params.get("document")
    if not isinstance(document, dict) or not document:
        return _refusal(NEEDS_DOCUMENT + NOTHING_SAVED)
    note = params.get("note")
    user_id = params.get("_driving_user_id")
    role = role_of_user(db, workspace_id, user_id, params.get("_driving_super_admin") is True)
    caller = PageCaller(workspace_id=workspace_id, user_id=user_id, role=role)
    try:
        answer = save_page_version(db, caller, ids[0], ids[1], document, note if isinstance(note, str) else None)
        db.commit()
        return {"success": True, "message": _saved_sentence(answer), "waiting": bool(answer.get("waiting")),
                "source": answer.get("source")}
    except PageProblem as problem:
        db.rollback()
        return _refusal(problem.message)
    except Exception as exc:
        db.rollback()
        logger.error("[module_pages] save failed: %s", exc, exc_info=True)
        return _refusal(NOT_SAVED)
