"""PRD-290 §5.3 (US-104): a module's tools are offered only while a module is on in the workspace.

The ``modules`` action category (the record tools of ``actions_module_records.py`` and the page tools of
``actions_module_pages.py``) joins the hidden categories (PRD-251B US-B106: off means invisible) while no module
is present, allowed and on in the workspace (``access.is_on_here``; read-only counts as on). Each tool still
refuses a call for a module that is not on in the workspace, as the second wall.

A read that fails hides the category: a gate that cannot decide must deny. The read runs inside a SAVEPOINT on
the caller's session, so a failure never spoils the turn's transaction.
"""
from __future__ import annotations

import logging
from typing import Any, Tuple

logger = logging.getLogger(__name__)

MODULES_ACTION_CATEGORY = "modules"
HIDDEN: Tuple[str, ...] = (MODULES_ACTION_CATEGORY,)
SHOWN: Tuple[str, ...] = ()
READ_FAILED_LOG = "[modules] whether a module is on in workspace %s could not be read; its module tools are hidden"


def all_module_categories() -> Tuple[str, ...]:
    """What a workspace that cannot be read is not shown of the modules."""
    return HIDDEN


def a_module_is_on(db: Any, workspace_id: Any) -> bool:
    """Whether any module is present, allowed and on in ``workspace_id`` (read-only counts)."""
    from core.models.module_host import WorkspaceModule
    from services.module_host.records.access import is_on_here
    from services.module_host.states import states_for_workspace

    switched_on = (db.query(WorkspaceModule.module_id)
                   .filter(WorkspaceModule.workspace_id == workspace_id, WorkspaceModule.is_on.is_(True))
                   .first())
    if switched_on is None:
        return False
    return any(is_on_here(state) for state in states_for_workspace(db, workspace_id))


def module_categories_hidden(workspace: Any, db: Any = None) -> Tuple[str, ...]:
    """``("modules",)`` while no module is on in ``workspace`` (a ``Workspace`` row, or None), else ``()``; read
    through ``db``, else the row's own session. No workspace, no session or a failed read hides it."""
    session = db if db is not None else session_of(workspace)
    if workspace is None or session is None:
        return HIDDEN
    try:
        with session.begin_nested():
            on = a_module_is_on(session, workspace.id)
    except Exception:  # noqa: BLE001 -- a gate that cannot decide must deny
        logger.exception(READ_FAILED_LOG, getattr(workspace, "id", None))
        return HIDDEN
    return SHOWN if on else HIDDEN


def session_of(workspace: Any) -> Any:
    """The session a ``Workspace`` row belongs to, or None."""
    if workspace is None:
        return None
    from sqlalchemy.orm import object_session

    try:
        return object_session(workspace)
    except Exception:  # noqa: BLE001 -- not a mapped row: no session, so the category stays hidden
        logger.debug("[modules] %r is not a mapped row; its module tools are hidden", workspace)
        return None


__all__ = ["MODULES_ACTION_CATEGORY", "a_module_is_on", "all_module_categories", "module_categories_hidden", "session_of"]
