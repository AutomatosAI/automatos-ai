"""PRD-316 §5: the change tool is offered only where an Executor is connected.

The ``changes`` action category joins the hidden categories (``hidden_categories``: off means invisible) while the
workspace has no Executor whose key still works. The tool itself refuses there too, as the second wall. A read that
fails hides it: a gate that cannot decide must deny. The read runs inside a SAVEPOINT, so a failure never spoils the
turn's transaction.
"""
from __future__ import annotations

import logging
from typing import Any, Tuple

from modules.tools.discovery.module_categories import session_of

logger = logging.getLogger(__name__)

CHANGES_ACTION_CATEGORY = "changes"
HIDDEN: Tuple[str, ...] = (CHANGES_ACTION_CATEGORY,)
SHOWN: Tuple[str, ...] = ()
READ_FAILED_LOG = "[changes] whether workspace %s has an Executor could not be read; its change tool is hidden"


def all_change_categories() -> Tuple[str, ...]:
    """What a workspace that cannot be read is not shown."""
    return HIDDEN


def change_categories_hidden(workspace: Any, db: Any = None) -> Tuple[str, ...]:
    """``("changes",)`` while no Executor is connected to ``workspace`` (a ``Workspace`` row, or None), else ``()``."""
    session = db if db is not None else session_of(workspace)
    if workspace is None or session is None:
        return HIDDEN
    from services.changes.executors import active_executors
    from services.changes.records import utc_now

    try:
        with session.begin_nested():
            return SHOWN if active_executors(session, workspace.id, now=utc_now()) else HIDDEN
    except Exception:  # noqa: BLE001 -- a gate that cannot decide must deny
        logger.exception(READ_FAILED_LOG, getattr(workspace, "id", None))
        return HIDDEN


__all__ = ["CHANGES_ACTION_CATEGORY", "all_change_categories", "change_categories_hidden"]
