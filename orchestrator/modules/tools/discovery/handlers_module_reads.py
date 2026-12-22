"""Handlers of ``platform_list_modules`` and ``platform_get_module`` (PRD-299 wave 4).

Each row is ``services/module_host/rows.module_row``'s, the one ``GET /api/modules`` and ``GET /api/modules/{id}``
serve, built for a viewer passed in, never read from the call:

- on a key's turn (a server key's or a widget visitor's) the viewer holds no role;
- on every other turn it holds the role in this workspace of the person the call is made for (``_driving_user_id``,
  which the executor stamps on the call and never takes from it), or none when the call is made for nobody.

The viewer never manages the workspace, on any turn, so no row carries the module's key or ``newer_defaults``: the
Modules screen keeps them for its managers. A module id is checked (``services/module_host/ids.is_module_id``) before
anything is read. On a server key's turn each row is the one ``module_key_view`` gives.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional
from uuid import UUID

from fastapi.encoders import jsonable_encoder
from sqlalchemy.orm import Session

from modules.tools.discovery.module_key_view import (MODULES_UNREAD, NOT_A_MODULE_ID, UNKNOWN_MODULE,
                                                     row_as_a_key_reads)

logger = logging.getLogger(__name__)

MAX_MODULE_ID_CHARS = 200
TASKS_READ = "tasks:read"


def _turn() -> Dict[str, bool]:
    from core.security.surface import key_reads, keyed_turn, server_key_turn

    return {"keyed": keyed_turn(), "server_key": server_key_turn(), "reads_tasks": key_reads(TASKS_READ)}


def _role_of(db: Session, workspace_id: UUID, user_pk: Any) -> Optional[str]:
    """The role in ``workspace_id`` of the person with ``users.id`` ``user_pk``: their active member row's, else
    owner by the workspace's legacy owner, else None."""
    if not isinstance(user_pk, int) or isinstance(user_pk, bool):
        return None
    from core.auth import person as people
    from modules.policy.roles import WorkspaceRole

    person = people.by_user_pk(user_pk)
    row = people.member_row(db, person, workspace_id)
    if row:
        return row[0]
    return WorkspaceRole.OWNER.value if people.owns_workspace(db, person, workspace_id) else None


def _viewer(db: Session, workspace_id: UUID, params: Dict[str, Any], keyed: bool) -> Any:
    from services.module_host.visible import Viewer

    role = None if keyed else _role_of(db, workspace_id, params.get("_driving_user_id"))
    return Viewer(role=role, manages=False)


def _rows(db: Session, states: Any, viewer: Any, turn: Dict[str, bool]) -> list:
    from services.module_host.rows import module_row

    rows = jsonable_encoder([module_row(db, None, state, viewer=viewer) for state in states])
    return [row_as_a_key_reads(row, turn["reads_tasks"]) for row in rows] if turn["server_key"] else rows


async def list_module_rows(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Every module this install knows, with its states in this workspace, and the most modules one agent may
    work with."""
    from services.module_host.agent_modules import max_modules_per_agent
    from services.module_host.states import states_for_workspace

    turn = _turn()
    try:
        viewer = _viewer(db, workspace_id, params, turn["keyed"])
        rows = _rows(db, states_for_workspace(db, workspace_id), viewer, turn)
    except Exception:
        logger.exception("[modules] listing the modules for workspace %s failed", workspace_id)
        return {"success": False, "error": MODULES_UNREAD}
    return {"success": True, "modules": rows, "agent_max_modules": max_modules_per_agent()}


def _module_id(params: Dict[str, Any]) -> Optional[str]:
    from services.module_host.ids import is_module_id

    said = params.get("module_id")
    ok = isinstance(said, str) and len(said) <= MAX_MODULE_ID_CHARS and is_module_id(said)
    return said if ok else None


async def get_module_row(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """One module's row, with its states in this workspace; the route's sentence for a module the install does
    not know."""
    from services.module_host.states import state_for

    module_id = _module_id(params)
    if module_id is None:
        return {"success": False, "error": NOT_A_MODULE_ID.format(said=params.get("module_id"))}
    turn = _turn()
    try:
        state = state_for(db, workspace_id, module_id)
        if state is None:
            return {"success": False, "error": UNKNOWN_MODULE}
        row = _rows(db, (state,), _viewer(db, workspace_id, params, turn["keyed"]), turn)[0]
    except Exception:
        logger.exception("[modules] reading module %s for workspace %s failed", module_id, workspace_id)
        return {"success": False, "error": MODULES_UNREAD}
    return {"success": True, "module": row}


__all__ = ["get_module_row", "list_module_rows"]
