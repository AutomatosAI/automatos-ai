"""A module's row, as ``GET /api/modules`` serves it (PRD-288 §9.3).

``module_row(db, ctx, state)`` builds exactly the shape §9.3 shows, in its order:

* the card: id, name, description, icon, version, publisher, ``reviewed`` (a signing key verified
  the package) and ``href`` (the module's page, ``/m/<namespace>/<slug>``);
* ``state`` and the three states, each ``{value, reason}``, ``read_only`` and ``visible`` (for this
  caller, D16);
* ``core_version``: the range it needs, and whether this build's version could be compared (D14);
* ``needs``, ``parts`` (each with ``left_out_for``: the optional module it waits for, or null),
  ``permissions`` and ``scopes``;
* ``key``: ``{id, prefix, scopes_match}`` while the module is on and has an active key in this
  workspace, told only to a caller who holds ``workspace:manage``; ``scopes_match`` is false once
  an upgrade changed the manifest's scopes, because a minted key is never widened;
* ``install_request``: ``{task_id, number}`` while the workspace's request ticket is open;
* ``contact``: the install's ``MODULES_CONTACT``, or null.

Every read is scoped to the state's workspace.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

from sqlalchemy.orm import Session

from config import config
from core.models.core import BoardTask
from core.models.sdk_api_keys import SdkApiKey
from services.module_host.ids import page_path
from services.module_host.states import ModuleState
from services.module_host.visible import Viewer, is_visible, viewer_of
from services.ticket_numbers import ticket_number

# A board ticket in one of these is no longer an open install request.
ENDED_TICKET_STATUSES = frozenset({"done", "failed", "cancelled", "closed"})


def module_row(db: Session, ctx: Any, state: ModuleState, *, viewer: Optional[Viewer] = None) -> Dict[str, Any]:
    """The row §9.3 shows for ``state``, for this caller. A list passes ``viewer`` once for every row."""
    seen_by = viewer or viewer_of(db, ctx)
    manifest = state.manifest
    return {
        **_card(state),
        "state": state.state,
        "present": state.present.as_dict(),
        "allowed": state.allowed.as_dict(),
        "on": state.on.as_dict(),
        "read_only": state.read_only,
        "visible": is_visible(state, seen_by.role),
        "core_version": {"needs": manifest.core_range, "known": state.core_version.known},
        "needs": {"modules": list(manifest.hard_needs), "optional": list(manifest.optional_needs)},
        "parts": _parts(state),
        "permissions": list(manifest.permissions),
        "scopes": list(manifest.scopes),
        "key": module_key(db, state) if seen_by.manages else None,
        "install_request": install_request(db, state),
        "contact": config.MODULES_CONTACT or None,
    }


def module_key(db: Session, state: ModuleState) -> Optional[Dict[str, Any]]:
    """The module's active key in the workspace while it is on: ``{id, prefix, scopes_match}``, or None."""
    if not state.on.value:
        return None
    key = (db.query(SdkApiKey)
           .filter(SdkApiKey.workspace_id == state.workspace_id, SdkApiKey.module_id == state.module_id,
                   SdkApiKey.is_active.is_(True))
           .order_by(SdkApiKey.created_at.desc()).first())
    if key is None:
        return None
    return {"id": str(key.id), "prefix": key.key_prefix,
            "scopes_match": set(key.permissions or ()) == set(state.manifest.scopes)}


def install_request(db: Session, state: ModuleState) -> Optional[Dict[str, Any]]:
    """The workspace's open install request for the module: ``{task_id, number}``, or None."""
    task_id = getattr(state.choice, "install_request_task_id", None)
    if task_id is None:
        return None
    task = (db.query(BoardTask)
            .filter(BoardTask.id == task_id, BoardTask.workspace_id == state.workspace_id).first())
    if task is None or task.status in ENDED_TICKET_STATUSES:
        return None
    return {"task_id": task.id, "number": ticket_number(db, task)}


def _card(state: ModuleState) -> Dict[str, Any]:
    manifest = state.manifest
    return {
        "id": manifest.id, "name": manifest.name, "description": manifest.description, "icon": manifest.icon,
        "version": state.package.version, "publisher": publisher_name(manifest.publisher),
        "reviewed": state.package.signed_key_id is not None, "href": page_path(manifest.id),
    }


def _parts(state: ModuleState) -> List[Dict[str, Any]]:
    return [{"socket": part.socket, "form": part.form, "files": [listed.path for listed in part.files],
             "left_out_for": _waits_for(state, part)} for part in state.manifest.parts]


def _waits_for(state: ModuleState, part: Any) -> Optional[str]:
    return next((absent for left, absent in state.left_out if left is part or left == part), None)


def publisher_name(publisher: Any) -> Optional[str]:
    """The publisher's name, whether the manifest keeps the envelope's object or only the name."""
    if isinstance(publisher, Mapping):
        name = publisher.get("name")
        return name if isinstance(name, str) else None
    return publisher if isinstance(publisher, str) else None


__all__ = ["ENDED_TICKET_STATUSES", "install_request", "module_key", "module_row", "publisher_name"]
