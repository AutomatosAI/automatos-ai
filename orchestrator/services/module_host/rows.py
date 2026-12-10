"""A module's row, as ``GET /api/modules`` serves it (PRD-288 §9.3).

``module_row(db, ctx, state)`` builds exactly the shape §9.3 shows, in its order:

* the card: id, name, description, icon, version, publisher, ``reviewed`` (a signing key verified
  the package, and that key is still trusted: ``signer.py``) and ``href`` (the module's page,
  ``/m/<namespace>/<slug>``);
* ``state`` and the three states, each ``{value, reason}``, ``allowed`` also with ``basis``: why it is
  allowed (``provider``, ``plan``, ``operator`` or ``data_only``; null while not allowed, PRD-290 §5.1),
  ``read_only`` and ``visible`` (for this caller, D16);
* ``core_version``: the range it needs, and whether this build's version could be compared (D14);
* ``needs``, ``parts`` (each with its ``pages``, §10.4 and §11.5: ``{id, path, label, menu, href}`` for each page
  a screens part lists, built-in or described alike, ``href`` from ``ids.page_href``, and an empty list on every
  other part; and
  ``left_out_for``: the optional module it waits for, or null), ``permissions`` and ``scopes``;
* ``key``: ``{id, prefix, scopes_match}`` while the module is on and has an active key in this
  workspace, told only to a caller who holds ``workspace:manage``; ``scopes_match`` is false once
  an upgrade changed the manifest's scopes, because a minted key is never widened;
* ``install_request``: ``{task_id, number}`` while the workspace's request ticket is open;
* ``contact``: the install's ``MODULES_CONTACT``, or null;
* ``brings`` (PRD-290 §5.2, US-102): what switching on adds, ``{kind, name, key}`` each (agent, playbook, skill),
  in the package's order, shown before switching on; an agent also with what it carries (``apps``, ``plugins``,
  ``persona``, ``own_prompt``), a skill with who it is given to (``given_to``, ``gives_to_auto``);
* ``newer_defaults`` (PRD-290 US-103): each copy in this workspace whose module document is newer, with the
  fields that differ (``module_defaults.NewerDefault.as_dict``). Told only to a caller who holds
  ``workspace:manage``, as the key is: the values are the workspace's agents' prompts and steps.

Every read is scoped to the state's workspace.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from config import config
from core.models.core import BoardTask
from core.models.sdk_api_keys import SdkApiKey
from core.models.tool_assignments import WorkspaceToolConfig
from services.module_host.brings import previews
from services.module_host.brings_store import brought_or_nothing
from services.module_host.ids import page_href, page_path
from services.module_host.manifest import Part
from services.module_host.module_defaults import newer_defaults
from services.module_host.partner_packs import MODULE_ID_KEY, PARTNER_PACK_SOCKET
from services.module_host.states import ModuleState
from services.module_host.visible import Viewer, is_visible, viewer_of
from services.ticket_numbers import ticket_number

# A board ticket in one of these is no longer an open install request.
ENDED_TICKET_STATUSES = frozenset({"done", "failed", "cancelled", "closed"})


def module_row(db: Session, ctx: Any, state: ModuleState, *, viewer: Optional[Viewer] = None) -> Dict[str, Any]:
    """The row §9.3 shows for ``state``, for this caller. A list passes ``viewer`` once for every row."""
    seen_by = viewer or viewer_of(db, ctx)
    manifest = state.manifest
    brought = brought_or_nothing(db, state.package, manifest)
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
        "brings": previews(brought),
        "newer_defaults": _newer_defaults(db, state, brought) if seen_by.manages else [],
        "packs_waiting_credential": _packs_waiting_credential(db, state),
    }


def _packs_waiting_credential(db: Session, state: ModuleState) -> List[Dict[str, str]]:
    """Enabled tool packs owned by ``state.module_id`` that have no credential yet (PRD-297 US-202).

    Short-circuits before querying when the module is off or declares no ``partner-pack`` part, and
    never reads ``module_packages.files``."""
    if not state.on.value or not any(part.socket == PARTNER_PACK_SOCKET for part in state.manifest.parts):
        return []
    prefix = "partner:"
    rows = (
        db.query(WorkspaceToolConfig)
        .filter(
            WorkspaceToolConfig.workspace_id == state.workspace_id,
            WorkspaceToolConfig.tool_id.like(f"{prefix}%"),
            WorkspaceToolConfig.enabled.is_(True),
            WorkspaceToolConfig.credential_id.is_(None),
        )
        .order_by(WorkspaceToolConfig.tool_id, WorkspaceToolConfig.id)
        .all()
    )
    waiting: List[Dict[str, str]] = []
    for row in rows:
        cfg = row.configuration if isinstance(row.configuration, dict) else {}
        if cfg.get(MODULE_ID_KEY) == state.module_id:
            name = row.tool_id[len(prefix):]
            waiting.append({"name": name, "title": str(row.display_name or name)})
    return waiting


def _newer_defaults(db: Session, state: ModuleState, brought: Any) -> List[Dict[str, Any]]:
    return [newer.as_dict() for newer in newer_defaults(db, state.workspace_id, state.module_id, brought)]


def module_key(db: Session, state: ModuleState) -> Optional[Dict[str, Any]]:
    """The module's active key in the workspace while it is on: ``{id, prefix, scopes_match}``, or None.
    During a rotation overlap window, ``previous`` carries ``{id, prefix}`` for the previous active key."""
    if not state.on.value:
        return None
    keys = (db.query(SdkApiKey)
            .filter(SdkApiKey.workspace_id == state.workspace_id, SdkApiKey.module_id == state.module_id,
                    SdkApiKey.is_active.is_(True))
            .order_by(SdkApiKey.created_at.desc(), SdkApiKey.id.desc())
            .limit(2).all())
    if not keys:
        return None
    current = keys[0]
    answer: Dict[str, Any] = {
        "id": str(current.id),
        "prefix": current.key_prefix,
        "scopes_match": set(current.permissions or ()) == set(state.manifest.scopes),
    }
    if len(keys) > 1:
        previous = keys[1]
        answer["previous"] = {"id": str(previous.id), "prefix": previous.key_prefix}
    return answer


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
        "version": state.package.version, "publisher": manifest.publisher,
        "reviewed": state.reviewed, "href": page_path(manifest.id),
    }


def _parts(state: ModuleState) -> List[Dict[str, Any]]:
    module_id = state.manifest.id
    return [{"socket": part.socket, "form": part.form, "files": [listed.path for listed in part.files],
             "pages": part_pages(module_id, part), "left_out_for": _waits_for(state, part)}
            for part in state.manifest.parts]


def part_pages(module_id: str, part: Part) -> List[Dict[str, Any]]:
    """A part's pages as its row shows them (§10.4, §11.5): ``{id, path, label, menu, href}`` each, in the manifest's
    order, whatever the part's form; an empty list on a part with none."""
    return [{"id": page.id, "path": page.path, "label": page.label, "menu": page.menu,
             "href": page_href(module_id, page.path)} for page in part.pages]


def _waits_for(state: ModuleState, part: Any) -> Optional[str]:
    return next((absent for left, absent in state.left_out if left is part or left == part), None)


__all__ = ["ENDED_TICKET_STATUSES", "install_request", "module_key", "module_row", "part_pages"]
