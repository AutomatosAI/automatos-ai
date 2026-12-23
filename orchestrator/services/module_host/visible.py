"""Who sees a module (PRD-288 §4.4, §9.3, D16; US-103).

A person sees a module only when it is present, allowed and on in their workspace, and their role
holds one of its permission keys (``modules.policy.roles.module_key_held``). The caller's role is
resolved as the workspace gate resolves it (``core.auth.workspace_permission``): the local
edition's anonymous operator and a super admin are the owner; a server key, and a caller with no
role in the workspace, hold no key.

``visible_modules(db, ctx)`` is the list the menu draws (§9.4): the modules this caller may see, by
name, each with its pages (§10.4, §11.5): every page of every part that is not left out, built-in or described
alike, in the manifest's order (``shown_pages``). A part left out while an optional module is absent is a part the module runs without, so its
pages have no menu entry; its row still lists them.

``viewer_of`` is what a module's row needs to know about its caller: the role, and whether they manage the
workspace (``workspace:manage``), who alone are told a module's key.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

from sqlalchemy.orm import Session

from core.auth.dependencies import RequestContext
from core.auth.super_admin import SUPER_ADMIN_ROLE
from core.auth.workspace_permission import resolve_workspace_role, workspace_permission_granted
from modules.policy.roles import WorkspaceRole, module_key_held
from services.module_host.ids import page_path
from services.module_host.manifest import Manifest, Page
from services.module_host.states import ModuleState, states_for_workspace

MANAGE_PERMISSION = "workspace:manage"
SERVER_KEY_LANE = "sdk_key"
OPERATOR_LANE = "anonymous"


@dataclass(frozen=True)
class Viewer:
    """The caller, as a module's row needs them: their workspace role (or None) and whether they manage it."""

    role: Optional[str]
    manages: bool


@dataclass(frozen=True)
class VisibleModule:
    """A module this caller may see, as the menu draws it, with the pages its menu section may offer (§10.4)."""

    id: str
    name: str
    description: str
    icon: str
    version: str
    href: str
    read_only: bool
    pages: Tuple[Page, ...] = ()


def caller_role(db: Session, ctx: Any) -> Optional[str]:
    """The caller's role in its workspace: the operator and a super admin are owner; a key has none."""
    user = getattr(ctx, "user", None)
    if user is None or getattr(ctx, "workspace_id", None) is None:
        return None
    if getattr(user, "system_role", None) == SUPER_ADMIN_ROLE:
        return WorkspaceRole.OWNER.value
    auth_type = getattr(ctx, "auth_type", None)
    if auth_type == SERVER_KEY_LANE:
        return None
    if auth_type == OPERATOR_LANE:
        return WorkspaceRole.OWNER.value
    return resolve_workspace_role(db, ctx)


def viewer_of(db: Session, ctx: Any) -> Viewer:
    """The caller's role and whether they hold ``workspace:manage`` in their workspace."""
    return Viewer(role=caller_role(db, ctx), manages=workspace_permission_granted(db, ctx, MANAGE_PERMISSION))


def holds_a_key(role: Optional[str], manifest: Manifest) -> bool:
    """``role`` holds at least one of the module's permission keys (D16)."""
    return any(module_key_held(role, key) for key in manifest.permissions)


def is_visible(state: ModuleState, role: Optional[str]) -> bool:
    """Present, allowed and on in the workspace, and ``role`` holds one of its keys."""
    return state.present.value and state.allowed.value and state.on.value and holds_a_key(role, state.manifest)


def visible_modules(db: Session, ctx: RequestContext) -> Tuple[VisibleModule, ...]:
    """The modules this caller may see in its workspace, by name."""
    role = caller_role(db, ctx)
    if role is None:
        return ()
    shown = [visible_module(state) for state in states_for_workspace(db, ctx.workspace_id) if is_visible(state, role)]
    return tuple(sorted(shown, key=lambda module: (module.name.casefold(), module.id)))


def visible_module(state: ModuleState) -> VisibleModule:
    """``state``'s module as the menu draws it: its card, its own page, read-only or not, and ``shown_pages``."""
    manifest = state.manifest
    return VisibleModule(id=manifest.id, name=manifest.name, description=manifest.description or "",
                         icon=manifest.icon or "", version=state.package.version, href=page_path(manifest.id),
                         read_only=state.read_only, pages=shown_pages(state))


def shown_pages(state: ModuleState) -> Tuple[Page, ...]:
    """The module's pages, built-in and described, in the manifest's order, less those of a part left out (it waits
    for an absent optional module, §9.1)."""
    left_out = tuple(part for part, _absent in state.left_out)
    return tuple(page for part in state.manifest.parts if part not in left_out for page in part.pages)


__all__ = [
    "Viewer", "VisibleModule", "caller_role", "holds_a_key", "is_visible", "shown_pages", "viewer_of", "visible_module",
    "visible_modules",
]
