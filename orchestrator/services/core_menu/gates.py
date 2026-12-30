"""PRD-288 US-105 (§9.4): who sees which of core's menu entries, decided by core.

The rules the browser applied until now (``lib/auth-edition.ts``, ``lib/nav-exposure.ts`` and the
role gates in ``lib/studio-menu.ts``), with the same results:

* Team needs an edition several people share (``multi_person``) and a plan that does not hide it.
* Analytics needs a plan that does not hide it.
* Workspace Admin needs the edition's all-workspaces console (``all_workspaces_admin``, the hosted
  edition's alone) and a system admin (``caller_is_admin``).
* Settings needs nothing: every member has at least its You group (PRD-293 §4.4).
* Rooms (PRD-289) needs the install to have rooms switched on (``config.ROOMS_ENABLED``), in every
  edition: while they are off, every ``/api/rooms`` route answers 404, so the menu does not offer it.
* Dashboards (PRD-300) needs the install to have dashboards switched on (``config.DASHBOARDS_ENABLED``), in
  every edition, for the same reason.

A plan hides an entry only when its exposure's ``nav`` says ``false`` for the entry's key; a key
it does not mention hides nothing. The local and enterprise exposure profiles are unrestricted, so
nothing is plan-hidden there. No edition is compared: each rule asks ``core.editions`` for a
capability (``tests/test_prd277_no_raw_edition_checks.py``).
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, FrozenSet, Mapping

from sqlalchemy.orm import Session

from config import config
from core import editions
from core.auth.dependencies import RequestContext
from core.auth.roles import caller_is_admin
from core.models.workspaces import Workspace
from services.core_menu.entries import (
    NEED_ALL_WORKSPACES_ADMIN,
    NEED_DASHBOARDS,
    NEED_PDLC,
    NEED_ROOMS,
    NEED_SEVERAL_PEOPLE,
    NEED_SYSTEM_ADMIN,
    MenuEntry,
)
from services.plan_tiers import exposure_for_workspace


class WorkspaceNotFound(LookupError):
    """The caller's workspace has no row, so its plan cannot be read."""


@dataclass(frozen=True)
class MenuAccess:
    """What the caller and their workspace hold, as the menu's rules read it."""

    system_admin: bool
    several_people: bool
    all_workspaces_admin: bool
    hidden_by_plan: FrozenSet[str]
    rooms: bool
    dashboards: bool
    pdlc: bool = False


_NEED_CHECKS: Mapping[str, Callable[[MenuAccess], bool]] = MappingProxyType({
    NEED_SEVERAL_PEOPLE: lambda access: access.several_people,
    NEED_ALL_WORKSPACES_ADMIN: lambda access: access.all_workspaces_admin,
    NEED_SYSTEM_ADMIN: lambda access: access.system_admin,
    NEED_ROOMS: lambda access: access.rooms,
    NEED_DASHBOARDS: lambda access: access.dashboards,
    NEED_PDLC: lambda access: access.pdlc,
})


def _pdlc_enabled_for_menu(db: Session, workspace: Any) -> bool:
    if isinstance(db, Session):
        from services.pdlc.prove_pr import is_pdlc_enabled

        return bool(is_pdlc_enabled(db, workspace.id))
    ws_settings = getattr(workspace, "settings", None)
    return isinstance(ws_settings, Mapping) and ws_settings.get("pdlc_enabled") is True


def hidden_nav_keys(exposure: Mapping[str, Any]) -> FrozenSet[str]:
    """The exposure ``nav`` keys a plan explicitly hides: those whose value is ``False``, no other."""
    nav = exposure.get("nav") or {}
    return frozenset(key for key, shown in nav.items() if shown is False)


def menu_access(db: Session, ctx: RequestContext) -> MenuAccess:
    """What ``ctx``'s caller holds in ``ctx``'s own workspace: never another workspace's plan.

    Raises ``WorkspaceNotFound`` when the workspace has no row.
    """
    workspace = db.get(Workspace, ctx.workspace_id)
    if workspace is None:
        raise WorkspaceNotFound(str(ctx.workspace_id))
    capabilities = editions.current()
    return MenuAccess(
        system_admin=caller_is_admin(ctx.user),
        several_people=capabilities.multi_person,
        all_workspaces_admin=capabilities.all_workspaces_admin,
        hidden_by_plan=hidden_nav_keys(exposure_for_workspace(workspace)),
        rooms=bool(config.ROOMS_ENABLED),
        dashboards=bool(config.DASHBOARDS_ENABLED),
        pdlc=_pdlc_enabled_for_menu(db, workspace),
    )


def entry_visible(entry: MenuEntry, access: MenuAccess) -> bool:
    """Whether the caller sees ``entry``: no plan hides it and the caller holds everything it needs."""
    if entry.plan_key is not None and entry.plan_key in access.hidden_by_plan:
        return False
    return all(_NEED_CHECKS[need](access) for need in entry.needs)
