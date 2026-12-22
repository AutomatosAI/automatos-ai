"""PRD-288 Wave 2 (§10.3, D29) — the gates on a built-in module's routes.

**The module's gate** (``module_gate``), put on every route of a built-in router when it is mounted
(``loader.mount_built_in_routes``), so it runs before anything the route declares:

* the caller is the one ``get_request_context_hybrid`` resolves: a signed-in member, a paired device, a session
  or the local operator. A server key never resolves there (it has a lane of its own, ``core.auth.server_key_gate``),
  so no built-in route is reachable with one; a context that says it is one is refused all the same (403);
* a context that spans every workspace (``admin_all_workspaces``) is refused (403): a module's routes work in one
  workspace, and the caller chooses one;
* the module must be present, allowed and on in the caller's workspace (``packages.package_of``,
  ``states.state_of``, read for that workspace only); otherwise 404, with a sentence saying the module is not on
  in this workspace, as for a page that is not there;
* while the module is read-only, GET, HEAD and OPTIONS pass and every other method is refused (403) with the
  reason.

**A route's permission gate** (``permission_gate``, what ``ModuleHost.permission`` returns): the caller's role in
the workspace, resolved as the workspace gate resolves it (``visible.caller_role``: the local operator and a super
admin are the owner; a server key and a caller with no role hold nothing), must hold ``<id>:<name>`` by the role
rule of D16 (``module_key_held``); otherwise 403 with a plain sentence. It carries the marker the authorization
sweep reads (``PERMISSION_MARKER_ATTR``, valued ``<id>:<name>``), so a mutating built-in route counts as gated.
Each gate it makes is also recorded, by identity, with its module's id and its name; ``gates_of(call)`` reads that
record, and the mount checks every route with it, so a function that merely carries the marker is no gate.
"""
from __future__ import annotations

import weakref
from typing import Any, Callable, Optional, Tuple

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.module_key_gate import READ_METHODS
from core.auth.super_admin import SUPER_ADMIN_ROLE
from core.auth.workspace_permission import PERMISSION_MARKER_ATTR
from core.database.database import get_db
from modules.policy.roles import module_key_held
from services.module_host.ids import KEY_SEPARATOR
from services.module_host.packages import package_of
from services.module_host.states import ModuleState, state_of
from services.module_host.visible import SERVER_KEY_LANE, caller_role

# Every permission gate ``permission_gate`` made, by the callable itself, with its module's id and its name. Weak
# keys: a gate no route holds any more leaves the record with it.
_GATES: "weakref.WeakKeyDictionary[Callable[..., Any], Tuple[str, str]]" = weakref.WeakKeyDictionary()

NOT_ON = "The module {module} is not on in this workspace."
READ_ONLY = "The module {module} is read-only in this workspace: it may be read, and nothing changed. {reason}"
SERVER_KEY = "A server key cannot reach a module's own routes: sign in as a member of this workspace."
PERMISSION_DENIED = "Your role in this workspace does not hold {key}, which this needs."
WORKSPACE_MISMATCH = "Access denied: workspace mismatch"
ALL_WORKSPACES = "A module's routes work in one workspace at a time: choose a workspace, then ask again."


def module_gate(module_id: str) -> Callable[..., RequestContext]:
    """The dependency every route of ``module_id``'s router runs first: no server key and no context spanning
    every workspace (403), present, allowed and on in the caller's workspace (404 otherwise), and only reads while
    read-only (403 otherwise)."""

    def _gate(request: Request, ctx: RequestContext = Depends(get_request_context_hybrid),
              db: Session = Depends(get_db)) -> RequestContext:
        if getattr(ctx, "auth_type", None) == SERVER_KEY_LANE:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=SERVER_KEY)
        if getattr(ctx, "admin_all_workspaces", False):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=ALL_WORKSPACES)
        state = _state(db, ctx, module_id)
        if state is None or not (state.present.value and state.allowed.value and state.on.value):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=NOT_ON.format(module=module_id))
        if state.read_only and request.method.upper() not in READ_METHODS:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN,
                                detail=READ_ONLY.format(module=module_id, reason=state.read_only_reason).strip())
        return ctx

    _gate.__name__ = f"built_in_module_gate_{_safe(module_id)}"
    return _gate


def permission_gate(module_id: str, name: str) -> Callable[..., RequestContext]:
    """The dependency a built-in route declares: 403 unless the caller's role holds ``<module_id>:<name>``."""
    key = f"{module_id}{KEY_SEPARATOR}{name}"

    def _dep(request: Request, ctx: RequestContext = Depends(get_request_context_hybrid),
             db: Session = Depends(get_db)) -> RequestContext:
        if _other_workspace(request, ctx):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=WORKSPACE_MISMATCH)
        if module_key_held(caller_role(db, ctx), key):
            return ctx
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=PERMISSION_DENIED.format(key=key))

    setattr(_dep, PERMISSION_MARKER_ATTR, key)
    _dep.__name__ = f"built_in_permission_{_safe(key)}"
    _GATES[_dep] = (module_id, name)
    return _dep


def gates_of(call: Any) -> Optional[Tuple[str, str]]:
    """``(module_id, name)`` when ``call`` is itself a gate ``permission_gate`` made; None for anything else,
    whatever attributes it carries."""
    try:
        return _GATES.get(call)
    except TypeError:  # not weakly referenceable or not hashable, so never a gate made here
        return None


def _state(db: Session, ctx: Any, module_id: str) -> Optional[ModuleState]:
    """The module's state in the caller's workspace; None when there is no workspace or no package."""
    workspace_id = getattr(ctx, "workspace_id", None)
    package = package_of(db, module_id) if workspace_id is not None else None
    return state_of(db, workspace_id, package) if package is not None else None


def _other_workspace(request: Request, ctx: Any) -> bool:
    """A ``workspace_id`` path parameter naming another workspace than the caller's, as the workspace gate
    refuses it (a super admin excepted)."""
    path_ws = request.path_params.get("workspace_id") if request.path_params else None
    user = getattr(ctx, "user", None)
    if not path_ws or getattr(user, "system_role", None) == SUPER_ADMIN_ROLE:
        return False
    return getattr(ctx, "workspace_id", None) is not None and str(path_ws) != str(ctx.workspace_id)


def _safe(text: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in text)


__all__ = [
    "ALL_WORKSPACES", "NOT_ON", "PERMISSION_DENIED", "READ_ONLY", "SERVER_KEY", "gates_of", "module_gate",
    "permission_gate",
]
