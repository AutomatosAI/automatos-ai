"""The gate a module's key meets on every request (PRD-288 §4.4, §9.3, D17; US-104).

A module's key is a server key (``ak_srv_``) whose ``module_id`` names its module. It reaches core
only through ``core.auth.hybrid._resolve_sdk_key_context``: the board's ``require_task_context`` and
``core.auth.server_key_gate`` (``require_workspace_permission_or_server_key`` and
``request_context_or_server_key``) both resolve every server key there, on a session of its own.
``module_key_gate`` runs there, once the key, its scope, its origin and its workspace have passed:

* a key with no ``module_id`` returns at once, with no query: every other key behaves as before;
* refused (403, with the reason) unless the module is known, allowed, present and on in the key's
  workspace;
* refused (403) when the key holds a scope its module's manifest no longer lists: a package replaced
  since the key was minted narrowed the scopes, and a key never holds more than its manifest lists. A
  key that holds fewer than the manifest now lists keeps working with what it has: a minted key is never
  widened. Rotating the module's key (or switching it off and on again) mints a key with the manifest's scopes;
* while the module is read-only, GET, HEAD and OPTIONS pass and every other method is refused (403,
  with the reason);
* a write that passes leaves one ``audit_logs`` row in the key's workspace before the route runs:
  ``actor_type`` ``module``, the module, the key, the method and the route's template (never the raw
  path, never the body). If that row cannot be written the write is refused (503, with a sentence
  that leaks nothing; the detail goes to the log): a module never writes unrecorded.

The widget plane (``api/widgets``) validates keys itself and has no read-only notion, and its session
token outlives a key's revocation, so a module's key is refused there outright
(``refuse_on_widget_plane``).

Imports of the module host are made inside the functions: this module is imported by
``core.auth.hybrid``, which loads before the services do.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from fastapi import HTTPException, Request, status
from sqlalchemy.orm import Session

from core.auth.scopes import AUDIT_READ
from core.route_tree import route_template

logger = logging.getLogger(__name__)

READ_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
MODULE_ACTOR = "module"
KEY_WRITE = "module:key_write"
AUDIT_RESOURCE = "module"

UNKNOWN = "This key belongs to the module {module}, which this install no longer holds."
NOT_ALLOWED = "This key belongs to the module {module}, which this workspace may not use. {reason}"
NOT_PRESENT = "This key belongs to the module {module}, which is not fully installed. {reason}"
NOT_ON = "This key belongs to the module {module}, which is switched off in this workspace."
READ_ONLY = "The module {module} is read-only in this workspace: its key may read, and not write. {reason}"
NOT_RECORDED = "This module's request could not be recorded, so it was not carried out. Try again shortly."
AUDIT_KEY_ONLY_READS = f"A key with {AUDIT_READ} reads the audit log and nothing else."
SCOPES_CHANGED = ("This key belongs to the module {module}, whose scopes have changed since the key was made. "
                  "Rotate the module's key in this workspace to get a key with its current scopes.")
WIDGET_PLANE = "This key belongs to the module {module}; a module's key can't call the widget routes."


def module_key_gate(db: Session, request: Request, record: Any) -> Optional[str]:
    """The key's module id once its module lets this request through; None for a key of no module.
    Raises 403 with the reason when the module does not, and 503 when a write can't be recorded."""
    module_id = getattr(record, "module_id", None)
    if not module_id:
        return None
    method = request.method.upper()
    refusal = _refusal(db, record, method)
    if refusal is not None:
        logger.info("[module-host] key %s of %s refused: %s", record.key_prefix, module_id, refusal)
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=refusal)
    if method not in READ_METHODS:
        _record_write(db, request, record, method)
    return module_id


def refuse_on_widget_plane(record: Any) -> None:
    """403 on the widget plane, whose routes do not all ask for a scope, for a module's key and for one that reads the
    audit log (PRD-313 US-401: it reads nothing else); nothing for any other key."""
    if AUDIT_READ in (getattr(record, "permissions", None) or ()):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=AUDIT_KEY_ONLY_READS)
    module_id = getattr(record, "module_id", None)
    if module_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=WIDGET_PLANE.format(module=module_id))


def _refusal(db: Session, record: Any, method: str) -> Optional[str]:
    """Why the key's module does not let this request through, or None."""
    from services.module_host.packages import package_of
    from services.module_host.states import state_of

    module_id = record.module_id
    package = package_of(db, module_id)
    state = state_of(db, record.workspace_id, package) if package is not None else None
    if state is None:
        return UNKNOWN.format(module=module_id)
    if not state.allowed.value:
        return NOT_ALLOWED.format(module=module_id, reason=state.allowed.reason)
    if not state.present.value:
        return NOT_PRESENT.format(module=module_id, reason=state.present.reason)
    if not state.on.value:
        return NOT_ON.format(module=module_id)
    if not set(record.permissions or ()) <= set(state.manifest.scopes):
        return SCOPES_CHANGED.format(module=module_id)
    if state.read_only and method not in READ_METHODS:
        return READ_ONLY.format(module=module_id, reason=state.read_only_reason)
    return None


def _record_write(db: Session, request: Request, record: Any, method: str) -> None:
    """One ``audit_logs`` row for a write the module's key was let through, committed now."""
    from core.workspaces.audit import AuditLog

    details = {"key_id": str(record.id), "key_prefix": record.key_prefix, "method": method,
               "route": route_template(request.scope)}
    try:
        db.add(AuditLog(workspace_id=record.workspace_id, user_id=None, actor_type=MODULE_ACTOR, action=KEY_WRITE,
                        resource_type=AUDIT_RESOURCE, resource_id=record.module_id,
                        resource_name=record.module_id, details=details))
        db.commit()
    except Exception:
        logger.exception("[module-host] the write of key %s for %s could not be recorded; refused",
                         record.key_prefix, record.module_id)
        db.rollback()
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=NOT_RECORDED) from None


__all__ = [
    "KEY_WRITE", "MODULE_ACTOR", "READ_METHODS", "SCOPES_CHANGED", "module_key_gate",
    "refuse_on_widget_plane",
]
