"""A module's records over HTTP (PRD-288 §11.3; D34 to D39, D44): ten routes under ``/api/modules/{module_id}``.

``GET /records`` answers the module's types and actions as this caller may use them; ``/records/{type}``
pages a type's records (``limit``, ``cursor``, ``sort``, ``order`` and ``where.<field>`` filters, read by the
store's ``parse_query``); ``/records/{type}/count`` counts them; ``POST``, ``GET``, ``PATCH`` and ``DELETE`` make,
read, change and remove one; ``POST …/actions/{action}`` runs a declared action on one;
``POST /records-export`` pages every record out for a manager; ``DELETE /records`` deletes them all (D39).

Who may is ``services/module_host/records/access.py``. Two kinds of caller reach these routes:

* **a person** (or the local operator), by their workspace role (``visible.caller_role``);
* **a server key**, through ``core/auth/server_key_gate.py``: reads need ``records:read`` and writes
  ``records:write``, and the key's gate (``core/auth/module_key_gate.py``) runs inside it, so a module's key
  is refused while its module is not on, its writes are refused while it is read-only, and each write it
  makes is audited. Only the module's own key is let further; any other key is refused (403).

The writes' member gate is ``members:read``, which every role holds: the real decision is the module's own
keys (§11.1's ``keys``, D16), made in the handler, which answers 403 with a sentence. ``DELETE /records``
is the owner's (``workspace:delete``, owner only), after the fresh sign-in check, and no key reaches it.
``POST /records-export`` is a manager's (``workspace:manage``, as switching a module on and off is), and no key
reaches it: it is a POST because its last page stamps the export that ``DELETE /records`` checks.

The write routes answer 409 while the install no longer holds the module's package (before any type is looked
up), and the three that change one record read it ``FOR UPDATE``, held to their commit. A write answers the
record with no data, every field named in ``withheld``, to a caller who may change the type and not read it.

A refusal from the store maps to 422 (``data``), 409 (``kept``, ``export``) or 404 (``missing``). Nobody
filters, counts or sorts on a sensitive field: the store's parser refuses it as ``data`` (422). Each
write commits once, here, after the store has added the record and its audit row. Plain ``def`` routes:
FastAPI runs them in its threadpool, off the event loop. Every read and write is scoped to the caller's
workspace.
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Dict, FrozenSet, Optional, Tuple

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel
from sqlalchemy.orm import Session

from config import config
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.principal import resolve_user_pk
from core.auth.scopes import RECORDS_READ, RECORDS_WRITE
from core.auth.server_key_gate import (
    is_server_key, request_context_or_server_key, require_workspace_permission_or_server_key,
)
from core.auth.step_up import require_step_up
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from core.models.module_host import ModuleRecord
from core.models.sdk_api_keys import SdkApiKey
from services.module_host.records import reach
from services.module_host.records.access import (
    FORBIDDEN, NOT_FOUND, Caller, Decision, holds_change, may_delete_all, may_export, may_read_type, write_block,
)
from services.module_host.records.declared import Action, RecordType
from services.module_host.records.export import delete_all, export_page, exported_at
from services.module_host.records.reach import (
    UNKNOWN_ACTION, UNKNOWN_RECORD, UNKNOWN_TYPE, RecordsProblem, Target,
)
from services.module_host.records.store import (
    RecordRefused, Writer, change_record, count_records, create_record, delete_record, list_records, parse_query,
    parse_where, run_action, type_view,
)
from services.module_host.visible import caller_role

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/modules", tags=["module-records"])

MEMBER = "members:read"  # every role: the module's own keys decide, in the handler
OWNER_ONLY = "workspace:delete"  # the workspace's owner alone (modules/policy/roles.py)
MANAGE = "workspace:manage"  # owners and admins, as api/modules.py switches a module on and off
READ_CALLER = request_context_or_server_key(RECORDS_READ)
WRITE_CALLER = require_workspace_permission_or_server_key(MEMBER, RECORDS_WRITE)
# Deleting a module's data asks for a sign-in from the last STEP_UP_MAX_AGE_MINUTES minutes (D39).
STEP_UP = require_step_up(config.STEP_UP_MAX_AGE_MINUTES)
WHERE_PREFIX = "where."
NO_VERSION = ""  # the export's version once the install no longer holds the module's package
CREATED, NO_CONTENT, UNPROCESSABLE = 201, 204, 422
REFUSAL_STATUS = {"data": UNPROCESSABLE, "kept": 409, "export": 409, "missing": NOT_FOUND}

NO_PERSON = "No signed-in person stands behind this request, so it can't change the records of {module}."


class ExportBody(BaseModel):
    """Where the export continues: the ``next_cursor`` of the page before, or none for the first page."""

    cursor: Optional[str] = None


class RecordBody(BaseModel):
    """A record's data: every field to make it with, or the fields to change (a null removes an optional one)."""

    data: Dict[str, Any]


# --------------------------------------------------------------------------- resolving the request


def _http(problem: RecordsProblem) -> HTTPException:
    """The service's refusal as this route's answer."""
    return HTTPException(status_code=problem.status, detail=problem.message)


def _enforce(decision: Decision) -> None:
    """Raise the refusal a decision carries; nothing when it allows."""
    if not decision.allowed:
        raise HTTPException(status_code=decision.status, detail=decision.message)


def _refusal(db: Session, refusal: RecordRefused) -> HTTPException:
    """The store's refusal as an answer, after dropping anything the refused write left pending."""
    db.rollback()
    logger.info("[module-records] refused (%s): %s", refusal.code, refusal.message)
    return HTTPException(status_code=REFUSAL_STATUS.get(refusal.code, UNPROCESSABLE), detail=refusal.message)


def _key_scopes(db: Session, ctx: RequestContext) -> FrozenSet[str]:
    """The scopes the module's key holds, read from its row in the caller's workspace."""
    key_id = reach.as_uuid(ctx.api_key_id)
    if key_id is None or not ctx.module_id:
        return frozenset()
    row = (db.query(SdkApiKey.permissions)
           .filter(SdkApiKey.id == key_id, SdkApiKey.workspace_id == ctx.workspace_id).first())
    return frozenset(row[0] or ()) if row is not None else frozenset()


def _caller(db: Session, ctx: RequestContext) -> Caller:
    """A server key by the module it carries and its scopes; anyone else by their workspace role."""
    if is_server_key(ctx):
        return Caller(is_key=True, key_module=ctx.module_id, key_scopes=_key_scopes(db, ctx))
    return Caller(role=caller_role(db, ctx))


def _target(db: Session, ctx: RequestContext, module_id: str) -> Target:
    """The module as this caller reaches it (``reach.target_for``); 404 or 403 with the sentence otherwise."""
    try:
        return reach.target_for(db, ctx.workspace_id, _caller(db, ctx), module_id)
    except RecordsProblem as problem:
        raise _http(problem) from None


def _write_target(db: Session, ctx: RequestContext, module_id: str) -> Target:
    """The module as this caller reaches it to write (``reach.write_target``); 409 once its package is gone."""
    try:
        return reach.write_target(db, ctx.workspace_id, _caller(db, ctx), module_id)
    except RecordsProblem as problem:
        raise _http(problem) from None


def _readable(db: Session, ctx: RequestContext, module_id: str, name: str) -> Tuple[Target, RecordType]:
    """The module and the type, once the caller may read it (``reach.readable``)."""
    try:
        return reach.readable(db, ctx.workspace_id, _caller(db, ctx), module_id, name)
    except RecordsProblem as problem:
        raise _http(problem) from None


def _changeable(db: Session, ctx: RequestContext, module_id: str, name: str) -> Tuple[Target, RecordType]:
    """The module and the type, once the caller may change its records now (``reach.changeable``)."""
    try:
        return reach.changeable(db, ctx.workspace_id, _caller(db, ctx), module_id, name)
    except RecordsProblem as problem:
        raise _http(problem) from None


def _record_of(db: Session, target: Target, record_type: RecordType, record_id: str, *,
               lock: bool = False) -> ModuleRecord:
    """The record of the type in the caller's workspace (``reach.record_of``); 404 otherwise."""
    try:
        return reach.record_of(db, target, record_type, record_id, lock=lock)
    except RecordsProblem as problem:
        raise _http(problem) from None


def _viewer_user_id(db: Session, ctx: RequestContext, target: Target) -> Optional[int]:
    """The viewer's ``users.id`` for resolving ``room`` fields; None for a server key."""
    return None if target.caller.is_key else resolve_user_pk(db, ctx)


def _writer(db: Session, ctx: RequestContext, target: Target) -> Writer:
    """Who writes: the module by its key, or the person by their ``users.id`` (403 when none stands behind it)."""
    if target.caller.is_key:
        return Writer(workspace_id=ctx.workspace_id, key_id=ctx.api_key_id)
    user_pk = resolve_user_pk(db, ctx)
    if user_pk is None:
        raise HTTPException(status_code=FORBIDDEN, detail=NO_PERSON.format(module=target.module_id))
    return Writer(workspace_id=ctx.workspace_id, user_id=user_pk)


def _where(request: Request) -> Dict[str, str]:
    """The ``where.<field>`` filters of the query string, by field, as the raw strings."""
    return {name[len(WHERE_PREFIX):]: value for name, value in request.query_params.items()
            if name.startswith(WHERE_PREFIX)}


def _iso(value: Optional[datetime]) -> Optional[str]:
    return value.isoformat() if value is not None else None


# --------------------------------------------------------------------------- the module's types and actions


def _type_entry(db: Session, target: Target, record_type: RecordType, writable: bool) -> Dict[str, Any]:
    """One type as this caller may use it, with its count when they may read it."""
    caller, module_id = target.caller, target.module_id
    can_read = may_read_type(caller, module_id, record_type.read_key, record_type.label).allowed
    count = count_records(db, target.workspace_id, module_id, record_type, {}) if can_read else None
    return {**type_view(record_type), "can_read": can_read,
            "can_change": writable and holds_change(caller, module_id, record_type.change_key), "count": count}


def _action_entry(target: Target, action: Action, writable: bool) -> Dict[str, Any]:
    """One action as this caller may use it."""
    can_run = writable and holds_change(target.caller, target.module_id, reach.action_key(target, action))
    return {"name": action.name, "label": action.label, "type": action.type, "set": dict(action.set),
            "confirm": action.confirm, "can_run": can_run}


@router.get("/{module_id}/records")
def read_record_types(module_id: str, ctx: RequestContext = Depends(READ_CALLER),
                      db: Session = Depends(get_db)) -> Dict[str, Any]:
    """The module's types and actions as this caller may use them, whether anything may be written now and why
    not, and when its records were last exported."""
    target = _target(db, ctx, module_id)
    reason = write_block(target.state, module_id)
    writable = reason is None
    return {"module": module_id,
            "types": [_type_entry(db, target, record_type, writable) for record_type in target.declared.types],
            "actions": [_action_entry(target, action, writable) for action in target.declared.actions],
            "writable": writable, "reason": reason,
            "exported_at": _iso(exported_at(db, ctx.workspace_id, module_id))}


# --------------------------------------------------------------------------- one type's records


@router.get("/{module_id}/records/{type}")
def list_module_records(module_id: str, type: str, request: Request, ctx: RequestContext = Depends(READ_CALLER),
                        db: Session = Depends(get_db)) -> Dict[str, Any]:
    """A page of the type's records: ``limit``, ``cursor``, ``sort``, ``order`` and ``where.<field>`` filters."""
    target, record_type = _readable(db, ctx, module_id, type)
    try:
        query = parse_query(record_type, dict(request.query_params))
        page = list_records(db, ctx.workspace_id, module_id, record_type, query)
    except RecordRefused as refusal:
        raise _refusal(db, refusal) from None
    return {
        "records": reach.shown_records(
            db, target, record_type, page.records, viewer_user_id=_viewer_user_id(db, ctx, target)
        ),
        "next_cursor": page.next_cursor,
    }


@router.get("/{module_id}/records/{type}/count")
def count_module_records(module_id: str, type: str, request: Request, ctx: RequestContext = Depends(READ_CALLER),
                         db: Session = Depends(get_db)) -> Dict[str, Any]:
    """How many of the type's records match the ``where.<field>`` filters."""
    _, record_type = _readable(db, ctx, module_id, type)
    try:
        where = parse_where(record_type, _where(request))
    except RecordRefused as refusal:
        raise _refusal(db, refusal) from None
    return {"count": count_records(db, ctx.workspace_id, module_id, record_type, where)}


@router.post("/{module_id}/records/{type}", status_code=CREATED)
def create_module_record(module_id: str, type: str, body: RecordBody, ctx: RequestContext = Depends(WRITE_CALLER),
                         db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Make a record of the type from ``data``: 201 with the record."""
    target, record_type = _changeable(db, ctx, module_id, type)
    writer = _writer(db, ctx, target)
    try:
        record = create_record(db, module_id, target.declared, record_type, body.data, writer)
    except RecordRefused as refusal:
        raise _refusal(db, refusal) from None
    db.commit()
    return reach.shown_one(db, target, record_type, record, viewer_user_id=_viewer_user_id(db, ctx, target))


@router.get("/{module_id}/records/{type}/{record_id}")
def read_module_record(module_id: str, type: str, record_id: str, ctx: RequestContext = Depends(READ_CALLER),
                       db: Session = Depends(get_db)) -> Dict[str, Any]:
    """One record of the type, in this workspace."""
    target, record_type = _readable(db, ctx, module_id, type)
    return reach.shown_one(
        db, target, record_type, _record_of(db, target, record_type, record_id),
        viewer_user_id=_viewer_user_id(db, ctx, target),
    )


@router.patch("/{module_id}/records/{type}/{record_id}")
def change_module_record(module_id: str, type: str, record_id: str, body: RecordBody,
                         ctx: RequestContext = Depends(WRITE_CALLER), db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Change the fields ``data`` names (a null removes an optional one); the whole record is checked again."""
    target, record_type = _changeable(db, ctx, module_id, type)
    record = _record_of(db, target, record_type, record_id, lock=True)
    writer = _writer(db, ctx, target)
    try:
        changed = change_record(db, module_id, target.declared, record_type, record, body.data, writer)
    except RecordRefused as refusal:
        raise _refusal(db, refusal) from None
    db.commit()
    return reach.shown_one(db, target, record_type, changed, viewer_user_id=_viewer_user_id(db, ctx, target))


@router.delete("/{module_id}/records/{type}/{record_id}", status_code=NO_CONTENT, response_class=Response)
def delete_module_record(module_id: str, type: str, record_id: str, ctx: RequestContext = Depends(WRITE_CALLER),
                         db: Session = Depends(get_db)) -> Response:
    """Remove the record: 204. A record its type still keeps (``keep_days``) is a 409 naming the day it ends."""
    target, record_type = _changeable(db, ctx, module_id, type)
    record = _record_of(db, target, record_type, record_id, lock=True)
    writer = _writer(db, ctx, target)
    try:
        delete_record(db, module_id, record_type, record, writer)
    except RecordRefused as refusal:
        raise _refusal(db, refusal) from None
    db.commit()
    return Response(status_code=NO_CONTENT)


@router.post("/{module_id}/records/{type}/{record_id}/actions/{action}")
def run_module_record_action(module_id: str, type: str, record_id: str, action: str,
                             ctx: RequestContext = Depends(WRITE_CALLER),
                             db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Run a declared action of the type on the record: the record after it."""
    target = _write_target(db, ctx, module_id)
    try:
        record_type = reach.type_of(target, type)
        declared_action = reach.runnable_action(target, record_type, action)
    except RecordsProblem as problem:
        raise _http(problem) from None
    record = _record_of(db, target, record_type, record_id, lock=True)
    writer = _writer(db, ctx, target)
    try:
        after = run_action(db, module_id, target.declared, declared_action, record, writer)
    except RecordRefused as refusal:
        raise _refusal(db, refusal) from None
    db.commit()
    return reach.shown_one(db, target, record_type, after, viewer_user_id=_viewer_user_id(db, ctx, target))


# --------------------------------------------------------------------------- the module's data, whole


@router.post("/{module_id}/records-export", dependencies=[Depends(require_workspace_permission(MANAGE))])
def export_module_records(module_id: str, body: Optional[ExportBody] = None,
                          ctx: RequestContext = Depends(get_request_context_hybrid),
                          db: Session = Depends(get_db)) -> Dict[str, Any]:
    """A page of every record of the module here, for a manager in any state of the module, sensitive values
    included; the body's ``cursor`` continues (none, or no body, for the first page). The page with no
    ``next_cursor`` marks the export as taken (the store stamps it)."""
    target = _target(db, ctx, module_id)
    _enforce(may_export(target.caller, module_id))
    writer = _writer(db, ctx, target)
    version = target.package.version if target.package is not None else NO_VERSION
    cursor = body.cursor if body is not None else None
    try:
        page = export_page(db, ctx.workspace_id, module_id, version, target.declared, cursor, writer)
    except RecordRefused as refusal:
        raise _refusal(db, refusal) from None
    db.commit()
    return page


@router.delete("/{module_id}/records",
               dependencies=[Depends(require_workspace_permission(OWNER_ONLY)), Depends(STEP_UP)])
def delete_module_records(module_id: str, ctx: RequestContext = Depends(get_request_context_hybrid),
                          db: Session = Depends(get_db)) -> Dict[str, int]:
    """Delete every record of the module in this workspace, in any state of the module (D39): the owner, after
    the fresh sign-in check and an export that finished after the newest change. A record its type still keeps
    stays: ``{deleted, kept}``."""
    target = _target(db, ctx, module_id)
    _enforce(may_delete_all(target.caller, module_id))
    writer = _writer(db, ctx, target)
    try:
        result = delete_all(db, ctx.workspace_id, module_id, target.declared, writer)
    except RecordRefused as refusal:
        raise _refusal(db, refusal) from None
    db.commit()
    return {"deleted": result["deleted"], "kept": result["kept"]}


__all__ = [
    "MEMBER", "NO_PERSON", "OWNER_ONLY", "READ_CALLER", "STEP_UP", "UNKNOWN_ACTION", "UNKNOWN_RECORD", "UNKNOWN_TYPE",
    "WRITE_CALLER", "RecordBody", "router",
]
