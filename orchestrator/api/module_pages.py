"""A module's described page, and a workspace's own version of it (PRD-288 §11.6, D41, D42).

Every ``document`` these routes answer or take is one A2UI 1.0 ``createSurface`` message on core's catalogue (PRD-300
§5.12); a body in the old format, ``automatos-page/v1``, is refused with a sentence (422).

* ``GET /api/modules/{module_id}/pages/{page_id}``: the page as this caller sees it, for a member who may use the
  module (``members:read``, then the module's own rule in the service).
* ``GET …/opens?record=<id>``: for the record ``record`` names, each of the page's room and ticket buttons this
  caller may open, by the button's id, with the room's or the ticket's id (PRD-290 §5.6,
  ``services/module_host/page_opens.py``); a button the caller may not open is not in the answer, so it is not shown.
* ``PUT …/version`` (body ``{document, note?}``) saves the workspace's version; ``DELETE …/version`` goes back to
  the default. A workspace manager (``workspace:manage``).
* ``GET …/compare?against=default|waiting``: the two documents side by side, with what changed. A manager.
* ``POST …/versions/{version_id}/approve`` and ``/refuse``: where the edition says page changes need approval,
  another manager than the person who saved it answers the version that waits; 404 elsewhere.

The checks are ``services/module_host/module_pages.py``'s, which Auto's tools call too; a ``PageProblem`` is the
answer's status with its sentence, and a change is rolled back then. A server key is refused on every route,
before anything else (403): a page is changed by a person. Every query is scoped to the caller's workspace. Plain
``def`` routes, run in FastAPI's threadpool; each change commits once.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session

from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.principal import resolve_user_pk
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from services.module_host.module_pages import (
    PageCaller, PageProblem, compare_page, decide_page_version, page_back_to_default, read_page,
    save_page_version,
)
from services.module_host.page_opens import page_opens
from services.module_host.visible import SERVER_KEY_LANE, caller_role

router = APIRouter(prefix="/api/modules", tags=["modules"])

MEMBER = "members:read"
MANAGE = "workspace:manage"
FORBIDDEN = 403
PAGE_PATH = "/{module_id}/pages/{page_id}"
RECORD_ID_MAX = 64  # a record's id is a UUID; anything longer is no record
SERVER_KEY_REFUSED = "A server key can't read or change a module's page. A person in the workspace can."


def refuse_server_key(ctx: RequestContext = Depends(get_request_context_hybrid)) -> RequestContext:
    """403 with a sentence for a request made with a server key, before any other check."""
    if getattr(ctx, "auth_type", None) == SERVER_KEY_LANE:
        raise HTTPException(status_code=FORBIDDEN, detail=SERVER_KEY_REFUSED)
    return ctx


NO_KEY = Depends(refuse_server_key)


class PageVersionBody(BaseModel):
    """A workspace's version of the page: its document, and a note for the people who read the history."""

    model_config = ConfigDict(extra="forbid")

    document: Any
    note: Optional[str] = None


def _caller(db: Session, ctx: RequestContext) -> PageCaller:
    """The caller as the page functions take them: workspace, ``users.id`` and workspace role."""
    return PageCaller(workspace_id=ctx.workspace_id, user_id=resolve_user_pk(db, ctx), role=caller_role(db, ctx))


def _read(ask: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
    """A read's answer; a ``PageProblem`` is its status and sentence."""
    try:
        return ask()
    except PageProblem as problem:
        raise HTTPException(status_code=problem.status, detail=problem.message) from None


def _change(db: Session, change: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
    """A change, committed once; a ``PageProblem`` rolls it back and is its status and sentence."""
    try:
        answer = change()
    except PageProblem as problem:
        db.rollback()
        raise HTTPException(status_code=problem.status, detail=problem.message) from None
    db.commit()
    return answer


@router.get(PAGE_PATH, dependencies=[NO_KEY, Depends(require_workspace_permission(MEMBER))])
def get_module_page(module_id: str, page_id: str, ctx: RequestContext = Depends(get_request_context_hybrid),
                    db: Session = Depends(get_db)) -> Dict[str, Any]:
    """The page as this caller sees it: its document, where it came from, and what the caller may do with it."""
    return _read(lambda: read_page(db, _caller(db, ctx), module_id, page_id))


@router.get(f"{PAGE_PATH}/opens", dependencies=[NO_KEY, Depends(require_workspace_permission(MEMBER))])
def get_module_page_opens(module_id: str, page_id: str,
                          record: str = Query(..., min_length=1, max_length=RECORD_ID_MAX),
                          ctx: RequestContext = Depends(get_request_context_hybrid),
                          db: Session = Depends(get_db)) -> Dict[str, Any]:
    """``{"opens": {<button id>: {"room": <id>} | {"ticket": <id>}}}``: what the page's room and ticket buttons open
    for the record ``record``, only those this caller may open."""
    return _read(lambda: {"opens": page_opens(db, ctx, module_id, page_id, record)})


@router.put(f"{PAGE_PATH}/version", dependencies=[NO_KEY, Depends(require_workspace_permission(MANAGE))])
def put_module_page_version(module_id: str, page_id: str, body: PageVersionBody,
                            ctx: RequestContext = Depends(get_request_context_hybrid),
                            db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Save the workspace's own version of the page; the page as it now stands."""
    return _change(db, lambda: save_page_version(db, _caller(db, ctx), module_id, page_id, body.document, body.note))


@router.delete(f"{PAGE_PATH}/version", dependencies=[NO_KEY, Depends(require_workspace_permission(MANAGE))])
def delete_module_page_version(module_id: str, page_id: str, ctx: RequestContext = Depends(get_request_context_hybrid),
                               db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Back to the module's default, with any version that waits; the page as it now stands."""
    return _change(db, lambda: page_back_to_default(db, _caller(db, ctx), module_id, page_id))


@router.get(f"{PAGE_PATH}/compare", dependencies=[NO_KEY, Depends(require_workspace_permission(MANAGE))])
def compare_module_page(module_id: str, page_id: str, against: str = Query(...),
                        ctx: RequestContext = Depends(get_request_context_hybrid),
                        db: Session = Depends(get_db)) -> Dict[str, Any]:
    """The two documents side by side, ``against`` the default or the version that waits, with what changed."""
    return _read(lambda: compare_page(db, _caller(db, ctx), module_id, page_id, against))


@router.post(f"{PAGE_PATH}/versions/{{version_id}}/approve",
             dependencies=[NO_KEY, Depends(require_workspace_permission(MANAGE))])
def approve_module_page_version(module_id: str, page_id: str, version_id: str,
                                ctx: RequestContext = Depends(get_request_context_hybrid),
                                db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Show the version that waits; the page as it now stands."""
    return _change(db, lambda: decide_page_version(db, _caller(db, ctx), module_id, page_id, version_id, True))


@router.post(f"{PAGE_PATH}/versions/{{version_id}}/refuse",
             dependencies=[NO_KEY, Depends(require_workspace_permission(MANAGE))])
def refuse_module_page_version(module_id: str, page_id: str, version_id: str,
                               ctx: RequestContext = Depends(get_request_context_hybrid),
                               db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Drop the version that waits; the page as it now stands."""
    return _change(db, lambda: decide_page_version(db, _caller(db, ctx), module_id, page_id, version_id, False))
