"""PDLC in words: the front page, an app's open changes, and sending a change back to whoever made it."""
from __future__ import annotations

import asyncio
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from api.pdlc_changes import _build_change_view_sync, _open_route_db, viewer_of
from core.auth.a_person import require_a_person
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from core.models.pdlc_apps import PdlcApp
from services.pdlc import send_back
from services.pdlc.change_facts import LivePull
from services.pdlc.github_words import GithubSaysNo
from services.pdlc.home import home
from services.pdlc.open_changes import with_checks
from services.pdlc.pull_requests import open_pulls, read_pull, write_comment

router = APIRouter(prefix="/api/v1/pdlc", tags=["pdlc-home"])

VIEWER = Depends(require_workspace_permission("playbooks:read"))
EXECUTOR = Depends(require_workspace_permission("playbooks:execute"))
Found = TypeVar("Found")


class SendBackRequest(BaseModel):
    note: Optional[str] = Field(default=None, max_length=send_back.MAX_NOTE)


def _github_no(problem: GithubSaysNo) -> HTTPException:
    code = status.HTTP_502_BAD_GATEWAY if problem.is_connected else status.HTTP_424_FAILED_DEPENDENCY
    return HTTPException(status_code=code, detail=str(problem))


@router.get("/home", dependencies=[VIEWER])
def get_pdlc_home(ctx: RequestContext = Depends(get_request_context_hybrid), db: Session = Depends(get_db)) -> Dict[str, Any]:
    """What waits for this person, what is happening now, how each app stands, and what was finished this week. It changes nothing."""
    return home(db, ctx.workspace_id, viewer_of(db, ctx))


def _repository_of(request: Request, workspace_id: UUID, app_id: UUID) -> str:
    with _open_route_db(request) as db:
        app = db.query(PdlcApp).filter(PdlcApp.workspace_id == workspace_id, PdlcApp.id == app_id).first()
        if app is None:
            raise HTTPException(status_code=404, detail="There is no such app here.")
        return app.repository


def _with_checks(request: Request, ctx: RequestContext, app_id: UUID, repository: str, pulls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    with _open_route_db(request) as db:
        return with_checks(db, ctx.workspace_id, app_id, repository, pulls, viewer_of(db, ctx))


@router.get("/apps/{app_id}/open-changes", dependencies=[VIEWER])
async def get_pdlc_open_changes(
    request: Request, app_id: UUID, ctx: RequestContext = Depends(get_request_context_hybrid),
) -> Dict[str, Any]:
    """The app's open pull requests, read from GitHub, each with what our newest check of it said."""
    repository = await asyncio.to_thread(_repository_of, request, ctx.workspace_id, app_id)
    try:
        pulls = await open_pulls(ctx.workspace_id, repository)
    except GithubSaysNo as problem:
        raise _github_no(problem) from None
    return {"items": await asyncio.to_thread(_with_checks, request, ctx, app_id, repository, pulls)}


def _in_own_session(request: Request, ctx: RequestContext, do: Callable[[Session], Found]) -> Found:
    """One short transaction, committed before GitHub is asked."""
    with _open_route_db(request) as db:
        try:
            found = do(db)
        except send_back.NoChange as problem:
            raise HTTPException(status_code=404, detail=str(problem)) from None
        except send_back.CannotSendBack as problem:
            db.rollback()
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(problem)) from None
        db.commit()
        return found


async def _send(request: Request, ctx: RequestContext, run_id: UUID, to: send_back.Target, note: Optional[str]) -> Tuple[LivePull, bool]:
    """Write the comment and note it. The pull request, as GitHub gave it, and whether this comment was written."""
    def in_session(do: Callable[[Session], Found]) -> Any:
        return asyncio.to_thread(_in_own_session, request, ctx, do)

    pull = await read_pull(ctx.workspace_id, to.repository, to.number)
    letter = await in_session(lambda db: send_back.begin(db, ctx.workspace_id, run_id, viewer_of(db, ctx), note, pull))
    if letter.body is None:
        return pull, False
    try:
        url = await write_comment(ctx.workspace_id, to.repository, to.number, letter.body)
    except BaseException:
        await in_session(lambda db: send_back.give_up(db, ctx.workspace_id, run_id))
        raise
    await in_session(lambda db: send_back.finish(db, ctx.workspace_id, run_id, viewer_of(db, ctx), letter, url=url, has_note=bool(note and note.strip())))
    await in_session(lambda db: send_back.say_no(db, ctx.workspace_id, run_id, viewer_of(db, ctx), letter.to))
    return pull, True


@router.post("/changes/{run_id}/send-back", dependencies=[EXECUTOR])
async def send_pdlc_change_back(
    request: Request, run_id: UUID, body: SendBackRequest, _person: int = Depends(require_a_person),
    ctx: RequestContext = Depends(get_request_context_hybrid),
) -> Dict[str, Any]:
    """Tell whoever made a change what is wrong with it, once for each version, as one comment on its pull request."""
    to = await asyncio.to_thread(_in_own_session, request, ctx, lambda db: send_back.target(db, ctx.workspace_id, run_id, viewer_of(db, ctx)))
    latest, is_written = None, False
    if to is not None:
        try:
            latest, is_written = await _send(request, ctx, run_id, to, body.note)
        except GithubSaysNo as problem:
            raise _github_no(problem) from None
    view = await asyncio.to_thread(_build_change_view_sync, request, ctx, run_id, latest, latest is not None)
    return {**view, "note_added": is_written and bool(body.note and body.note.strip())}
