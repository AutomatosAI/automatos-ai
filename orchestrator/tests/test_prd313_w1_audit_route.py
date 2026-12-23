"""PRD-313 US-106: ``audit_route.records``, for a route whose work is not in our own database."""
from __future__ import annotations

from typing import Any

import pytest
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.workspaces.audit import AuditService
from core.workspaces.audit_route import records
from tests.helpers_prd313 import BROWSER, as_person, committed_world, signed_in_api

PLANTED = "sk-prd313-never-in-a-row"


class Letter(BaseModel):
    subject: str = PLANTED
    lane: str = "post"


def _router(ends: Any) -> APIRouter:
    """Four routes that do the same thing: sync and async, and with ``attempts`` or not."""
    router = APIRouter()

    def answer() -> Any:
        if isinstance(ends, Exception):
            raise ends
        return ends

    @router.post("/sync/{letter_id}")
    @records("letter:sent", "letter", id="letter_id", name="body.lane", details=("body.lane", "body.nothing"))
    def sync(letter_id: str, body: Letter, ctx: RequestContext = Depends(get_request_context_hybrid),
             db: Session = Depends(get_db)):
        return answer()

    @router.post("/async/{letter_id}")
    @records("letter:sent", "letter", id="letter_id", name="body.lane", details=("body.lane", "body.nothing"))
    async def asynchronous(letter_id: str, body: Letter, ctx: RequestContext = Depends(get_request_context_hybrid)):
        return answer()

    @router.post("/sync-attempts/{letter_id}")
    @records("letter:sent", "letter", id="letter_id", attempts=True)
    def sync_attempts(letter_id: str, body: Letter, ctx: RequestContext = Depends(get_request_context_hybrid)):
        return answer()

    @router.post("/async-attempts/{letter_id}")
    @records("letter:sent", "letter", id="letter_id", attempts=True)
    async def async_attempts(letter_id: str, body: Letter, ctx: RequestContext = Depends(get_request_context_hybrid)):
        return answer()

    return router


@pytest.fixture
def world():
    with committed_world() as made:
        yield made


def _send(world, path, ends):
    client = signed_in_api(as_person(world), _router(ends), sign_in=get_request_context_hybrid)
    client._transport.raise_server_exceptions = False
    answer = client.post(f"/{path}/7", json={})
    return answer, world.rows("letter:sent")


@pytest.mark.parametrize("path", ["sync", "async"])
def test_the_row_says_who_did_what_and_nothing_that_was_not_named(world, path):
    answer, (row,) = _send(world, path, {"ok": True})

    assert answer.json() == {"ok": True}
    assert (row.user_id, row.actor_type, row.user_agent) == (world.person, "user", BROWSER)
    assert (row.resource_type, row.resource_id, row.resource_name) == ("letter", "7", "post")
    assert row.details == {"lane": "post"}


@pytest.mark.parametrize("path", ["sync", "async"])
@pytest.mark.parametrize("ends", [HTTPException(422, "no"), HTTPException(502, "down"), RuntimeError("x"), {"success": False}])
def test_work_that_was_not_done_leaves_no_row(world, path, ends):
    assert _send(world, path, ends)[1] == []


@pytest.mark.parametrize("path", ["sync-attempts", "async-attempts"])
@pytest.mark.parametrize("ends", [HTTPException(502, "down"), RuntimeError("x"), {"success": False}])
def test_work_that_may_have_been_done_says_it_failed(world, path, ends):
    answer, (row,) = _send(world, path, ends)

    assert row.details == {"outcome": "failed"}
    assert answer.status_code == getattr(ends, "status_code", 200 if isinstance(ends, dict) else 500)


@pytest.mark.parametrize("path", ["sync-attempts", "async-attempts"])
def test_a_refused_call_leaves_no_row(world, path):
    assert _send(world, path, HTTPException(403, "not yours"))[1] == []


@pytest.mark.parametrize("path", ["sync", "async"])
def test_a_row_that_cannot_be_written_does_not_change_the_answer(world, path, monkeypatch):
    def broken(*_: Any, **__: Any) -> None:
        raise RuntimeError("no log today")

    monkeypatch.setattr(AuditService, "log", broken)
    answer, rows = _send(world, path, {"ok": True})

    assert (answer.status_code, answer.json(), rows) == (200, {"ok": True}, [])
