"""PRD-313 US-102 — an audit row says who acted, from which address and browser."""
from __future__ import annotations

import asyncio
import uuid

import pytest
from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from api import governance
from core.auth.workspace_admin import require_workspace_admin
from core.database.database import engine, get_db
from core.workspaces.audit import AuditLog, AuditService
from services.gdpr_audit import REQUESTER_ERASED, audit_gdpr
from tests.helpers_prd313 import BROWSER, KEY_ID, as_key, as_person, committed_world, signed_in_api
from tests.helpers_audit_rows import remove_audit_rows

ADDRESS = "203.0.113.9"


@pytest.fixture
def world():
    with committed_world() as made:
        yield made


@pytest.mark.parametrize("path, body, action", [
    ("/api/v1/governance/policy", {"posture": "strict"}, "governance:policy_updated"),
    ("/api/v1/governance/budget", {"max_cost_usd": 5}, "governance:budget_updated"),
])
def test_a_settings_change_names_the_person_their_address_and_browser(world, path, body, action):
    api = signed_in_api(as_person(world), governance.router, sign_in=require_workspace_admin)
    assert api.put(path, json=body).status_code == 200
    (row,) = world.rows(action)
    assert (row.user_id, row.actor_type, row.ip_address, row.user_agent) == (world.person, "user", ADDRESS, BROWSER)


def _recording(world, **fields):
    """An API of one route that writes one row."""
    router = APIRouter()

    @router.post("/act")
    def act(_ctx=Depends(require_workspace_admin), db=Depends(get_db)):
        AuditService(db).save(world.workspace, action="prd313:act", **fields)

    return router


def test_a_key_is_named_as_the_key_and_no_person(world):
    signed_in_api(as_key(world), _recording(world, user_id=None), sign_in=require_workspace_admin).post("/act")
    (row,) = world.rows("prd313:act")
    assert (row.user_id, row.actor_type, row.details, row.user_agent) == (
        None, "api_key", {"asked_by": f"sdk:{KEY_ID}"}, BROWSER)


def test_the_systems_own_row_is_not_given_to_the_person_who_made_the_request(world):
    api = signed_in_api(as_person(world), _recording(world, user_id=None, actor_type="system"),
                        sign_in=require_workspace_admin)
    api.post("/act")
    (row,) = world.rows("prd313:act")
    assert (row.user_id, row.actor_type, row.ip_address) == (None, "system", None)


def test_a_row_about_another_person_is_not_given_this_callers_address(world):
    with committed_world() as other:
        api = signed_in_api(as_person(world), _recording(world, user_id=other.person), sign_in=require_workspace_admin)
        api.post("/act")
        (row,) = world.rows("prd313:act")
        assert (row.user_id, row.ip_address, row.user_agent) == (other.person, None, None)


def test_work_a_request_leaves_behind_is_not_recorded_as_the_person_who_made_it(world):
    router, ended, left = APIRouter(), asyncio.Event(), []

    async def later():
        await ended.wait()
        with Session(bind=engine) as db:
            AuditService(db).save(world.workspace, None, "prd313:later")

    @router.post("/start")
    async def start(_ctx=Depends(require_workspace_admin)):
        left.append(asyncio.create_task(later()))

    @router.post("/finish")
    async def finish():
        ended.set()
        await left[0]

    with signed_in_api(as_person(world), router, sign_in=require_workspace_admin) as api:
        assert api.post("/start").status_code == 200
        assert api.post("/finish").status_code == 200
    (row,) = world.rows("prd313:later")
    assert (row.user_id, row.actor_type, row.ip_address) == (None, "system", None)


def _receipts(workspace_id):
    with Session(bind=engine) as db:
        return db.query(AuditLog).filter(AuditLog.resource_id == workspace_id).order_by(AuditLog.id).all()


def test_a_gdpr_row_names_the_requester_and_a_receipt_for_an_erased_one_is_still_written(world):
    erased = str(uuid.uuid4())
    try:
        with Session(bind=engine) as db:
            audit_gdpr(db, world.workspace, "gdpr:export", requested_by=f"user:{world.person}")
            audit_gdpr(db, erased, "gdpr:erasure", requested_by="user:2000000000", workspace_row_deleted=True)
        (export,) = world.rows("gdpr:export")
        assert (export.user_id, export.actor_type) == (world.person, "user")
        (receipt,) = _receipts(erased)
        assert (receipt.workspace_id, receipt.user_id, receipt.details[REQUESTER_ERASED]) == (None, None, True)
        assert "2000000000" not in str(receipt.details)
    finally:
        with engine.begin() as conn:
            remove_audit_rows(conn, "resource_id = :id", id=erased)
