"""The context policy routes read and write the caller's own workspace's policy (api/context_policy.py),
against real Postgres.

A tenant named in the query or the body is not read: the tenant is the caller's workspace. A policy
stored without a tenant is a shared default every workspace reads when it has none of its own. A
platform admin in the all-workspaces view may still name the tenant.

Each policy stored here is told apart by its one slot: the caller's own workspace's is INSTRUCTION,
another workspace's is MEMORY and the shared default is TOOLS. Skips cleanly when no Postgres is
reachable (CI runs it).
"""
from __future__ import annotations

import os
import uuid

import pytest
from sqlalchemy import create_engine, text

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from core.auth.dependencies import RequestContext, UserContext  # noqa: E402
from core.database.database import get_database_url  # noqa: E402
from core.models.context_policy import ContextPolicyModel  # noqa: E402

pytestmark = pytest.mark.integration

OWN_WORKSPACE = uuid.uuid4()
OTHER_WORKSPACE = uuid.uuid4()
MEMBER = UserContext(id="u-member", system_role="user", clerk_user_id="clerk-u-member")
PLATFORM_ADMIN = UserContext(id="u-platform", system_role="super_admin")
OWN_SLOT, OTHER_SLOT, SHARED_SLOT = "INSTRUCTION", "MEMORY", "TOOLS"


@pytest.fixture(scope="module")
def engine():
    try:
        eng = create_engine(get_database_url(), pool_pre_ping=True)
        with eng.connect() as c:
            c.execute(text("SELECT 1 FROM context_policies LIMIT 1"))
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"the context policy suite needs a reachable Postgres: {exc}")
    yield eng
    eng.dispose()


@pytest.fixture
def policy_id(new_session):
    pid = f"test-policy-{uuid.uuid4().hex[:12]}"
    yield pid
    s = new_session.sweep()
    s.execute(text("DELETE FROM context_policies WHERE policy_id = :pid"), {"pid": pid})
    s.commit()


def _store(new_session, policy_id: str, tenant, slot: str, version: int) -> None:
    s = new_session()
    s.add(ContextPolicyModel(
        policy_id=policy_id, tenant_id=str(tenant) if tenant else None, max_total_chars=1000, version=version,
        slots={slot: {"name": slot, "content": "", "weight": 1.0, "enabled": True, "max_chars": None}},
    ))
    s.commit()


def _client(new_session, user: UserContext, *, all_workspaces: bool = False) -> TestClient:
    from api import context_policy
    from core.auth.hybrid import get_request_context_hybrid
    from core.database.database import get_db

    ctx = RequestContext(workspace_id=OWN_WORKSPACE, user=user, auth_type="clerk",
                         admin_all_workspaces=all_workspaces)
    session = new_session()
    app = FastAPI()
    app.include_router(context_policy.router)
    app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    app.dependency_overrides[get_db] = lambda: session
    return TestClient(app)


def _read_slots(client: TestClient, policy_id: str, **params) -> list:
    resp = client.get(f"/api/policy/{policy_id}", params=params)
    assert resp.status_code == 200, resp.text
    return sorted(resp.json()["slots"])


def test_a_member_reads_their_own_workspaces_policy_not_the_one_named_in_the_query(new_session, policy_id):
    _store(new_session, policy_id, OWN_WORKSPACE, OWN_SLOT, version=1)
    _store(new_session, policy_id, OTHER_WORKSPACE, OTHER_SLOT, version=5)
    client = _client(new_session, MEMBER)
    assert _read_slots(client, policy_id, tenant_id=str(OTHER_WORKSPACE)) == [OWN_SLOT]


def test_a_policy_stored_without_a_tenant_is_read_as_the_shared_default(new_session, policy_id):
    _store(new_session, policy_id, None, SHARED_SLOT, version=1)
    _store(new_session, policy_id, OTHER_WORKSPACE, OTHER_SLOT, version=5)
    assert _read_slots(_client(new_session, MEMBER), policy_id) == [SHARED_SLOT]


def test_another_workspaces_policy_is_not_found(new_session, policy_id):
    _store(new_session, policy_id, OTHER_WORKSPACE, OTHER_SLOT, version=1)
    resp = _client(new_session, MEMBER).get(f"/api/policy/{policy_id}", params={"tenant_id": str(OTHER_WORKSPACE)})
    assert resp.status_code == 404, resp.text


def test_a_platform_admin_in_the_all_workspaces_view_reads_the_workspace_they_name(new_session, policy_id):
    _store(new_session, policy_id, OWN_WORKSPACE, OWN_SLOT, version=1)
    _store(new_session, policy_id, OTHER_WORKSPACE, OTHER_SLOT, version=1)
    client = _client(new_session, PLATFORM_ADMIN, all_workspaces=True)
    assert _read_slots(client, policy_id, tenant_id=str(OTHER_WORKSPACE)) == [OTHER_SLOT]


def test_a_saved_policy_is_stored_under_the_callers_workspace(new_session, policy_id):
    body = {"policy": {"policy_id": policy_id, "slots": {OWN_SLOT: {"name": OWN_SLOT}}, "version": 1},
            "tenant_id": str(OTHER_WORKSPACE)}
    resp = _client(new_session, PLATFORM_ADMIN).put(f"/api/policy/{policy_id}", json=body)
    assert resp.status_code == 200, resp.text
    stored = new_session().execute(
        text("SELECT tenant_id FROM context_policies WHERE policy_id = :pid"), {"pid": policy_id}
    ).scalars().all()
    assert stored == [str(OWN_WORKSPACE)]


def test_assembling_uses_the_callers_workspaces_policy_not_the_one_named_in_the_body(new_session, policy_id):
    _store(new_session, policy_id, OWN_WORKSPACE, OWN_SLOT, version=1)
    _store(new_session, policy_id, OTHER_WORKSPACE, OTHER_SLOT, version=5)
    body = {"q": "what changed", "slot_values": {OWN_SLOT: "own text", OTHER_SLOT: "other text"},
            "tenant_id": str(OTHER_WORKSPACE)}
    resp = _client(new_session, PLATFORM_ADMIN).post(f"/api/policy/{policy_id}/assemble", json=body)
    assert resp.status_code == 200, resp.text
    assert resp.json()["slots_used"] == [OWN_SLOT]
