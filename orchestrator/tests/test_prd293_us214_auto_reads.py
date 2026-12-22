"""PRD-293 US-214 (D29): editors and viewers read Auto's limits on acting on its own.

``GET /api/proactive/settings`` answers every member of the workspace (``members:read``), so the Auto
section draws "Acting on its own" read-only for an editor or a viewer: the workspace switch, its caps
and the platform's, and the effective mode. The answer holds switches and whole numbers only.
``PUT /api/proactive/settings`` still needs ``workspace:manage`` (owners and admins), and a person
outside the workspace is refused both, as before.

No database: the role lookup answers from the caller, and the settings read is a fake that records
which workspace it was asked for. The end-to-end rule on Postgres is in ``test_prd268_switches.py``.
"""
from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import api.proactive as proactive
from core.auth import workspace_permission
from core.auth.dependencies import RequestContext, UserContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import PERMISSION_MARKER_ATTR
from core.database.database import get_db
from services.proactive.limits import default_caps
from services.proactive.settings import WorkspaceSettings

SETTINGS = "/api/proactive/settings"
WS = uuid4()
ANSWER_KEYS = {"enabled", "caps", "platform_caps", "effective_mode"}
READERS = ("editor", "viewer")


def _ctx(role):
    """A signed-in person of ``WS`` whose role there is ``role`` (None: not a member)."""
    user = UserContext(id=f"person_{role}", clerk_user_id=f"person_{role}", system_role="user")
    return RequestContext(workspace_id=WS, user=user, auth_type="clerk")


@pytest.fixture
def rig(monkeypatch):
    """The role comes from the caller's id; the settings read and write record their calls."""
    calls = SimpleNamespace(read=[], write=[])
    roles = {f"person_{role}": role for role in ("owner", "admin", "editor", "viewer")}
    monkeypatch.setattr(workspace_permission, "resolve_workspace_role",
                        lambda db, ctx: roles.get(ctx.user.clerk_user_id))

    def read(db, workspace_id):
        calls.read.append(workspace_id)
        return WorkspaceSettings(enabled=True, caps=default_caps(), platform_caps=default_caps())

    def write(*args, **kwargs):
        calls.write.append(args)
        raise AssertionError("a refused caller reached the write")

    monkeypatch.setattr(proactive.proactive_settings, "read_workspace", read)
    monkeypatch.setattr(proactive.proactive_settings, "change_workspace", write)
    monkeypatch.setattr(proactive, "effective_mode", lambda db, workspace_id: "shadow")
    return calls


def _client(role) -> TestClient:
    app = FastAPI()
    app.include_router(proactive.router)
    app.dependency_overrides[get_request_context_hybrid] = lambda: _ctx(role)
    app.dependency_overrides[get_db] = lambda: SimpleNamespace()
    return TestClient(app)


@pytest.mark.parametrize("role", READERS)
def test_an_editor_and_a_viewer_read_autos_limits_on_acting_on_its_own(rig, role):
    reply = _client(role).get(SETTINGS)

    assert reply.status_code == 200
    answer = reply.json()
    assert set(answer) == ANSWER_KEYS
    assert answer["enabled"] is True and answer["effective_mode"] == "shadow"
    assert answer["caps"] == answer["platform_caps"] and answer["caps"]
    assert all(type(value) is int for caps in (answer["caps"], answer["platform_caps"]) for value in caps.values())
    assert rig.read == [WS], "only the caller's own workspace is read"


def test_a_person_outside_the_workspace_is_still_refused_the_read(rig):
    reply = _client(None).get(SETTINGS)

    assert reply.status_code == 403
    assert rig.read == []


@pytest.mark.parametrize("role", (*READERS, None))
def test_the_change_still_refuses_an_editor_a_viewer_and_a_stranger(rig, role):
    reply = _client(role).put(SETTINGS, json={"enabled": False})

    assert reply.status_code == 403
    assert rig.write == []


def _markers(method: str) -> set:
    route = next(r for r in proactive.router.routes if r.path == SETTINGS and method in r.methods)
    calls = [dep.call for dep in route.dependant.dependencies]
    return {getattr(call, PERMISSION_MARKER_ATTR) for call in calls if hasattr(call, PERMISSION_MARKER_ATTR)}


def test_reading_needs_membership_and_changing_needs_the_manage_permission():
    assert _markers("GET") == {proactive.MEMBER_PERMISSION}
    assert _markers("PUT") == {proactive.MANAGE_PERMISSION}
