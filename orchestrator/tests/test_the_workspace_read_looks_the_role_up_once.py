"""``GET /api/workspaces/current`` reads the caller's role once, and works out the AI providers only for a
client that wants them; the onboarding checklist's read and update answer the same list."""
from __future__ import annotations

from types import SimpleNamespace as NS
from uuid import uuid4

import pytest

from api import workspaces as workspaces_api
from config import config
from core.auth import workspace_permission
from core.models.workspaces import Workspace
from services import workspace_view

WS = uuid4()
PROVIDERS = [{"id": "anthropic", "name": "Anthropic"}]


def _caller(auth_type, role=None, system_role="user"):
    return NS(auth_type=auth_type, workspace_id=WS, user=NS(system_role=system_role, role=role))


@pytest.fixture
def role_reads(monkeypatch):
    """Each lookup of a role, answered from the context, so no membership table is needed."""
    reads = []

    def resolve(_db, ctx):
        reads.append(ctx)
        return getattr(ctx.user, "role", None)

    monkeypatch.setattr(workspace_permission, "resolve_workspace_role", resolve)
    return reads


# ── the role ─────────────────────────────────────────────────────────────────

LANES = [
    (_caller("clerk", "owner"), "owner"),
    (_caller("clerk", "admin"), "admin"),
    (_caller("session", "editor"), "editor"),
    (_caller("device", "viewer"), "viewer"),
    (_caller("clerk", "a-role-nobody-defined"), "a-role-nobody-defined"),
    (_caller("clerk"), "viewer"),
    (_caller("api_key"), "viewer"),
    (_caller("sdk_key", "owner"), "owner"),
    (_caller("anonymous"), "owner"),
    (_caller("clerk", system_role="super_admin"), "owner"),
    (NS(auth_type="clerk", workspace_id=WS, user=None), "viewer"),
    (NS(auth_type="anonymous", workspace_id=WS, user=None), "owner"),
]


@pytest.mark.parametrize("ctx, role", LANES)
def test_the_address_is_shown_exactly_where_the_permission_says(role_reads, ctx, role):
    shown = workspace_permission.may_see_webhook_address(None, ctx)
    role_reads.clear()

    assert workspace_view.caller_role(None, ctx) == (role, shown)
    assert len(role_reads) <= 1


def _current(monkeypatch, ctx, **asked):
    """The route's answer for ``ctx``, with the parts that read other tables answered empty."""
    import services.plan_tiers as plan_tiers

    workspace = NS(id=WS, name="N", slug="n", plan="basic", plan_limits={}, settings={}, onboarding={},
                   webhook_key="k" * 32)
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(plan_tiers, "exposure_for_local_edition", lambda: {})
    monkeypatch.setattr(workspaces_api, "public_snapshot", lambda ws: {})
    monkeypatch.setattr(workspaces_api, "socials_state", lambda settings: {})
    db = NS(query=lambda _model: NS(get=lambda _id: workspace), commit=lambda: None)
    return workspaces_api.get_current_workspace(ctx=ctx, db=db, **asked)


def test_one_answer_reads_the_role_once(monkeypatch, role_reads):
    monkeypatch.setattr(workspaces_api, "ai_providers_or_none", lambda _db, _id: PROVIDERS)

    answer = _current(monkeypatch, _caller("clerk", "admin"))

    assert answer["role"] == "admin" and answer["webhook_key"]
    assert len(role_reads) == 1


# ── the AI providers ─────────────────────────────────────────────────────────


def test_a_client_that_does_not_use_the_providers_is_not_made_to_wait_for_them(monkeypatch, role_reads):
    worked_out = []
    monkeypatch.setattr(workspaces_api, "ai_providers_or_none", lambda _db, ws: worked_out.append(ws) or PROVIDERS)

    without = _current(monkeypatch, _caller("clerk", "viewer"), ai_providers=False)
    assert worked_out == [] and without["ai_providers"] is None

    as_before = _current(monkeypatch, _caller("clerk", "viewer"))
    assert worked_out == [WS] and as_before == {**without, "ai_providers": PROVIDERS}


# ── the onboarding checklist ─────────────────────────────────────────────────


@pytest.mark.parametrize("edition, invites", [("local", False), ("saas", True)])
def test_the_checklist_update_answers_what_the_read_answers(db_session, monkeypatch, edition, invites):
    monkeypatch.setattr(config, "AUTH_EDITION", edition)
    workspace = Workspace(id=uuid4(), name="Checklist", slug=f"checklist-{uuid4().hex[:8]}",
                          plan_limits={"max_members": 5})
    db_session.add(workspace)
    db_session.flush()
    ctx = NS(workspace_id=workspace.id)

    updated = workspaces_api.update_current_onboarding_checklist(
        payload=workspaces_api.ChecklistUpdateRequest(academy_done=True), ctx=ctx, db=db_session)

    assert updated == workspaces_api.get_current_onboarding_checklist(ctx=ctx, db=db_session)
    assert ("invite_teammate" in {item["id"] for item in updated["items"]}) is invites
