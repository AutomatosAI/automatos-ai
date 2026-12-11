"""GET /api/sites only reads for a caller who does not hold ``workspace:manage``.

The list runs a Shopify step (it reads the stored connection, may write the
workspace's settings and may create or change a Site). That step runs only for a
caller holding ``workspace:manage``, the permission the Site write routes ask; a
failure of it is logged with its traceback and the list still answers.

The caller's workspace role is stood in at ``resolve_workspace_role`` (the one
lookup that reads ``workspace_members``), so the real permission matrix decides.
"""
from __future__ import annotations

import logging
from unittest.mock import MagicMock
from uuid import uuid4

import pytest


def _ctx():
    from core.auth.dependencies import RequestContext, UserContext

    user = UserContext(id="example-user", email="member@example.com", clerk_user_id="example-clerk-id")
    return RequestContext(workspace_id=uuid4(), user=user, auth_type="clerk")


def _list_as(monkeypatch, role, heal):
    """Call the list route as a person holding ``role``; ``heal`` stands in for the Shopify step."""
    import api.sites as sites_mod
    import core.auth.workspace_permission as permission_mod

    monkeypatch.setattr(permission_mod, "resolve_workspace_role", lambda db, ctx: role)
    monkeypatch.setattr(sites_mod, "ensure_shopify_site_for_workspace", heal)
    monkeypatch.setattr(sites_mod, "list_sites", lambda db, workspace_id: [])
    return sites_mod.list_sites_route(ctx=_ctx(), db=MagicMock())


@pytest.mark.parametrize("role", ["editor", "viewer", None])
def test_a_caller_without_workspace_manage_lists_without_the_shopify_step(monkeypatch, role):
    ran = []
    answer = _list_as(monkeypatch, role, lambda db, workspace: ran.append(workspace))
    assert answer == {"sites": []}
    assert ran == []


@pytest.mark.parametrize("role", ["owner", "admin"])
def test_a_caller_with_workspace_manage_runs_the_shopify_step(monkeypatch, role):
    ran = []
    answer = _list_as(monkeypatch, role, lambda db, workspace: ran.append(workspace))
    assert answer == {"sites": []}
    assert len(ran) == 1


def test_a_failed_shopify_step_is_logged_with_its_traceback_and_the_list_still_answers(monkeypatch, caplog):
    def _fails(db, workspace):
        raise RuntimeError("example failure")

    with caplog.at_level(logging.ERROR, logger="api.sites"):
        answer = _list_as(monkeypatch, "owner", _fails)
    assert answer == {"sites": []}
    logged = [r for r in caplog.records if r.name == "api.sites" and r.exc_info]
    assert logged and logged[0].levelno == logging.ERROR
