"""PRD-294 Wave 1 (US-113, §4.4, D19): every prompts route needs a system admin signed in as a person.

* A key (an API key or an SDK key), even one whose principal holds an admin role, is refused with the
  plain 403 on every route, and nothing changes; so is a person who is not a system admin.
* The local edition's operator (a super admin, signed in by owning the machine) may make a version live,
  and the change records the operator's ``users.id``.
* Every handler is a plain ``def`` and calls ``_require_admin(ctx`` first (``tests/authz_sweep_probe.py``
  classifies the routes by that text).
"""
from __future__ import annotations

import inspect

import pytest
from fastapi.routing import APIRoute

from api import admin_prompts
from config import config
from core.auth.dependencies import RequestContext, UserContext
from core.auth.principal import LOCAL_OPERATOR_CLAIM_SOURCE
from tests.helpers_prd294_prompts import (  # noqa: F401 - fixtures used by name
    BASE, REASON, api, changes, clerk_ctx, db_session, filled, person, settle, stored_prompt, version_id, versions,
)

ROUTES = {
    ("GET", BASE), ("GET", f"{BASE}/categories"), ("GET", f"{BASE}/{{prompt_id}}"),
    ("GET", f"{BASE}/{{prompt_id}}/versions"), ("GET", f"{BASE}/{{prompt_id}}/compare"),
    ("GET", f"{BASE}/{{prompt_id}}/changes"), ("POST", f"{BASE}/{{prompt_id}}/versions"),
    ("POST", f"{BASE}/{{prompt_id}}/versions/{{version_id}}/activate"), ("POST", f"{BASE}/{{prompt_id}}/rollback"),
    ("POST", f"{BASE}/{{prompt_id}}/reset"), ("DELETE", f"{BASE}/{{prompt_id}}/versions/{{version_id}}"),
    ("DELETE", f"{BASE}/{{prompt_id}}/versions/{{version_id}}/note"),
}


def _calls(api, prompt_id):  # noqa: F811
    """One call to every route, each of which would change something or answer a prompt for an admin."""
    earlier, draft = version_id(api.db, prompt_id, 1), version_id(api.db, prompt_id, 3)
    client, root = api.client, f"{BASE}/{prompt_id}"
    return [
        client.get(BASE), client.get(f"{BASE}/categories"), client.get(root), client.get(f"{root}/versions"),
        client.get(f"{root}/compare"), client.get(f"{root}/changes"),
        client.post(f"{root}/versions", json={"content": filled(extra=" New.")}),
        client.post(f"{root}/versions/{draft}/activate", json={"reason": REASON}),
        client.post(f"{root}/rollback", json={"version_id": earlier, "reason": REASON}),
        client.post(f"{root}/reset", json={"reason": REASON}),
        client.delete(f"{root}/versions/{draft}"),
        client.delete(f"{root}/versions/{draft}/note"),
    ]


def _key(auth_type):
    def _ctx(api):  # noqa: F811
        principal = UserContext(id="service", email="service@example.invalid", system_role="super_admin")
        return RequestContext(workspace_id=api.ws, user=principal, auth_type=auth_type, api_key_id="env")
    return _ctx


CALLERS = {
    "api key": _key("api_key"),
    "sdk key": _key("sdk_key"),
    "member": lambda api: clerk_ctx(api.ws, person(api.db, role="user")),  # noqa: F811
}


def test_the_router_serves_exactly_these_routes_each_a_plain_def_checking_first():
    routes = [route for route in admin_prompts.router.routes if isinstance(route, APIRoute)]
    assert {(method, route.path) for route in routes for method in route.methods} == ROUTES
    for route in routes:
        assert not inspect.iscoroutinefunction(route.endpoint), route.path
        assert "_require_admin(ctx" in inspect.getsource(route.endpoint), route.path


@pytest.mark.parametrize("caller", list(CALLERS))
def test_every_route_refuses_a_key_or_a_person_who_is_not_an_admin(api, caller):  # noqa: F811
    prompt = stored_prompt(api.db, versions=[(filled(), "archived"), (filled(), "active"), (filled(), "draft")])
    api.ctx = CALLERS[caller](api)
    settle(api.db)
    for resp in _calls(api, prompt.id):
        assert (resp.status_code, resp.json()) == (403, {"detail": admin_prompts.ADMIN_REQUIRED}), resp.request.url
    assert versions(api.db, prompt.id) == [(1, "archived"), (2, "active"), (3, "draft")]
    assert changes(api.db, prompt.id) == []


def test_the_local_editions_operator_makes_a_version_live_as_their_users_row(api, monkeypatch):  # noqa: F811
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    operator = UserContext(id="operator@local", email="operator@local", system_role="super_admin",
                           raw_claims={"source": LOCAL_OPERATOR_CLAIM_SOURCE, "user_id": api.admin.pk})
    api.ctx = RequestContext(workspace_id=api.ws, user=operator, auth_type="anonymous")
    prompt = stored_prompt(api.db, versions=[(filled(), "active"), (filled(extra=" Two."), "draft")])
    settle(api.db)
    resp = api.client.post(f"{BASE}/{prompt.id}/versions/{version_id(api.db, prompt.id, 2)}/activate",
                           json={"reason": REASON})
    assert resp.status_code == 200, resp.text
    assert [change.made_by for change in changes(api.db, prompt.id)] == [api.admin.pk]
