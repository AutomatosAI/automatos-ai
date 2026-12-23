"""PRD-293 US-214 (§4.1, D29): what an editor and a viewer reach behind each Settings section they open.

``ROUTES`` is the table: for every section an editor or a viewer opens (the You group, Workspace and
Connections without Credentials and Billing), each route its screen reads, the permission the route
is served with, and whether an editor and a viewer reach it. Rows marked ``write`` are the changes
beside those reads: they stay with owners and admins. A change to any route's permission fails here
until the table says what the screen does about it.

Gates:

* a workspace permission (``require_workspace_permission``): the role matrix decides;
* ``None``: no workspace permission on the route; signing in resolves the caller's own workspace,
  so every member reads it (fields only a manager needs are left out inside, tested beside each
  route: the webhook addresses in ``test_settings_route_roles.py``, the install card in
  ``test_prd293_us211_voice_one_read.py``);
* ``WORKSPACE_ADMIN``: ``require_workspace_admin``, owners and admins (the install's push question);
* ``OPERATOR``: the handler refuses anyone but the operator (install-wide rows).

No database and no network: the route table, the role matrix and the two operator handlers.
"""
from __future__ import annotations

import importlib
import inspect
from typing import NamedTuple, Optional
from uuid import uuid4

import pytest
from fastapi import HTTPException
from fastapi.routing import APIRoute

from api.settings_overview import sections_for
from config import config
from core.auth.dependencies import RequestContext, UserContext
from core.auth.workspace_admin import WORKSPACE_ADMIN_ROLES, require_workspace_admin
from core.auth.workspace_permission import PERMISSION_MARKER_ATTR
from modules.policy.roles import workspace_has_permission

MEMBER = "members:read"
AGENTS_READ = "agents:read"
MANAGE = "workspace:manage"
WORKSPACE_ADMIN = "workspace_admin"
OPERATOR = "operator"
SHELL = "shell"  # every section: the page's own reads
READERS = ("editor", "viewer")
EDITION_FACTS = {"billing": True, "developer": True, "session_mode": True, "cloud_sync": True}


class Row(NamedTuple):
    section: str
    method: str
    path: str
    module: str
    permission: Optional[str]
    reads: bool  # an editor and a viewer reach it
    extra: Optional[str] = None
    router: str = "router"


ROUTES = (
    Row(SHELL, "GET", "/api/settings/edition", "api.settings_overview", MEMBER, True),
    Row(SHELL, "GET", "/api/settings/attention", "api.settings_overview", MEMBER, True),
    Row(SHELL, "GET", "/api/workspaces/current", "api.workspaces", None, True),
    Row("profile", "GET", "/api/profile", "api.profile", None, True),
    Row("profile", "GET", "/api/system/health", "api.system", None, True),
    Row("notifications", "GET", "/api/notification-preferences", "api.notifications", None, True,
        router="preferences_router"),
    Row("notifications", "GET", "/api/proactive/me", "api.proactive", MEMBER, True),
    Row("phones-devices", "GET", "/api/v1/mobile/devices", "api.mobile_devices", None, True),
    Row("phones-devices", "GET", "/.well-known/automatos.json", "api.well_known", None, True),
    Row("phones-devices", "GET", "/api/v1/mobile/push-consent", "api.mobile_push", None, False, WORKSPACE_ADMIN),
    Row("appearance", "GET", "/api/themes/installed", "api.themes_install", MEMBER, True),
    Row("appearance", "GET", "/api/themes/active", "api.themes_install", MEMBER, True),
    Row("appearance", "GET", "/api/themes/settings", "api.themes_settings", MEMBER, True),
    Row("auto", "GET", "/api/readiness", "api.readiness", MEMBER, True),
    Row("auto", "POST", "/api/readiness/check", "api.readiness", MEMBER, True),
    Row("auto", "GET", "/api/proactive/settings", "api.proactive", MEMBER, True),
    Row("auto", "GET", "/api/workspaces/current/orchestrator", "api.workspaces", None, True),
    Row("auto", "GET", "/api/workspaces/current/integrations", "api.workspaces", None, True),
    Row("auto", "GET", "/api/heartbeat/orchestrator/history", "api.heartbeat", MANAGE, False),
    Row("auto", "GET", "/api/channels", "api.channels", None, True),
    Row("auto", "GET", "/api/models/policy", "api.models_endpoints", AGENTS_READ, True),
    Row("models", "GET", "/api/models/platform-default", "api.models_endpoints", AGENTS_READ, True),
    Row("models", "GET", "/api/marketplace/llm/catalog", "api.llm_marketplace", None, True),
    Row("models", "GET", "/api/models/agents/cannot-run", "api.agent_model_moves", AGENTS_READ, True),
    Row("models", "GET", "/api/keys", "api.user_api_keys", None, True),
    Row("models", "GET", "/api/keys/platform-status", "api.user_api_keys", None, True),
    Row("models", "GET", "/api/keys/providers", "api.user_api_keys", None, True),
    Row("models", "GET", "/api/workspaces/current/byok-preferences", "api.workspaces", None, True),
    Row("models", "GET", "/api/models/limit/models", "api.model_limit", AGENTS_READ, True),
    Row("models", "GET", "/api/models/where-calls-go", "api.models_endpoints", AGENTS_READ, False, OPERATOR),
    Row("models", "GET", "/api/marketplace/llm/azure/deployments", "api.azure_deployments", MANAGE, False),
    Row("models", "GET", "/api/marketplace/llm/own-server/models/available", "api.own_server_models", MANAGE, False),
    Row("modules", "GET", "/api/modules", "api.modules", MEMBER, True),
    Row("modules", "GET", "/api/modules/{module_id}/records", "api.module_records", None, True),
    Row("workspace-appearance", "GET", "/api/themes/installs/{install_id}/compare/{package_id}", "api.themes_install", MANAGE, False),
    Row("channels", "GET", "/api/channels/platforms", "api.channels", None, True),
    Row("voice", "GET", "/api/voice/live-status", "api.voice_retell", None, True),
    Row("socials", "GET", "/api/system-settings/by-category", "api.system_settings", None, False, OPERATOR),
    # The changes beside those reads: owners and admins only.
    Row("auto", "PUT", "/api/proactive/settings", "api.proactive", MANAGE, False),
    Row("auto", "PUT", "/api/workspaces/current/orchestrator", "api.workspaces", MANAGE, False),
    Row("auto", "POST", "/api/heartbeat/orchestrator/run", "api.heartbeat", MANAGE, False),
    Row("channels", "POST", "/api/channels/{channel_id}/test", "api.channels", MANAGE, False),
    Row("voice", "PUT", "/api/workspaces/current/voice-live", "api.workspaces", MANAGE, False),
    Row("socials", "PUT", "/api/workspaces/current/socials", "api.workspaces", MANAGE, False),
)


def _name(row: Row) -> str:
    return f"{row.method} {row.path}"


def _route(row: Row) -> APIRoute:
    router = getattr(importlib.import_module(row.module), row.router)
    matches = [r for r in router.routes if isinstance(r, APIRoute) and r.path == row.path and row.method in r.methods]
    assert matches, f"{_name(row)} is served by {row.module}"
    return matches[0]


def _calls(dependant) -> list:
    """Every dependency callable under ``dependant``, nested ones included."""
    return [call for sub in dependant.dependencies for call in (sub.call, *_calls(sub)) if call is not None]


def _markers(route: APIRoute) -> set:
    return {getattr(call, PERMISSION_MARKER_ATTR) for call in _calls(route.dependant)
            if hasattr(call, PERMISSION_MARKER_ATTR)}


def _ctx(role: str) -> RequestContext:
    user = UserContext(id=f"person_{role}", clerk_user_id=f"person_{role}", system_role="user")
    return RequestContext(workspace_id=uuid4(), user=user, auth_type="clerk")


def _handler_refuses(route: APIRoute, role: str) -> bool:
    """Whether the handler itself answers 403 to a member with ``role`` and no install role."""
    given = {"ctx": _ctx(role), "db": None}
    params = inspect.signature(route.endpoint).parameters
    try:
        route.endpoint(**{name: given[name] for name in params if name in given})
    except HTTPException as refused:
        return refused.status_code == 403
    return False


def _reaches(row: Row, route: APIRoute, role: str) -> bool:
    if row.extra == WORKSPACE_ADMIN:
        return require_workspace_admin not in _calls(route.dependant) or role in WORKSPACE_ADMIN_ROLES
    if row.extra == OPERATOR and _handler_refuses(route, role):
        return False
    return all(workspace_has_permission(role, permission) for permission in _markers(route))


@pytest.fixture
def hosted(monkeypatch):
    """The hosted edition, where the operator is not the person using the app."""
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")


@pytest.mark.parametrize("row", ROUTES, ids=_name)
def test_each_route_is_served_with_the_permission_the_table_names(row):
    expected = set() if row.permission is None else {row.permission}

    assert _markers(_route(row)) == expected


@pytest.mark.parametrize("role", READERS)
@pytest.mark.parametrize("row", ROUTES, ids=_name)
def test_an_editor_and_a_viewer_reach_each_route_as_the_table_says(hosted, row, role):
    assert _reaches(row, _route(row), role) is row.reads


@pytest.mark.parametrize("row", [row for row in ROUTES if row.extra == WORKSPACE_ADMIN], ids=_name)
def test_the_owner_or_admin_gate_is_on_the_route(row):
    assert require_workspace_admin in _calls(_route(row).dependant)


def test_every_section_in_the_table_is_one_an_editor_or_a_viewer_opens():
    opened = sections_for(EDITION_FACTS, manager=False, operator=False)

    assert {row.section for row in ROUTES} - {SHELL} <= opened
    assert not opened & {"credentials", "billing", "api-keys", "webhooks", "widget"}
