"""Two settings routes follow the roles of the screens that use them.

- A workspace's webhook addresses (its own, in ``GET /api/workspaces/current``, and each connected
  channel's, in ``GET /api/channels``) are shown to the people who can change the workspace's
  settings (``workspace:manage``: its owner and admins). Every other role reads the same answers
  with the address left out, so the Webhooks and Channels screens still load for them.
- Auto's channel list (``platform_list_channels``) answers anyone who may ask Auto, so it carries
  no address; the Channels screen is where an owner or admin reads it.
- A write to the install's configuration (``POST`` and ``PUT /api/system/config``) is a system
  admin's, as the other install-wide settings are, on top of the workspace permission it had.

No database and no network: fake rows, a counting session, and the gate's own decision function.
"""
from __future__ import annotations

import asyncio
import sys
from types import ModuleType, SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.routing import APIRoute

from api import channels as channels_api
from api import system as system_api
from api import workspaces as workspaces_api
from config import config
from core.auth import workspace_permission
from core.auth.super_admin import require_system_admin
from core.auth.workspace_permission import PERMISSION_MARKER_ATTR
from modules.tools.discovery import handlers_channels
from services import workspace_view

WS = uuid4()
KEY = "k" * 32
BACKEND = "https://api.example.test"
CHANNEL_ADDRESS = f"https://api.example.test/api/webhooks/ws/{KEY}"
MANAGE = "workspace:manage"
CONFIG_WRITES = {("POST", "/api/system/config"), ("PUT", "/api/system/config/{config_key}")}


class _Session:
    """Counts commits and answers the channel list's reads: its rows, and no notification settings."""

    def __init__(self, rows=()):
        self.rows = list(rows)
        self.commits = 0

    def commit(self) -> None:
        self.commits += 1

    def rollback(self) -> None:
        """As a session has: the channel list rolls back a count it could not read (PRD-299 wave 4)."""

    def execute(self, *_args, **_kwargs):
        return SimpleNamespace(fetchall=lambda: self.rows, fetchone=lambda: None)


def _member(role):
    """A signed-in person whose role in the workspace is ``role``."""
    return SimpleNamespace(
        auth_type="clerk", workspace_id=WS,
        user=SimpleNamespace(clerk_user_id="clerk_person", system_role="user", role=role),
    )


@pytest.fixture
def roles(monkeypatch):
    """The role lookup answers from the context, so no membership table is needed."""
    monkeypatch.setattr(workspace_permission, "resolve_workspace_role", lambda db, ctx: ctx.user.role)


# ---------------------------------------------------------------------------
# Who is shown a webhook address
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("role, shown", [
    ("owner", True), ("admin", True), ("editor", False), ("viewer", False), ("member", False), (None, False),
])
def test_the_address_is_shown_to_the_roles_that_manage_the_workspace(roles, role, shown):
    assert workspace_permission.may_see_webhook_address(None, _member(role)) is shown


def test_the_operator_lanes_are_shown_the_address():
    super_admin = SimpleNamespace(auth_type="clerk", workspace_id=WS, user=SimpleNamespace(system_role="super_admin"))
    local_operator = SimpleNamespace(auth_type="anonymous", workspace_id=WS, user=SimpleNamespace(system_role="user"))

    assert workspace_permission.may_see_webhook_address(None, super_admin) is True
    assert workspace_permission.may_see_webhook_address(None, local_operator) is True


def test_a_key_or_a_caller_with_no_person_is_not_shown_the_address():
    sdk_key = SimpleNamespace(auth_type="sdk_key", workspace_id=WS, user=SimpleNamespace(system_role="service"))
    nobody = SimpleNamespace(auth_type="clerk", workspace_id=WS, user=None)

    assert workspace_permission.may_see_webhook_address(None, sdk_key) is False
    assert workspace_permission.may_see_webhook_address(None, nobody) is False


# ---------------------------------------------------------------------------
# GET /api/workspaces/current
# ---------------------------------------------------------------------------


def test_the_two_fields_carry_the_address_only_when_shown(monkeypatch):
    monkeypatch.setattr(config, "BACKEND_URL", BACKEND)
    nothing = {"webhook_url": None, "webhook_key": None}

    assert workspace_view.webhook_fields(KEY, True) == {
        "webhook_url": f"{BACKEND}/api/webhooks/ws/{KEY}", "webhook_key": KEY,
    }
    assert workspace_view.webhook_fields(KEY, False) == nothing
    assert workspace_view.webhook_fields(None, True) == nothing


def _current_workspace(monkeypatch, ctx, workspace=None, db=None):
    """The route's answer for ``ctx``, with the parts that read other tables answered empty."""
    import services.plan_tiers as plan_tiers

    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "BACKEND_URL", BACKEND)
    monkeypatch.setattr(plan_tiers, "exposure_for_local_edition", lambda: {})
    monkeypatch.setattr(workspaces_api, "public_snapshot", lambda ws: {})
    monkeypatch.setattr(workspaces_api, "socials_state", lambda settings: {})
    monkeypatch.setattr(workspaces_api, "ai_providers_or_none", lambda db, workspace_id: None)
    workspace = workspace or _workspace(KEY)
    db = db or _Session()
    db.query = lambda _model: SimpleNamespace(get=lambda _id: workspace)
    return workspaces_api.get_current_workspace(ctx=ctx, db=db)


def _workspace(webhook_key):
    return SimpleNamespace(
        id=WS, name="N", slug="n", plan="basic", plan_limits={}, settings={}, onboarding={},
        webhook_key=webhook_key,
    )


@pytest.mark.parametrize("role", ["owner", "admin"])
def test_the_workspace_answer_gives_a_manager_the_address(monkeypatch, roles, role):
    answer = _current_workspace(monkeypatch, _member(role))

    assert answer["role"] == role
    assert answer["webhook_url"] == f"{BACKEND}/api/webhooks/ws/{KEY}"
    assert answer["webhook_key"] == KEY


@pytest.mark.parametrize("role", ["editor", "viewer"])
def test_the_workspace_answer_leaves_the_address_out_for_other_roles(monkeypatch, roles, role):
    answer = _current_workspace(monkeypatch, _member(role))

    assert answer["role"] == role and answer["name"] == "N", "the rest of the answer is unchanged"
    assert answer["webhook_url"] is None and answer["webhook_key"] is None
    assert KEY not in repr(answer)


@pytest.mark.parametrize("role", ["owner", "viewer"])
def test_a_workspace_with_no_key_is_given_one_whoever_asks(monkeypatch, roles, role):
    workspace, db = _workspace(None), _Session()

    answer = _current_workspace(monkeypatch, _member(role), workspace=workspace, db=db)

    assert workspace.webhook_key and db.commits == 1
    assert answer["webhook_key"] == (workspace.webhook_key if role == "owner" else None)


# ---------------------------------------------------------------------------
# GET /api/channels
# ---------------------------------------------------------------------------


def _channel_row():
    return SimpleNamespace(
        id="11111111-2222-3333-4444-555555555555", platform="whatsapp", status="active", mode="webhook",
        webhook_url=CHANNEL_ADDRESS, last_verified=None, last_error=None, metadata={}, config={},
        default_agent_id=None, message_count=0, last_activity_at=None, created_at=None, last_test_at=None,
        last_test_ok=None, set_at=None, default_agent_name=None, set_by_name=None, first_of_platform=True,
    )


def _channel_list(monkeypatch, ctx):
    import channels.drivers as drivers
    from channels import polling_status

    monkeypatch.setattr(drivers, "list_platforms", lambda: [])
    monkeypatch.setattr(polling_status, "is_running", lambda connection_id: False)
    return channels_api.list_channels(ctx=ctx, db=_Session(rows=[_channel_row()]))


def test_the_channel_list_gives_a_manager_each_channels_address(monkeypatch, roles):
    (channel,) = _channel_list(monkeypatch, _member("admin"))

    assert channel["webhook_url"] == CHANNEL_ADDRESS


@pytest.mark.parametrize("role", ["editor", "viewer"])
def test_the_channel_list_leaves_the_address_out_for_other_roles(monkeypatch, roles, role):
    (channel,) = _channel_list(monkeypatch, _member(role))

    assert channel["webhook_url"] is None
    assert (channel["platform"], channel["status"], channel["mode"]) == ("whatsapp", "active", "webhook")
    assert KEY not in repr(channel)


# ---------------------------------------------------------------------------
# Auto's channel list (platform_list_channels)
# ---------------------------------------------------------------------------


class _RecordingSession(_Session):
    """Keeps the text of each read as well."""

    def __init__(self, rows=()):
        super().__init__(rows)
        self.reads = []

    def execute(self, clause, *_args, **_kwargs):
        self.reads.append(str(clause))
        return super().execute(clause)


def test_autos_channel_list_carries_no_address(monkeypatch):
    manager = ModuleType("channels.manager")
    manager.get_channel_manager = lambda: SimpleNamespace(is_running=lambda connection_id: False)
    monkeypatch.setitem(sys.modules, "channels.manager", manager)
    db = _RecordingSession(rows=[_channel_row()])

    answer = asyncio.run(handlers_channels.list_channels(db, WS, {}))

    assert answer["success"] is True and answer["count"] == 1
    (channel,) = answer["channels"]
    assert (channel["platform"], channel["status"], channel["mode"]) == ("whatsapp", "active", "webhook")
    assert "webhook_url" not in channel and KEY not in repr(answer)
    assert all("webhook_url" not in read for read in db.reads), "the address is not read at all"


# ---------------------------------------------------------------------------
# POST and PUT /api/system/config
# ---------------------------------------------------------------------------


def _calls(dependant) -> list:
    """Every dependency callable under ``dependant``, nested ones included."""
    return [call for sub in dependant.dependencies for call in (sub.call, *_calls(sub)) if call is not None]


def _config_write_routes():
    routes = [
        route for route in system_api.router.routes if isinstance(route, APIRoute)
        for method in route.methods if (method, route.path) in CONFIG_WRITES
    ]
    assert len(routes) == len(CONFIG_WRITES), "both writes are still served"
    return routes


def test_a_write_to_the_installs_configuration_is_a_system_admins():
    for route in _config_write_routes():
        assert require_system_admin in _calls(route.dependant), route.path


def test_a_write_to_the_installs_configuration_keeps_its_workspace_permission():
    for route in _config_write_routes():
        markers = [getattr(call, PERMISSION_MARKER_ATTR, None) for call in _calls(route.dependant)]
        assert MANAGE in markers, route.path


def test_reading_the_installs_configuration_is_open_as_before():
    """The menu and every page read the icon choices, whoever is signed in."""
    reads = [
        route for route in system_api.router.routes if isinstance(route, APIRoute)
        and "GET" in route.methods and route.path.startswith("/api/system/config")
    ]
    assert len(reads) == 2
    for route in reads:
        assert require_system_admin not in _calls(route.dependant), route.path
