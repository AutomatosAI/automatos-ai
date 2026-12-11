"""PRD-299 Wave 4 (settings): a server key reads the workspace's theme settings.

Through POST /api/v1/mcp with real keys, and the settings service called directly for the route:

- settings:read: platform_get_theme_settings answers the workspace's own theme settings, each with its default
  (private uploads, whether members choose, who installs and the choices, the Marketplace switch, the default
  install, the pins, when they changed), and never ``canInstall``, a person's own right; a workspace with no
  settings row reads every default, and another workspace's row is not read;
- ``GET /api/themes/settings`` answers the same settings plus the caller's ``canInstall``, as before;
- a key without the scope is refused.
"""
from __future__ import annotations

from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_json, \
    tool_text
from tests.helpers_prd299_w2_playbooks import no_redis

READ = ("mcp:connect", "settings:read")
OTHER = ("mcp:connect", "analytics:read")
ACTION = "platform_get_theme_settings"
TABLES = ("theme_workspace_settings", "tool_execution_logs", "sdk_api_keys")
FIELDS = {"privateUploads", "membersMayChoose", "installRole", "installRoles", "marketplace", "defaultInstallId",
          "pins", "updatedAt"}


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url
    from core.models.themes import ThemeInstallation, ThemePackage, ThemeWorkspaceSettings

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    for model in (ThemePackage, ThemeInstallation, ThemeWorkspaceSettings):  # a test database built before them
        model.__table__.create(eng, checkfirst=True)
    yield eng
    eng.dispose()


def _settings_row(new_session, ws, members_may_choose, install_role):
    s = new_session()
    s.execute(text("INSERT INTO theme_workspace_settings (workspace_id, members_may_choose, install_role, "
                   "created_at, updated_at) VALUES (CAST(:w AS uuid), :m, :r, now(), now())"),
              {"w": ws, "m": members_may_choose, "r": install_role})
    s.commit()
    s.close()


@pytest.fixture
def themed(new_session, monkeypatch):
    no_redis(monkeypatch)
    ws, bare = make_workspace(new_session, "prd299-themes"), make_workspace(new_session, "prd299-themes-bare")
    _settings_row(new_session, ws, False, "workspace:delete")
    yield NS(ws=ws, bare=bare, client=route_client(monkeypatch), new_session=new_session)
    for each in (ws, bare):
        drop_workspace(new_session, each, TABLES)


def _read(themed, ws, scopes=READ):
    key = mint_server_key(themed.new_session, ws, scopes)["key"]
    return call_tool(themed.client, key, "run_action", {"action": ACTION, "params": {}})


def test_a_key_reads_its_workspaces_theme_settings_and_no_install_right(themed):
    reply = _read(themed, themed.ws)
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    assert set(answer) == FIELDS and "canInstall" not in tool_text(reply)
    assert (answer["membersMayChoose"], answer["installRole"]) == (False, "owner")
    assert answer["installRoles"] == ["admins", "owner"] and answer["updatedAt"]
    assert answer["pins"] == [] and answer["defaultInstallId"] is None


def test_a_workspace_with_no_settings_row_reads_every_default(themed):
    reply = _read(themed, themed.bare)
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    assert (answer["membersMayChoose"], answer["installRole"], answer["updatedAt"]) == (True, "admins", None)
    assert answer["privateUploads"]["source"] == "default" and answer["privateUploads"]["setting"] is None


def test_the_route_answers_the_same_settings_and_the_callers_install_right(themed, monkeypatch):
    from services.themes import settings

    monkeypatch.setattr(settings, "install_refusal", lambda db, ctx: None)
    s = themed.new_session()
    try:
        ws = UUID(themed.ws)
        shared = settings.workspace_theme_settings(s, ws)
        routed = settings.read_settings(s, ws, NS(workspace_id=ws))
    finally:
        s.close()
    assert set(shared) == FIELDS and routed == {**shared, "canInstall": True}


def test_a_key_without_the_scope_is_refused(themed):
    reply = _read(themed, themed.ws, OTHER)
    assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL)
