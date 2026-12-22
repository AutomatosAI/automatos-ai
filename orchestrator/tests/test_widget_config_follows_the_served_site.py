"""platform_get_widget_config and platform_update_widget_config follow the settings the widget is served from.

The public config route serves a workspace's widget from its oldest Site when that Site's settings are not empty
(``api.widgets.config.resolve_widget_source``). Off a server key's turn the two actions read and set those same
settings, so a change shows up for visitors and a read matches what they get. A failure reads as one plain sentence,
never the exception's text.
"""
from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock
from uuid import uuid4

ORCH_ROOT = Path(__file__).resolve().parent.parent
if str(ORCH_ROOT) not in sys.path:
    sys.path.insert(0, str(ORCH_ROOT))

SITE_CART_IDLE = {"enabled": True, "idle_seconds": 120}
WORKSPACE_CART_IDLE = {"enabled": False, "idle_seconds": 60}
NEW_CART_IDLE = {"enabled": True, "idle_seconds": 45}


def _db(site, workspace):
    """A db whose Site query returns ``site`` and Workspace query ``workspace``."""
    db = MagicMock()

    def query(model):
        chain = MagicMock()
        if "Site" in repr(model):
            chain.filter.return_value.order_by.return_value.first.return_value = site
        else:
            chain.filter.return_value.first.return_value = workspace
        return chain

    db.query.side_effect = query
    return db


def _site_and_workspace():
    workspace_id = uuid4()
    site = NS(id=uuid4(), workspace_id=workspace_id, display_name="Harbour Coffee",
              settings={"cart_idle": SITE_CART_IDLE}, created_at=datetime(2026, 12, 1, tzinfo=timezone.utc))
    workspace = NS(id=workspace_id, name="Harbour Coffee Ltd", settings={"cart_idle": WORKSPACE_CART_IDLE})
    return site, workspace


def test_the_read_gives_the_settings_the_widget_is_served_from_its_site():
    from modules.tools.discovery.handlers_widgets import get_widget_config

    site, workspace = _site_and_workspace()
    answer = asyncio.run(get_widget_config(_db(site, workspace), workspace.id, {}))
    assert answer["success"] is True
    assert answer["widget_config"]["cart_idle"] == SITE_CART_IDLE


def test_a_change_is_written_to_the_site_the_widget_is_served_from(monkeypatch):
    import services.sites as sites_service
    from modules.tools.discovery.handlers_widgets import update_widget_config

    site, workspace = _site_and_workspace()
    written = []

    def _update(db, workspace_id, site_id, settings_patch):
        written.append((workspace_id, site_id, settings_patch))
        return site

    monkeypatch.setattr(sites_service, "update_site_settings", _update)
    answer = asyncio.run(update_widget_config(_db(site, workspace), workspace.id,
                                              {"key": "cart_idle", "config": NEW_CART_IDLE}))
    assert answer == {"success": True, "key": "cart_idle", "config": NEW_CART_IDLE, "previous": SITE_CART_IDLE}
    assert written == [(workspace.id, site.id, {"cart_idle": NEW_CART_IDLE})]
    assert workspace.settings == {"cart_idle": WORKSPACE_CART_IDLE}


def test_a_failed_read_or_change_reads_one_plain_sentence():
    from modules.tools.discovery.handlers_widgets import get_widget_config, update_widget_config
    from modules.tools.discovery.widget_key_view import NOT_READ
    from modules.tools.discovery.widget_key_writes import NOT_SAVED

    db = MagicMock()
    db.query.side_effect = RuntimeError("connection to db-host:5432 refused for user acme_admin")
    read = asyncio.run(get_widget_config(db, uuid4(), {}))
    change = asyncio.run(update_widget_config(db, uuid4(), {"key": "cart_idle", "config": NEW_CART_IDLE}))
    assert read == {"success": False, "error": NOT_READ}
    assert change == {"success": False, "error": NOT_SAVED}
