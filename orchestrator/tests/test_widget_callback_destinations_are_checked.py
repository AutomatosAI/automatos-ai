"""A widget's callback destinations meet one check, from the Sites route and from the widget-config action alike.

``services.destinations.callback_checks`` holds it: a list of objects, each a platform callbacks are sent to; a
webhook names an http(s) address; a chat platform has a channel connection in the workspace. The Sites route
(``PATCH /api/sites/{site_id}/settings``) answers a refusal 400 with the sentence. ``platform_update_widget_config``
answers it as its error and writes nothing, on the Site the widget is served from and on the workspace's own
settings alike.

Switching callbacks off is never refused for a destination that is stored already: a channel removed since the
destination was saved kept callbacks on, with a sentence about a destination the form does not show.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

ORCH_ROOT = Path(__file__).resolve().parent.parent
if str(ORCH_ROOT) not in sys.path:
    sys.path.insert(0, str(ORCH_ROOT))

CART_IDLE = {"enabled": True, "idle_seconds": 120}
GOOD = [{"platform": "webhook", "webhook_url": "https://hooks.harbour.test/callback"}, {"platform": "telegram"}]
REFUSED = [
    ("telegram", "callback.destinations must be a list"),
    ([{"platform": "fax"}],
     "callback.destinations[0].platform must be one of ['telegram', 'slack', 'whatsapp', 'webhook']; got 'fax'"),
    ([{"platform": "webhook", "webhook_url": "ftp://hooks.harbour.test/callback"}],
     "callback.destinations[0].webhook_url must start with http(s)://"),
    ([{"platform": "telegram"}],
     "No telegram channel connection in this workspace — connect one under Settings → Channels first."),
]


def _db(site, workspace, connection):
    """A db whose Site query finds ``site``, Workspace query ``workspace`` and channel-connection query
    ``connection``."""
    from core.models.channels import ChannelConnection
    from core.models.sites import Site

    db = MagicMock()

    def query(model):
        chain = MagicMock()
        if model is Site:
            chain.filter.return_value.order_by.return_value.first.return_value = site
        elif model is ChannelConnection.id:
            chain.filter.return_value.first.return_value = connection
        else:
            chain.filter.return_value.first.return_value = workspace
        return chain

    db.query.side_effect = query
    return db


def _setup(on_site, connection, monkeypatch, **stored):
    """The db, the workspace, and the Site writes made, for a widget served from a Site or from the workspace."""
    import services.sites as sites_service

    workspace_id = uuid4()
    workspace = NS(id=workspace_id, name="Harbour Coffee Ltd", settings={"cart_idle": CART_IDLE, **stored})
    site = NS(id=uuid4(), workspace_id=workspace_id, settings=dict(workspace.settings)) if on_site else None
    written = []
    monkeypatch.setattr(sites_service, "update_site_settings",
                        lambda db, ws, site_id, settings_patch: written.append(settings_patch) or site)
    return _db(site, workspace, connection), workspace, written


def _change(db, workspace, destinations, enabled=True):
    from modules.tools.discovery.handlers_widgets import update_widget_config

    params = {"key": "callback", "config": {"enabled": enabled, "destinations": destinations}}
    return asyncio.run(update_widget_config(db, workspace.id, params))


@pytest.mark.parametrize("on_site", [True, False], ids=["site", "workspace"])
@pytest.mark.parametrize("destinations, sentence", REFUSED)
def test_a_callback_block_the_check_refuses_is_answered_and_nothing_written(on_site, destinations, sentence,
                                                                             monkeypatch):
    db, workspace, written = _setup(on_site, None, monkeypatch)
    answer = _change(db, workspace, destinations)
    assert answer == {"success": False, "error": sentence}
    assert written == []
    assert workspace.settings == {"cart_idle": CART_IDLE}
    db.commit.assert_not_called()


@pytest.mark.parametrize("on_site", [True, False], ids=["site", "workspace"])
def test_a_callback_block_the_check_passes_is_written(on_site, monkeypatch):
    db, workspace, written = _setup(on_site, NS(id=uuid4()), monkeypatch)
    block = {"enabled": True, "destinations": GOOD}
    answer = _change(db, workspace, GOOD)
    assert answer["success"] is True and answer["config"] == block
    if on_site:
        assert written == [{"callback": block}]
    else:
        assert workspace.settings == {"cart_idle": CART_IDLE, "callback": block}
        db.commit.assert_called_once()


SLACK = {"platform": "slack", "channel_id": "C01ABCDEF"}  # a destination whose channel was removed since
STORED = [GOOD[0], SLACK]
NO_SLACK = "No slack channel connection in this workspace — connect one under Settings → Channels first."


@pytest.mark.parametrize("on_site", [True, False], ids=["site", "workspace"])
def test_callbacks_are_switched_off_though_a_stored_destinations_channel_is_gone(on_site, monkeypatch):
    db, workspace, written = _setup(on_site, None, monkeypatch, callback={"enabled": True, "destinations": STORED})
    answer = _change(db, workspace, STORED, enabled=False)
    off = {"enabled": False, "destinations": STORED}
    assert answer["success"] is True and answer["config"] == off
    assert (written == [{"callback": off}]) if on_site else (workspace.settings["callback"] == off)


@pytest.mark.parametrize("enabled, destinations", [(True, STORED), (False, [{**SLACK, "channel_id": "C0NEW"}])],
                         ids=["switched on", "off with another destination"])
def test_what_is_switched_on_or_newly_stored_keeps_its_check(enabled, destinations, monkeypatch):
    db, workspace, written = _setup(True, None, monkeypatch, callback={"enabled": True, "destinations": STORED})
    assert _change(db, workspace, destinations, enabled) == {"success": False, "error": NO_SLACK}
    assert written == []


def _client(session):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import api.sites as sites_mod
    from core.auth.dependencies import RequestContext, UserContext
    from core.auth.hybrid import get_request_context_hybrid
    from core.database.database import get_db

    app = FastAPI()
    app.include_router(sites_mod.router)
    app.dependency_overrides[get_request_context_hybrid] = lambda: RequestContext(
        workspace_id=uuid4(), user=UserContext(id="test-user", email="owner@harbour.test"), auth_type="anonymous",
    )

    def _override_db():
        yield session

    app.dependency_overrides[get_db] = _override_db
    return TestClient(app, raise_server_exceptions=False), sites_mod


@pytest.mark.parametrize("destinations, sentence", REFUSED)
def test_the_sites_route_answers_the_same_refusal_400(destinations, sentence, monkeypatch):
    session = MagicMock()
    session.query.return_value.filter.return_value.first.return_value = None  # no channel connection
    client, sites_mod = _client(session)
    monkeypatch.setattr(sites_mod, "update_site_settings", lambda *a, **k: pytest.fail("a refused block is written"))
    resp = client.patch(f"/api/sites/{uuid4()}/settings",
                        json={"settings": {"callback": {"enabled": True, "destinations": destinations}}})
    assert resp.status_code == 400, resp.text
    assert resp.json()["detail"] == sentence


def test_the_sites_route_switches_callbacks_off_though_a_stored_destinations_channel_is_gone(monkeypatch):
    session = MagicMock()
    session.query.return_value.filter.return_value.first.return_value = None  # no channel connection
    client, sites_mod = _client(session)
    site = NS(settings={"callback": {"enabled": True, "destinations": STORED}})
    saved = []
    monkeypatch.setattr(sites_mod, "get_site", lambda db, workspace_id, site_id: site)
    monkeypatch.setattr(sites_mod, "update_site_settings", lambda db, **kw: saved.append(kw["settings_patch"]) or site)
    monkeypatch.setattr(sites_mod, "public_site_dict", lambda row: {"settings": row.settings})
    off = {"callback": {"enabled": False, "destinations": STORED}}
    resp = client.patch(f"/api/sites/{uuid4()}/settings", json={"settings": off})
    assert resp.status_code == 200, resp.text
    assert saved == [off]
