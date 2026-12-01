"""PRD-286 Wave 2 — the move: what is gone, the start-up settle, and four small fixes.

* ``added`` is retired: an ended attempt and a Disconnect leave ``disconnected``; nothing reads a
  pending row as connected (``get_connected_apps`` lists ``active`` rows and never writes).
* ``/api/composio/connections`` lists connected apps only, after settling pending rows.
* Gone: ``POST /api/tools/add-to-workspace``, ``DELETE /api/tools/remove-from-workspace/{app}``,
  ``POST /api/tools/connect``, ``GET /api/tools/workspace`` (and their route-manifest entries), and
  the public Marketplace's applications read.
* At start-up each ``pending`` row that holds an account id is settled once from Composio's record
  (``core/composio/boot_settle.py``): never raising, nothing without Composio, idempotent.
* Small fixes: an empty sign-in link writes nothing and answers 503; an active row keeps the live
  account's id; a refresh counts only the rows it changed; a trigger that loses the race for its
  name on the unique index answers 409 ``TriggerTaken``.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from tests.test_prd286_w1_connected_means_connected import (  # noqa: F401 (engine, routes, two_workspaces: fixtures)
    CTX, _account, _Client, _real_client, _Workspace, _wire, engine, routes, two_workspaces,
)
from tests.test_prd286_w1_triggers import _Triggers

ORCH = Path(__file__).resolve().parents[1]
GONE = {("POST", "/api/tools/add-to-workspace"), ("DELETE", "/api/tools/remove-from-workspace/{app_name}"),
        ("POST", "/api/tools/connect"), ("GET", "/api/tools/workspace")}


# --- what is gone ----------------------------------------------------------------------------


def test_the_four_workspace_routes_are_gone_from_the_app_and_the_manifest(routes):  # noqa: F811
    served = {(method, route.path) for route in routes.tools.router.routes for method in getattr(route, "methods", ())}
    manifest = json.loads((ORCH / "reports" / "route-manifest.json").read_text(encoding="utf-8"))
    listed = {(r["method"], r["path"]) for r in manifest["routes"]}

    assert not served & GONE and not listed & GONE
    assert ("GET", "/api/tools/connected") in served and ("GET", "/api/tools/connected") in listed
    assert manifest["route_count"] == len(manifest["routes"])
    for name in ("connect_app", "add_to_workspace", "remove_from_workspace", "workspace_tools", "ConnectIn"):
        assert not hasattr(routes.tools, name), name


def test_the_public_marketplace_has_no_applications_read():
    from services.marketplace_public.reads import reader_for

    assert reader_for("applications") is None
    assert not (ORCH / "services" / "marketplace_public" / "applications.py").exists()


def test_added_is_retired_and_nothing_removes_a_row_for_a_person():
    import core.composio.pending_connections as pc
    from core.composio.entity_manager import EntityManager

    assert pc.DISCONNECTED == "disconnected" and not hasattr(pc, "NOT_CONNECTED")
    assert not hasattr(EntityManager, "remove_connection")


def test_reading_the_connected_apps_lists_active_rows_and_never_writes(two_workspaces, new_session):  # noqa: F811
    from sqlalchemy import text

    from core.composio.entity_manager import EntityManager
    from core.models.composio import ComposioConnection

    seed = two_workspaces
    s = new_session()
    s.add(ComposioConnection(entity_id=seed.entities[0], app_name=seed.other, status="pending", connection_id="ca_x"))
    s.commit()

    connected = EntityManager(new_session()).get_connected_apps(seed.workspaces[0])

    assert connected == [seed.app], "a pending row is not connected, whatever account id it holds"
    row = new_session().execute(text("SELECT status, connection_id FROM composio_connections "
                                     "WHERE entity_id = :e AND app_name = :a"),
                                {"e": seed.entities[0], "a": seed.other}).one()
    assert tuple(row) == ("pending", "ca_x"), "and nothing is written"


def test_the_composio_listing_settles_then_lists_connected_apps_only(routes):  # noqa: F811
    rows = _Workspace({"app_name": "GMAIL", "status": "pending"}, {"app_name": "NOTION", "status": "disconnected"},
                      {"app_name": "SLACK", "status": "active", "connection_id": "ca_slack"},
                      {"app_name": "LINEAR", "status": "added"})
    _wire(routes, rows, _Client(_account("ca_gmail", "ACTIVE")))

    listed = routes.composio.list_connections(ctx=CTX, db=None)

    assert sorted((c.app_name, c.status) for c in listed) == [("GMAIL", "active"), ("SLACK", "active")]


def test_the_composio_listing_leaves_out_a_sign_in_still_under_way(routes):  # noqa: F811
    rows = _Workspace({"app_name": "GMAIL", "status": "pending"})
    _wire(routes, rows, _Client(_account("ca_gmail", "INITIATED")))

    assert routes.composio.list_connections(ctx=CTX, db=None) == []


# --- the four small fixes --------------------------------------------------------------------


class _NoLink(_Client):
    def initiate_connection(self, **kwargs):
        self.links.append(kwargs)
        return {"redirect_url": "", "auth_config_id": "ac_new", "auth_scheme": "OAUTH2"}


def test_an_empty_sign_in_link_writes_nothing_and_answers_503(routes):  # noqa: F811
    rows = _Workspace()
    _wire(routes, rows, _NoLink())

    with pytest.raises(HTTPException) as refused:
        routes.composio.initiate_connection(app_name="notion", request=None, ctx=CTX, db=None)

    assert refused.value.status_code == 503 and "NOTION" in refused.value.detail
    assert rows.writes == [] and "NOTION" not in rows.rows


def test_an_active_row_keeps_the_live_accounts_id(routes):  # noqa: F811
    rows = _Workspace({"app_name": "GMAIL", "status": "active", "connection_id": "ca_old"}, auth_config_id="ac_gmail")
    client = _Client(_account("ca_new", "ACTIVE"))
    _wire(routes, rows, client)

    answer = routes.composio.initiate_connection(app_name="gmail", request=None, ctx=CTX, db=None)

    assert answer.redirect_url == "" and client.links == []
    assert (rows.rows["GMAIL"]["status"], rows.rows["GMAIL"]["connection_id"]) == ("active", "ca_new")
    assert routes.fired.first_integration == [], "it was connected already: nothing fires"


class _SettledElsewhere(_Workspace):
    """Another caller made the row active first: this call's conditional change matches nothing."""

    def mark_connected(self, entity_id, app_name, connection_id):
        return False


def test_a_refresh_counts_only_the_rows_it_changed(routes):  # noqa: F811
    rows = _SettledElsewhere({"app_name": "GMAIL", "status": "pending"})
    _wire(routes, rows, _Client(_account("ca_gmail", "ACTIVE")))

    answer = routes.tools.refresh_connections(ctx=CTX, db=None)

    assert (answer["synced"], answer["updated"]) == (1, 0)
    assert routes.fired.first_integration == []


def test_a_refresh_counts_a_row_it_made_active_even_when_what_connecting_runs_fails(routes):  # noqa: F811
    def sync_fails(workspace_id):
        raise RuntimeError("the Shopify catalogue sync could not start")

    rows = _Workspace({"app_name": "SHOPIFY", "status": "pending"})
    _wire(routes, rows, _Client(_account("ca_shop", "ACTIVE", slug="shopify")))
    routes.monkeypatch.setattr(routes.state, "start_shopify_autosync", sync_fails)

    answer = routes.tools.refresh_connections(ctx=CTX, db=None)

    assert (rows.rows["SHOPIFY"]["status"], rows.rows["SHOPIFY"]["connection_id"]) == ("active", "ca_shop")
    assert (answer["synced"], answer["updated"]) == (1, 1), "the row is active: it is counted"


def _racing(monkeypatch):
    """The read before the save sees no row (another request has not committed yet), so the save
    meets the unique index instead."""
    import core.composio.app_triggers as app_triggers

    monkeypatch.setattr(app_triggers, "subscription_row", lambda db, pk, name, lock=False: None)
    return _Triggers()


def test_a_trigger_that_loses_the_race_for_its_name_is_409_on_the_subscribe_route(two_workspaces, new_session, monkeypatch):  # noqa: F811
    import tests.conftest as _conftest

    _conftest._restore_real_app_modules()
    from api import composio as composio_api
    from core.composio.app_triggers import TRIGGER_TAKEN_MESSAGE

    seed = two_workspaces
    triggers = _racing(monkeypatch)
    monkeypatch.setattr(composio_api, "get_composio_client", lambda: _real_client(SimpleNamespace(triggers=triggers)))
    request = composio_api.TriggerSubscriptionRequest(trigger_name=f"{seed.app}_PUSH", agent_id=seed.agents[0])

    with pytest.raises(HTTPException) as refused:
        composio_api.subscribe_to_trigger(request=request, ctx=SimpleNamespace(workspace_id=seed.workspaces[0]),
                                          db=new_session())

    assert (refused.value.status_code, refused.value.detail) == (409, TRIGGER_TAKEN_MESSAGE)
    assert triggers.deleted == ["ti_1"], "the instance made for the losing save is not left at Composio"


def test_a_trigger_that_loses_the_race_for_its_name_is_409_on_the_routing_setup(two_workspaces, new_session, monkeypatch):  # noqa: F811
    import core.composio.client as cc
    import tests.conftest as _conftest

    _conftest._restore_real_app_modules()
    from api import routing
    from core.composio.app_triggers import TRIGGER_TAKEN_MESSAGE

    seed = two_workspaces
    triggers = _racing(monkeypatch)
    monkeypatch.setattr(cc, "get_composio_client", lambda: _real_client(SimpleNamespace(triggers=triggers)))
    body = routing.TriggerSetupRequest(trigger_name=f"{seed.app}_PUSH")

    with pytest.raises(HTTPException) as refused:
        routing.setup_trigger(body=body, ctx=SimpleNamespace(workspace_id=seed.workspaces[0]), db=new_session())

    assert (refused.value.status_code, refused.value.detail) == (409, TRIGGER_TAKEN_MESSAGE)


# --- the start-up settle ---------------------------------------------------------------------


class _AccountsByApp:
    """Composio's accounts, per toolkit; an app in ``failing`` cannot be read. A query under
    auth configs answers only the accounts made under one of them (``auth_config_id``)."""

    def __init__(self, by_app, failing=()):
        self.by_app, self.failing = by_app, set(failing)

    def list(self, **query):
        slug = (query.get("toolkit_slugs") or [""])[0]
        if slug in self.failing:
            raise RuntimeError("Composio is down for this one")
        configs = query.get("auth_config_ids")
        items = [a for a in self.by_app.get(slug, []) if not configs or getattr(a, "auth_config_id", None) in configs]
        return SimpleNamespace(items=items)


@pytest.fixture
def boot(two_workspaces, new_session, monkeypatch):  # noqa: F811
    """Four pending rows in the second workspace: Composio holds an ACTIVE account, an EXPIRED one,
    a sign-in still under way, and one with no account id (never settled here). The settle runs
    on the test database, over this seed's rows only."""
    import core.composio.boot_settle as boot_settle
    from core.models.composio import ComposioConnection

    seed = two_workspaces
    tag = seed.app[3:]
    seed.live, seed.ended, seed.under_way, seed.no_id = (f"W2B{k}{tag}" for k in "LEUN")
    s = new_session()
    for app, account in ((seed.live, "ca_old"), (seed.ended, "ca_e"), (seed.under_way, "ca_w"), (seed.no_id, None)):
        s.add(ComposioConnection(entity_id=seed.entities[1], app_name=app, status="pending", connection_id=account))
    s.commit()
    accounts = {seed.live.lower(): [_account("ca_live", "ACTIVE")], seed.ended.lower(): [_account("ca_e", "EXPIRED")],
                seed.under_way.lower(): [_account("ca_w", "INITIATED")]}
    seed.client = SimpleNamespace(composio=SimpleNamespace(connected_accounts=_AccountsByApp(accounts)))
    every_row = boot_settle._rows_to_settle
    monkeypatch.setattr(boot_settle, "_rows_to_settle",
                        lambda db: [pair for pair in every_row(db) if pair[1]["id"] in seed.entities])
    monkeypatch.setattr(boot_settle, "composio_available", lambda: True)
    monkeypatch.setattr(boot_settle, "SessionLocal", new_session)
    monkeypatch.setattr(boot_settle, "get_composio_client", lambda: seed.client)
    seed.settle = boot_settle
    return seed


def _boot_rows(new_session, seed):
    from core.models.composio import ComposioConnection

    rows = new_session().query(ComposioConnection).filter(ComposioConnection.entity_id == seed.entities[1]).all()
    return {row.app_name: (row.status, row.connection_id) for row in rows}


def test_start_up_reads_only_pending_rows_that_hold_an_account_id(boot, new_session):
    rows = boot.settle._rows_to_settle(new_session())

    assert sorted(row.app_name for row, _ in rows) == sorted([boot.live, boot.ended, boot.under_way])
    assert {entity["workspace_id"] for _, entity in rows} == {boot.workspaces[1]}, "each with its own entity"


def test_start_up_settles_each_from_composios_record_once(boot, new_session):
    first = boot.settle.settle_pending_on_boot()

    assert first == {"status": "settled", "settled": {"active": 1, "disconnected": 1, "pending": 1}}
    rows = _boot_rows(new_session, boot)
    assert rows[boot.live] == ("active", "ca_live")
    assert rows[boot.ended] == ("disconnected", None)
    assert rows[boot.under_way] == ("pending", None), "still under way: pending, the stale id cleared"
    assert rows[boot.no_id] == ("pending", None)
    assert rows[boot.app] == ("active", "ca_1"), "an active row is never touched"
    assert boot.settle.settle_pending_on_boot() == {"status": "nothing_to_settle", "settled": {}}
    assert _boot_rows(new_session, boot) == rows, "a second start-up changes nothing"


def test_a_live_account_under_another_config_makes_the_row_active_and_keeps_its_id(boot, new_session):
    """The old read counted such a row as connected: its account sits under another auth config of
    the toolkit than the one stored, so the stored config's attempts alone would clear its id."""
    from core.models.composio import ComposioConnection

    elsewhere = f"W2BX{boot.app[3:]}"
    s = new_session()
    s.add(ComposioConnection(entity_id=boot.entities[1], app_name=elsewhere, status="pending",
                             connection_id="ca_x", connection_metadata={"auth_config_id": "ac_stored"}))
    s.commit()
    other = SimpleNamespace(**vars(_account("ca_other", "ACTIVE", slug=elsewhere.lower())), auth_config_id="ac_other")
    boot.client.composio.connected_accounts.by_app[elsewhere.lower()] = [other]

    first = boot.settle.settle_pending_on_boot()

    assert first == {"status": "settled", "settled": {"active": 2, "disconnected": 1, "pending": 1}}
    rows = _boot_rows(new_session, boot)
    assert rows[elsewhere] == ("active", "ca_other"), "connected, with the live account's id"
    assert rows[boot.under_way] == ("pending", None), "no live account anywhere: the id is cleared"
    assert boot.settle.settle_pending_on_boot() == {"status": "nothing_to_settle", "settled": {}}
    assert _boot_rows(new_session, boot) == rows, "a second start-up changes nothing"


def test_a_row_composio_cannot_answer_for_is_left_for_the_next_start_up(boot, new_session):
    boot.client.composio.connected_accounts.failing = {boot.ended.lower()}

    result = boot.settle.settle_pending_on_boot()

    assert result["settled"] == {"active": 1, "failed": 1, "pending": 1}
    assert _boot_rows(new_session, boot)[boot.ended] == ("pending", "ca_e")


def test_start_up_without_composio_does_nothing(boot, monkeypatch):
    monkeypatch.setattr(boot.settle, "composio_available", lambda: False)
    monkeypatch.setattr(boot.settle, "SessionLocal", lambda: pytest.fail("no database read without Composio"))

    assert boot.settle.settle_pending_on_boot() == {"status": "unavailable", "settled": {}}


def test_a_failed_start_up_settle_is_recorded_and_never_raised(boot, monkeypatch):
    recorded = []
    monkeypatch.setattr(boot.settle, "_rows_to_settle", lambda db: (_ for _ in ()).throw(RuntimeError("no table")))
    monkeypatch.setattr(boot.settle, "record_error", lambda **kw: recorded.append(kw["operation"]))

    assert boot.settle.settle_pending_on_boot() == {"status": "failed", "settled": {}}
    assert recorded == [boot.settle.BOOT_OPERATION]


def test_the_boot_stage_starts_the_settle_off_the_event_loop(monkeypatch):
    import core.composio.bootstrap as bs

    scheduled = []
    monkeypatch.setattr(bs, "composio_available", lambda: True)
    monkeypatch.setattr(bs, "SessionLocal", lambda: (_ for _ in ()).throw(RuntimeError("the probe is not under test")))
    monkeypatch.setattr(bs, "record_error", lambda **kw: None)

    result = bs.ensure_catalog_on_boot(start_background=scheduled.append)

    assert scheduled == [bs.settle_pending_on_boot], "scheduled before the probe, so a failed probe never skips it"
    assert result["status"] == "error"


# --- where a person connects an app: Tools & Integrations ------------------------------------


def test_an_install_tells_the_person_to_connect_its_apps_on_tools_and_integrations(monkeypatch):
    import modules.tools.discovery.cascade_installer as ci

    monkeypatch.setattr(ci, "check_oauth_requirements", lambda db, names: {name: name == "GMAIL" for name in names})
    result = ci.CascadeResult()

    ci._recipe_oauth_warnings(None, SimpleNamespace(required_tools=["gmail", "composio_search"]), [], result)

    assert result.warnings == ["GMAIL requires an OAuth connection. Connect it on Tools & Integrations."]
    assert ci.OAUTH_WARNING.format(tool="GMAIL") == result.warnings[0]


def test_no_message_for_a_person_sends_them_to_settings_for_an_app():
    import api.widget_email_attachment as attachment
    import modules.tools.discovery.cascade_installer as ci

    for said in (ci.OAUTH_WARNING, attachment.NOT_CONNECTED):
        assert "Tools & Integrations" in said and "Settings" not in said
    sources = [ORCH / "modules" / "tools" / "discovery" / "cascade_installer.py", ORCH / "api" / "widget_email_attachment.py"]
    for source in sources:
        text = source.read_text(encoding="utf-8")
        assert "Settings \\u2192 Integrations" not in text and "Settings → Integrations" not in text, source.name
