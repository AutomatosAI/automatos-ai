"""PRD-286 Wave 1 — connected means connected.

US-101: a row becomes ``active`` only from Composio's own record (or the no-sign-in
activation). The sign-in window's callback settles from Composio instead of trusting
the redirect, and the four callers that settle a row go through one function, so the
first-integration funnel event and the Shopify catalogue sync fire once, on the
transition, whichever caller saw it first.
US-102: Connect on an app Composio still holds a live account for answers "already
connected" and leaves the row alone; a Connect that cannot start writes nothing and
says which app, without the exception's text. ``POST /api/tools/connect`` takes the same path.
US-103: Disconnect removes every account at Composio, leaves the row as it was when
Composio cannot be reached, and switches off the app's trigger subscriptions (only
this workspace's, only this app's). Assignments are untouched.
Triggers (created, saved, removed) are in test_prd286_w1_triggers.py, which shares this
file's fakes and real-database seed.

The routes are driven with fakes for the Composio client and the entity manager, as in
F258; the trigger switch-off and the disconnect's reach run against the real database.
"""
from __future__ import annotations

import os

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

import uuid  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import pytest  # noqa: E402
from fastapi import HTTPException  # noqa: E402

C1 = "00000000-0000-0000-0000-0000000000c1"
WS = uuid.UUID(C1)
ENTITY = {"id": 11, "composio_entity_id": C1, "workspace_id": WS}
CTX = SimpleNamespace(workspace_id=WS)
SECRET_TEXT = "Error code: 400 - internal detail ac_secret_config https://backend.composio.example/v3"


def _account(account_id, status, created_at="2026-12-01T10:00:00Z", slug="gmail"):
    return SimpleNamespace(id=account_id, status=status, created_at=created_at, status_reason=None,
                           toolkit=SimpleNamespace(slug=slug))


class _Accounts:
    """Composio's connected accounts: every list answers the same accounts, newest first."""

    def __init__(self, items, error=None):
        self.items, self.error, self.queries = list(items), error, []

    def list(self, **query):
        self.queries.append(query)
        if self.error:
            raise self.error
        return SimpleNamespace(items=list(self.items))


class _Client:
    """The ComposioClient surface the routes use."""

    def __init__(self, *accounts, list_error=None, link_error=None, removed=0, disconnect_error=None):
        self.composio = SimpleNamespace(connected_accounts=_Accounts(accounts, list_error))
        self.link_error, self.removed, self.disconnect_error = link_error, removed, disconnect_error
        self.links, self.disconnected = [], []

    def is_no_auth_app(self, app_slug):
        return False

    def initiate_connection(self, **kwargs):
        self.links.append(kwargs)
        if self.link_error:
            raise self.link_error
        return {"redirect_url": "https://connect.composio.example/link", "auth_config_id": "ac_new", "auth_scheme": "OAUTH2"}

    def disconnect_app(self, entity_id, app):
        self.disconnected.append((entity_id, app))
        if self.disconnect_error:
            raise self.disconnect_error
        return self.removed


class _Workspace:
    """The EntityManager surface the routes use, over one workspace's rows kept in memory."""

    db = None

    def __init__(self, *rows, auth_config_id=None):
        self.rows = {r["app_name"]: {"connection_id": None, "connected_at": None, **r} for r in rows}
        self.meta = {"auth_config_id": auth_config_id} if auth_config_id else {}
        self.writes = []

    def get_entity_by_workspace(self, workspace_id):
        return ENTITY

    def get_or_create_entity(self, workspace_id):
        return ENTITY

    def get_entity_connections(self, entity_id):
        return [dict(r) for r in self.rows.values()]

    def get_connection_metadata(self, entity_id, app_name):
        return dict(self.meta) if app_name.upper() in self.rows else None

    def update_connection_status(self, entity_id, app_name, status, **kw):
        self.writes.append({"app_name": app_name, "status": status, **kw})
        row = self.rows.get(app_name.upper())
        if row is None:
            return False
        self.rows[app_name.upper()] = {**row, "status": status, **{k: v for k, v in kw.items() if k == "connection_id"}}
        return True

    def mark_connected(self, entity_id, app_name, connection_id):
        """The conditional change to active: only a row that is not active yet changes."""
        row = self.rows.get(app_name.upper())
        if row is None or row["status"] == "active":
            return False
        self.writes.append({"app_name": app_name, "status": "active", "connection_id": connection_id})
        self.rows[app_name.upper()] = {**row, "status": "active", "connection_id": connection_id}
        return True

    def start_sign_in(self, entity_id, app_name, metadata=None):
        """One write: pending, no account id, metadata merged."""
        self.writes.append({"app_name": app_name, "status": "pending", "connection_id": None, "metadata": metadata})
        row = self.rows.get(app_name.upper(), {"app_name": app_name.upper(), "connected_at": None})
        self.rows[app_name.upper()] = {**row, "status": "pending", "connection_id": None}
        self.meta = {**self.meta, **{k: v for k, v in (metadata or {}).items() if v is not None}}

    def add_connection(self, entity_id, app_name, status="pending", connection_id=None, metadata=None, **_):
        self.writes.append({"app_name": app_name, "status": status, "connection_id": connection_id, "metadata": metadata})
        row = self.rows.get(app_name.upper(), {"app_name": app_name.upper(), "connection_id": None, "connected_at": None})
        self.rows[app_name.upper()] = {**row, "status": status, **({"connection_id": connection_id} if connection_id else {})}
        self.meta = {**self.meta, **{k: v for k, v in (metadata or {}).items() if v is not None}}


@pytest.fixture()
def routes(monkeypatch):
    """The two routers, the shared Connect and the settle module, with the effects of
    becoming connected recorded."""
    import tests.conftest as _conftest

    _conftest._restore_real_app_modules()
    from api import composio as composio_api
    from api import composio_connect as connect_api
    from api import composio_connection_state as state_api
    from api import tools as tools_api

    fired = SimpleNamespace(first_integration=[], shopify=[])
    monkeypatch.setattr(state_api, "record_first_integration_if_first", lambda em, ws: fired.first_integration.append(ws))
    monkeypatch.setattr(state_api, "start_shopify_autosync", fired.shopify.append)
    monkeypatch.setattr(connect_api, "composio_available", lambda: True)
    return SimpleNamespace(composio=composio_api, tools=tools_api, connect=connect_api, state=state_api, fired=fired,
                           monkeypatch=monkeypatch)


def _wire(routes, workspace, client):
    """Point both routers and the shared Connect at this workspace's rows and this Composio client."""
    for module in (routes.composio, routes.tools, routes.connect):
        routes.monkeypatch.setattr(module, "EntityManager", lambda db: workspace)
        routes.monkeypatch.setattr(module, "get_composio_client", lambda: client)


# --- US-101: the callback settles from Composio's record ------------------------------------


def test_the_callback_connects_an_app_composio_reports_active(routes):
    rows = _Workspace({"app_name": "GMAIL", "status": "pending"}, auth_config_id="ac_gmail")
    client = _Client(_account("ca_gmail", "ACTIVE"))
    _wire(routes, rows, client)

    answer = routes.composio.connection_callback(app_name="gmail", ctx=CTX, db=None)

    assert answer == {"status": "success", "app_name": "GMAIL", "connected": True, "outcome": "connected"}
    assert (rows.rows["GMAIL"]["status"], rows.rows["GMAIL"]["connection_id"]) == ("active", "ca_gmail")
    assert client.composio.connected_accounts.queries[0]["auth_config_ids"] == ["ac_gmail"]
    assert routes.fired.first_integration == [WS]
    assert routes.fired.shopify == []


def test_shopify_connected_by_the_callback_starts_its_catalogue_sync_once(routes):
    rows = _Workspace({"app_name": "SHOPIFY", "status": "pending"})
    _wire(routes, rows, _Client(_account("ca_shop", "ACTIVE", slug="shopify")))

    assert routes.composio.connection_callback(app_name="shopify", ctx=CTX, db=None)["connected"] is True
    assert routes.composio.connection_callback(app_name="shopify", ctx=CTX, db=None)["connected"] is True

    assert routes.fired.shopify == [str(WS)]
    assert routes.fired.first_integration == [WS]


def test_a_sign_in_still_under_way_stays_pending_and_fires_nothing(routes):
    rows = _Workspace({"app_name": "GMAIL", "status": "pending"})
    _wire(routes, rows, _Client(_account("ca_new", "INITIATED")))

    answer = routes.composio.connection_callback(app_name="GMAIL", ctx=CTX, db=None)

    assert (answer["connected"], answer["outcome"]) == (False, "pending")
    assert rows.rows["GMAIL"]["status"] == "pending" and rows.writes == []
    assert routes.fired.first_integration == [] and routes.fired.shopify == []


def test_a_callback_with_no_account_at_composio_is_not_connected(routes):
    """Before: a redirect with no status was recorded as active."""
    rows = _Workspace({"app_name": "NOTION", "status": "pending"})
    _wire(routes, rows, _Client())

    answer = routes.composio.connection_callback(app_name="notion", ctx=CTX, db=None)

    assert answer == {"status": "success", "app_name": "NOTION", "connected": False, "outcome": "pending"}
    assert rows.rows["NOTION"]["status"] == "pending"
    assert routes.fired.first_integration == []


def test_an_ended_sign_in_is_offered_connect_again(routes):
    rows = _Workspace({"app_name": "FAL_AI", "status": "pending"})
    _wire(routes, rows, _Client(_account("ca_fal", "EXPIRED", slug="fal_ai")))

    answer = routes.composio.connection_callback(app_name="fal_ai", ctx=CTX, db=None)

    assert (answer["connected"], answer["outcome"]) == (False, "ended")
    assert (rows.rows["FAL_AI"]["status"], rows.rows["FAL_AI"]["connection_id"]) == ("added", None)


def test_a_callback_for_an_app_the_workspace_never_started_is_404(routes):
    _wire(routes, _Workspace(), _Client(_account("ca_x", "ACTIVE")))

    with pytest.raises(HTTPException) as refused:
        routes.composio.connection_callback(app_name="gmail", ctx=CTX, db=None)

    assert refused.value.status_code == 404
    assert "GMAIL" in refused.value.detail


def test_a_callback_composio_cannot_answer_leaves_the_row_and_is_not_connected(routes):
    rows = _Workspace({"app_name": "GMAIL", "status": "pending"})
    _wire(routes, rows, _Client(list_error=RuntimeError(SECRET_TEXT)))

    answer = routes.composio.connection_callback(app_name="gmail", ctx=CTX, db=None)

    assert (answer["connected"], answer["outcome"]) == (False, "pending"), "not settled: never read as ended"
    assert rows.rows["GMAIL"]["status"] == "pending" and rows.writes == []


def test_the_callback_no_longer_reads_the_redirects_status():
    import inspect

    import tests.conftest as _conftest

    _conftest._restore_real_app_modules()
    from api import composio as composio_api

    params = inspect.signature(composio_api.connection_callback).parameters
    assert "status" not in params and "connection_id" not in params


def test_two_settles_of_one_pending_row_at_once_fire_the_effects_once(routes):
    """The Tools page refetches /api/tools/connected and /api/composio/connections together
    when the sign-in window closes: both read the row pending, both settle it."""
    rows = _Workspace({"app_name": "SHOPIFY", "status": "pending"})
    client = _Client(_account("ca_shop", "ACTIVE", slug="shopify"))
    pending_row = rows.get_entity_connections(11)[0]

    first = routes.state.settle_connection(rows, client, ENTITY, "SHOPIFY", WS)
    second = routes.state.settle_connection(rows, client, ENTITY, "SHOPIFY", WS)
    listed = routes.tools._settle_row(rows, client, ENTITY, pending_row, WS)

    assert first.status == second.status == listed["status"] == "active", "every caller reports it connected"
    assert routes.fired.shopify == [str(WS)]
    assert routes.fired.first_integration == [WS]
    assert [w["status"] for w in rows.writes] == ["active"], "only the first update changed the row"


# --- US-101: the three listings fire the same effects, once ---------------------------------


def test_the_composio_connections_listing_fires_once_on_the_transition(routes):
    rows = _Workspace({"app_name": "SHOPIFY", "status": "pending"})
    _wire(routes, rows, _Client(_account("ca_shop", "ACTIVE", slug="shopify")))

    first = routes.composio.list_connections(ctx=CTX, db=None)
    second = routes.composio.list_connections(ctx=CTX, db=None)

    assert [c.status for c in first] == ["active"] and [c.status for c in second] == ["active"]
    assert routes.fired.first_integration == [WS]
    assert routes.fired.shopify == [str(WS)]


def test_the_tools_page_listing_fires_once_on_the_transition(routes):
    rows = _Workspace({"app_name": "SHOPIFY", "status": "pending"})
    _wire(routes, rows, _Client(_account("ca_shop", "ACTIVE", slug="shopify")))

    for _ in range(2):
        shown = routes.tools._with_pending_settled(rows, ENTITY, rows.get_entity_connections(11), WS)
        assert [c["status"] for c in shown] == ["active"]

    assert routes.fired.first_integration == [WS]
    assert routes.fired.shopify == [str(WS)]


def test_the_refresh_fires_once_on_the_transition(routes):
    rows = _Workspace({"app_name": "SHOPIFY", "status": "pending"})
    _wire(routes, rows, _Client(_account("ca_shop", "ACTIVE", slug="shopify")))

    first = routes.tools.refresh_connections(ctx=CTX, db=None)
    second = routes.tools.refresh_connections(ctx=CTX, db=None)

    assert (first["updated"], second["synced"]) == (1, 0)
    assert rows.rows["SHOPIFY"]["status"] == "active"
    assert routes.fired.first_integration == [WS]
    assert routes.fired.shopify == [str(WS)]


def test_a_listing_that_sees_no_live_account_fires_nothing(routes):
    rows = _Workspace({"app_name": "GMAIL", "status": "pending"})
    _wire(routes, rows, _Client(_account("ca_new", "INITIATED")))

    routes.composio.list_connections(ctx=CTX, db=None)
    routes.tools.refresh_connections(ctx=CTX, db=None)

    assert routes.fired.first_integration == [] and routes.fired.shopify == []


# --- US-102: Connect never downgrades, and says why it failed -------------------------------


def test_connect_on_an_app_composio_still_holds_is_already_connected(routes):
    rows = _Workspace({"app_name": "GMAIL", "status": "active", "connection_id": "ca_gmail"}, auth_config_id="ac_gmail")
    client = _Client(_account("ca_gmail", "ACTIVE"))
    _wire(routes, rows, client)

    answer = routes.composio.initiate_connection(app_name="gmail", request=None, ctx=CTX, db=None)

    assert (answer.redirect_url, answer.app_name) == ("", "GMAIL")
    assert rows.writes == [] and rows.rows["GMAIL"]["status"] == "active"
    assert client.links == [], "no sign-in link is made"


def test_connect_on_an_active_row_composio_no_longer_holds_starts_a_new_sign_in(routes):
    rows = _Workspace({"app_name": "GMAIL", "status": "active", "connection_id": "ca_gone"}, auth_config_id="ac_gmail")
    client = _Client(_account("ca_gone", "EXPIRED"))
    _wire(routes, rows, client)

    answer = routes.composio.initiate_connection(app_name="gmail", request=None, ctx=CTX, db=None)

    assert answer.redirect_url == "https://connect.composio.example/link"
    assert len(client.links) == 1 and client.links[0]["auth_config_id"] == "ac_gmail"
    assert rows.rows["GMAIL"]["status"] == "pending"
    assert rows.rows["GMAIL"]["connection_id"] is None, "a pending row never carries the old account id"
    assert [(w["status"], w["connection_id"]) for w in rows.writes] == [("pending", None)], "one write, never two"


def test_the_tools_connect_route_leaves_a_connected_app_as_it_is(routes):
    from api.tools import ConnectIn

    rows = _Workspace({"app_name": "GMAIL", "status": "active", "connection_id": "ca_gmail"}, auth_config_id="ac_gmail")
    client = _Client(_account("ca_gmail", "ACTIVE"))
    _wire(routes, rows, client)

    answer = routes.tools.connect_app(payload=ConnectIn(app_name="gmail"), ctx=CTX, db=None)

    assert answer == {"redirect_url": "", "app_name": "GMAIL", "auth_config_id": None, "auth_scheme": None}
    assert rows.writes == [] and rows.rows["GMAIL"]["connection_id"] == "ca_gmail"
    assert client.links == [], "the same path as /api/composio/connect: no sign-in link"


class _AccountsByConfig(_Accounts):
    """Composio's accounts when the query names an auth config: only that config's."""

    def list(self, **query):
        self.queries.append(query)
        if query.get("auth_config_ids"):
            return SimpleNamespace(items=[])
        return SimpleNamespace(items=list(self.items))


def test_a_live_account_under_another_auth_config_is_still_already_connected(routes):
    rows = _Workspace({"app_name": "GMAIL", "status": "active", "connection_id": "ca_other"}, auth_config_id="ac_stored")
    client = _Client()
    client.composio = SimpleNamespace(connected_accounts=_AccountsByConfig([_account("ca_other", "ACTIVE")]))
    _wire(routes, rows, client)

    answer = routes.composio.initiate_connection(app_name="gmail", request=None, ctx=CTX, db=None)

    assert answer.redirect_url == "" and rows.writes == [] and client.links == []
    queried = client.composio.connected_accounts.queries
    assert queried[0]["auth_config_ids"] == ["ac_stored"] and "auth_config_ids" not in queried[1]


def test_connect_on_a_new_app_starts_a_sign_in_and_leaves_the_row_pending(routes):
    rows = _Workspace()
    client = _Client()
    _wire(routes, rows, client)

    answer = routes.composio.initiate_connection(app_name="notion", request=None, ctx=CTX, db=None)

    assert answer.redirect_url and answer.auth_config_id == "ac_new"
    assert rows.rows["NOTION"]["status"] == "pending"
    assert client.composio.connected_accounts.queries, "Composio is asked first, whatever the row says"
    assert routes.fired.first_integration == []


@pytest.mark.parametrize("row", [{"app_name": "GMAIL", "status": "pending"}, None], ids=["missed-callback", "no-row"])
def test_connect_on_an_app_composio_already_holds_connects_it_without_a_sign_in(routes, row):
    rows = _Workspace(row) if row else _Workspace()
    client = _Client(_account("ca_gmail", "ACTIVE"))
    _wire(routes, rows, client)

    first = routes.composio.initiate_connection(app_name="gmail", request=None, ctx=CTX, db=None)
    second = routes.composio.initiate_connection(app_name="gmail", request=None, ctx=CTX, db=None)

    assert (first.redirect_url, second.redirect_url) == ("", "")
    assert (rows.rows["GMAIL"]["status"], rows.rows["GMAIL"]["connection_id"]) == ("active", "ca_gmail")
    assert routes.fired.first_integration == [WS], "the on-connected effects fire once"
    assert client.links == [], "no second sign-in"


class _AccountsPastThePage(_Accounts):
    """Composio's accounts where the live one is past the first page: only the paged,
    toolkit-wide listing (it asks with ``limit``) reaches it."""

    def list(self, **query):
        self.queries.append(query)
        return SimpleNamespace(items=list(self.items) if "limit" in query else [])


def test_a_live_account_past_the_first_page_is_found_with_no_stored_config(routes):
    rows = _Workspace({"app_name": "GMAIL", "status": "active", "connection_id": "ca_gmail"})
    client = _Client()
    client.composio = SimpleNamespace(connected_accounts=_AccountsPastThePage([_account("ca_gmail", "ACTIVE")]))
    _wire(routes, rows, client)

    answer = routes.composio.initiate_connection(app_name="gmail", request=None, ctx=CTX, db=None)

    assert answer.redirect_url == "" and rows.writes == [] and client.links == []


@pytest.mark.parametrize("where", ["link", "lookup"])
def test_a_connect_that_cannot_start_writes_nothing_and_names_the_app(routes, where):
    active = {"app_name": "GMAIL", "status": "active", "connection_id": "ca_gmail"}
    rows = _Workspace(active) if where == "lookup" else _Workspace()
    error = RuntimeError(SECRET_TEXT)
    client = _Client(list_error=error) if where == "lookup" else _Client(link_error=error)
    _wire(routes, rows, client)

    with pytest.raises(HTTPException) as refused:
        routes.composio.initiate_connection(app_name="gmail", request=None, ctx=CTX, db=None)

    assert refused.value.status_code == 503
    assert "GMAIL" in refused.value.detail and "try again" in refused.value.detail.lower()
    assert not any(part in refused.value.detail for part in ("400", "ac_secret_config", "composio.example", "Error code"))
    assert rows.writes == []


def test_connect_without_composio_configured_says_so_like_sync(routes):
    from core.composio.client import COMPOSIO_UNAVAILABLE_NO_KEY

    rows = _Workspace()
    _wire(routes, rows, _Client())
    routes.monkeypatch.setattr(routes.connect, "composio_available", lambda: False)
    routes.monkeypatch.setattr(routes.connect, "composio_unavailable_reason", lambda: COMPOSIO_UNAVAILABLE_NO_KEY)

    with pytest.raises(HTTPException) as refused:
        routes.composio.initiate_connection(app_name="gmail", request=None, ctx=CTX, db=None)

    assert (refused.value.status_code, refused.value.detail) == (400, COMPOSIO_UNAVAILABLE_NO_KEY)
    assert rows.writes == []


# --- US-103: Disconnect is honest -----------------------------------------------------------


class _DeletingAccounts:
    """Composio's accounts for one user across two pages, as the SDK pages them."""

    def __init__(self, pages):
        self.pages, self.deleted, self.queries = pages, [], []

    def list(self, **query):
        self.queries.append(query)
        index = int(query.get("cursor") or 0)
        cursor = str(index + 1) if index + 1 < len(self.pages) else None
        return SimpleNamespace(items=list(self.pages[index]), next_cursor=cursor)

    def delete(self, nanoid):
        self.deleted.append(nanoid)


def _real_client(sdk):
    import core.composio.client as cc

    client = cc.ComposioClient.__new__(cc.ComposioClient)
    client.api_key = "test-key-not-a-secret"
    client._composio = sdk  # the lazy ``composio`` property returns this once set
    client._auth_config_cache = {}
    client._auth_config_cache_ttl = 3600
    client._auth_config_miss_ttl = 30
    return client


def test_the_client_removes_every_account_for_the_app_in_any_status():
    accounts = _DeletingAccounts([
        [_account("ca_live", "ACTIVE", slug="github"), _account("ca_old", "EXPIRED", slug="github")],
        [_account("ca_other_cfg", "ACTIVE", slug="github"), _account("ca_slack", "ACTIVE", slug="slack")],
    ])
    client = _real_client(SimpleNamespace(connected_accounts=accounts))

    assert client.disconnect_app(C1, "GITHUB") == 3
    assert accounts.deleted == ["ca_live", "ca_old", "ca_other_cfg"], "never another app's account"
    assert all(q["user_ids"] == [C1] and q["toolkit_slugs"] == ["github"] for q in accounts.queries)


def test_the_client_tells_none_from_an_error():
    none = _real_client(SimpleNamespace(connected_accounts=_DeletingAccounts([[]])))
    assert none.disconnect_app(C1, "GITHUB") == 0

    broken = _real_client(SimpleNamespace(connected_accounts=_Accounts([], error=RuntimeError("503 from Composio"))))
    with pytest.raises(RuntimeError):
        broken.disconnect_app(C1, "GITHUB")


class _EndlessAccounts(_DeletingAccounts):
    """Composio always answering one more page."""

    def list(self, **query):
        self.queries.append(query)
        return SimpleNamespace(items=[_account(f"ca_{len(self.queries)}", "ACTIVE", slug="github")], next_cursor="more")


def test_an_account_list_cut_off_at_the_page_limit_is_never_taken_as_whole(routes):
    from core.composio.auth_config_lookup import AccountListIncomplete, every_toolkit_account

    with pytest.raises(AccountListIncomplete):
        every_toolkit_account(SimpleNamespace(connected_accounts=_EndlessAccounts([])), C1, "github")

    accounts = _EndlessAccounts([])
    rows = _Workspace({"app_name": "GITHUB", "status": "active", "connection_id": "ca_gh"})
    _wire(routes, rows, _real_client(SimpleNamespace(connected_accounts=accounts)))
    with pytest.raises(HTTPException) as refused:
        routes.composio.disconnect_app(app_name="github", ctx=CTX, db=None)

    assert refused.value.status_code == 503 and "not disconnected" in refused.value.detail
    assert accounts.deleted == [] and rows.writes == [] and rows.rows["GITHUB"]["status"] == "active"


@pytest.fixture()
def switched(routes):
    """The trigger switch-off the disconnect route runs, recorded instead of run."""
    import core.composio.app_triggers as app_triggers

    calls = []
    routes.monkeypatch.setattr(app_triggers, "switch_off_app_triggers", lambda db, client, pk, app: calls.append((pk, app)))
    return calls


@pytest.mark.parametrize("removed", [2, 0])
def test_disconnect_marks_the_row_once_composio_holds_no_account(routes, switched, removed):
    rows = _Workspace({"app_name": "GITHUB", "status": "active", "connection_id": "ca_gh"})
    client = _Client(removed=removed)
    _wire(routes, rows, client)

    answer = routes.composio.disconnect_app(app_name="github", ctx=CTX, db=None)

    assert answer == {"status": "disconnected", "app_name": "GITHUB"}
    assert client.disconnected == [(C1, "GITHUB")]
    assert (rows.rows["GITHUB"]["status"], rows.rows["GITHUB"]["connection_id"]) == ("added", None)
    assert switched == [(11, "GITHUB")]


def test_a_switch_off_that_fails_still_leaves_the_row_disconnected(routes):
    import core.composio.app_triggers as app_triggers

    def failing(db, client, pk, app):
        raise RuntimeError("trigger_subscriptions is locked")

    rows = _Workspace({"app_name": "GITHUB", "status": "active", "connection_id": "ca_gh"})
    _wire(routes, rows, _Client(removed=1))
    routes.monkeypatch.setattr(app_triggers, "switch_off_app_triggers", failing)
    db = SimpleNamespace(rolled_back=[])
    db.rollback = lambda: db.rolled_back.append(True)

    answer = routes.composio.disconnect_app(app_name="github", ctx=CTX, db=db)

    assert answer == {"status": "disconnected", "app_name": "GITHUB"}
    assert (rows.rows["GITHUB"]["status"], rows.rows["GITHUB"]["connection_id"]) == ("added", None)
    assert db.rolled_back == [True], "the half-done switch-off is rolled back"


def test_disconnect_that_cannot_reach_composio_leaves_the_row_as_it_was(routes, switched):
    rows = _Workspace({"app_name": "GITHUB", "status": "active", "connection_id": "ca_gh"})
    _wire(routes, rows, _Client(disconnect_error=RuntimeError(SECRET_TEXT)))

    with pytest.raises(HTTPException) as refused:
        routes.composio.disconnect_app(app_name="github", ctx=CTX, db=None)

    assert refused.value.status_code == 503
    assert "GITHUB" in refused.value.detail and "not disconnected" in refused.value.detail
    assert "ac_secret_config" not in refused.value.detail
    assert rows.writes == [] and rows.rows["GITHUB"]["status"] == "active"
    assert switched == [], "nothing is switched off when the accounts were not removed"


# --- US-103 against the real database: whose subscriptions, and nothing else ---------------


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


class _Unsubscribing:
    def __init__(self, failing=()):
        self.failing, self.unsubscribed = set(failing), []

    def unsubscribe_trigger(self, subscription_id):
        self.unsubscribed.append(subscription_id)
        if subscription_id in self.failing:
            raise RuntimeError("Composio could not drop it")
        return True

    def disconnect_app(self, entity_id, app):
        return 1


@pytest.fixture
def two_workspaces(new_session):
    """Two workspaces, each with an app connected, its triggers and the next app's, an agent
    with the app assigned and an action switch; the app's catalogue entry lists its triggers."""
    from sqlalchemy import text

    from core.models.composio import AgentAppFeature, ComposioConnection, ComposioEntity, TriggerSubscription
    from core.models.composio_cache import ComposioAppCache

    tag = uuid.uuid4().hex[:8].upper()
    app, other, uncached = f"W1A{tag}", f"W1B{tag}", f"W1C{tag}"
    seed = SimpleNamespace(app=app, other=other, uncached=uncached, workspaces=[], entities=[], agents=[])
    s = new_session()
    s.add(ComposioAppCache(app_name=app, app_slug=app.lower(), display_name=app, categories=[], auth_schemes=[],
                           app_metadata={"triggers": [{"name": f"{app}_PUSH", "display_name": "Push"}, f"{app}_STAR"]}))
    for n in range(2):
        ws = uuid.uuid4()
        s.execute(text("INSERT INTO workspaces (id, name) VALUES (CAST(:id AS uuid), 'prd286-w1')"), {"id": str(ws)})
        agent = s.execute(text("INSERT INTO agents (name, agent_type, workspace_id, status) "
                               "VALUES ('Builder', 'custom', CAST(:w AS uuid), 'active') RETURNING id"), {"w": str(ws)}).scalar()
        entity = ComposioEntity(workspace_id=ws, composio_entity_id=f"prd286-{tag}-{n}")
        s.add(entity)
        s.flush()
        s.add(ComposioConnection(entity_id=entity.id, app_name=app, status="active", connection_id=f"ca_{n}"))
        for trigger in (f"{app}_PUSH", f"{app.lower()}_star", f"{other}_PUSH", f"{uncached}_EVENT"):
            s.add(TriggerSubscription(entity_id=entity.id, trigger_name=trigger, callback_url="https://example.invalid/hook",
                                      composio_subscription_id=f"ti_{n}_{trigger.lower()}", is_active=True))
        s.add(AgentAppFeature(agent_id=agent, app_name=app, action_name=f"{app}_LIST_REPOS", enabled=True))
        s.execute(text("INSERT INTO agent_app_assignments (agent_id, app_name, app_type, is_active) "
                       "VALUES (:a, :app, 'EXTERNAL', true)"), {"a": agent, "app": app})
        seed.workspaces.append(ws)
        seed.entities.append(entity.id)
        seed.agents.append(agent)
    s.commit()
    s.close()
    yield seed
    s = new_session.sweep()
    for table in ("agent_app_assignments", "agent_app_features"):
        s.execute(text(f"DELETE FROM {table} WHERE agent_id = ANY(:a)"), {"a": seed.agents})  # noqa: S608
    for table in ("trigger_subscriptions", "composio_connections"):
        s.execute(text(f"DELETE FROM {table} WHERE entity_id = ANY(:e)"), {"e": seed.entities})  # noqa: S608
    s.execute(text("DELETE FROM composio_entities WHERE id = ANY(:e)"), {"e": seed.entities})
    s.execute(text("DELETE FROM composio_apps_cache WHERE app_name = :app"), {"app": app})
    for ws in seed.workspaces:
        s.execute(text("DELETE FROM agents WHERE workspace_id = CAST(:id AS uuid)"), {"id": str(ws)})
        s.execute(text("DELETE FROM workspaces WHERE id = CAST(:id AS uuid)"), {"id": str(ws)})
    s.commit()
    s.close()


def _active_triggers(session, entity_id):
    from core.models.composio import TriggerSubscription

    rows = session.query(TriggerSubscription).filter(TriggerSubscription.entity_id == entity_id).all()
    return sorted(r.trigger_name for r in rows if r.is_active)


def test_disconnect_switches_off_only_this_workspaces_triggers_for_the_app(two_workspaces, new_session, monkeypatch):
    import tests.conftest as _conftest

    _conftest._restore_real_app_modules()
    from api import composio as composio_api
    from core.models.composio import AgentAppFeature, ComposioConnection

    seed = two_workspaces
    client = _Unsubscribing(failing={f"ti_0_{seed.app.lower()}_push"})
    monkeypatch.setattr(composio_api, "get_composio_client", lambda: client)
    s = new_session()

    answer = composio_api.disconnect_app(app_name=seed.app.lower(), ctx=SimpleNamespace(workspace_id=seed.workspaces[0]), db=s)

    assert answer == {"status": "disconnected", "app_name": seed.app}
    check = new_session()
    mine, theirs = seed.entities
    assert _active_triggers(check, mine) == sorted([f"{seed.other}_PUSH", f"{seed.uncached}_EVENT"])
    assert _active_triggers(check, theirs) == sorted([f"{seed.app}_PUSH", f"{seed.app.lower()}_star",
                                                      f"{seed.other}_PUSH", f"{seed.uncached}_EVENT"])
    assert sorted(client.unsubscribed) == sorted([f"ti_0_{seed.app.lower()}_push", f"ti_0_{seed.app.lower()}_star"]), \
        "a Composio failure on one is logged and the rest still go"
    row = check.query(ComposioConnection).filter(ComposioConnection.entity_id == mine).one()
    assert (row.status, row.connection_id) == ("added", None)
    other_row = check.query(ComposioConnection).filter(ComposioConnection.entity_id == theirs).one()
    assert (other_row.status, other_row.connection_id) == ("active", "ca_1")
    features = check.query(AgentAppFeature).filter(AgentAppFeature.agent_id.in_(seed.agents)).all()
    assert [(f.app_name, f.enabled) for f in features] == [(seed.app, True)] * 2
    from sqlalchemy import text

    assigned = check.execute(text("SELECT count(*) FROM agent_app_assignments WHERE agent_id = ANY(:a) AND is_active"),
                             {"a": seed.agents}).scalar()
    assert assigned == 2, "the agents keep the app assigned"


def test_the_change_to_active_is_made_once(two_workspaces, new_session):
    from sqlalchemy import text

    from core.composio.entity_manager import EntityManager
    from core.models.composio import ComposioConnection

    seed = two_workspaces
    mine, theirs = seed.entities
    s = new_session()
    s.execute(text("UPDATE composio_connections SET status = 'pending', connection_id = NULL, connected_at = NULL "
                   "WHERE entity_id = :e"), {"e": mine})
    s.commit()

    first = EntityManager(new_session()).mark_connected(mine, seed.app.lower(), "ca_won")
    second = EntityManager(new_session()).mark_connected(mine, seed.app, "ca_late")

    assert (first, second) == (True, False)
    check = new_session()
    row = check.query(ComposioConnection).filter(ComposioConnection.entity_id == mine).one()
    assert (row.status, row.connection_id) == ("active", "ca_won")
    assert row.connected_at is not None
    other = check.query(ComposioConnection).filter(ComposioConnection.entity_id == theirs).one()
    assert (other.status, other.connection_id) == ("active", "ca_1")
