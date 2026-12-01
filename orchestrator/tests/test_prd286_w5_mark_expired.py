"""PRD-286 Wave 5 (§4.7) — a connection that died at the provider is ``expired``, written in one place.

* The one function (``core.composio.expired_connections.mark_expired``) asks Composio first: a live
  account, a Composio that cannot answer or is not configured, or a row that is not ``active``
  changes nothing. Otherwise one conditional UPDATE marks the row, and only the call that changed it
  tells the owner, once.
* The owner is told by one ``app_sign_in_expired`` notification (decision D5): its title, message,
  link and status; a failure to tell is logged and leaves the row expired. The push mapping, its
  line and its switch (the event follows the person's approval switch until it has its own).
* Reads: ``needs_connecting`` lists expired apps first, with ``reason``, even with no agent; Auto's
  list says so; the Tools page and the catalogue treat an expired app as not connected; the agent
  read marks it not connected.
* Connect on an expired row signs in again and ends ``active``; Disconnect ends ``disconnected``.

Fakes at the ``EntityManager`` and Composio boundaries; the reads and the UPDATE on the real database.
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from types import SimpleNamespace

import pytest

from tests.test_prd286_w1_connected_means_connected import (  # noqa: F401 (engine, routes, switched, two_workspaces: fixtures)
    CTX, WS, _account, _Client, _wire, _Workspace, engine, routes, switched, two_workspaces,
)
from tests.test_prd286_w2_workspace_apps import _agents_api, _ctx, w2  # noqa: F401 (w2: a fixture)

ENTITY = {"id": 11, "composio_entity_id": "entity-c1", "workspace_id": WS}
CONFIGURED = SimpleNamespace(composio=object())


# --- the one function, at its boundaries -------------------------------------------------------


class _Row:
    """The ``EntityManager`` surface ``mark_expired`` uses, over one app's row in memory."""

    def __init__(self, status="active", auth_config_id=None, connection_id="ca_gmail"):
        self.status, self.changes, self.connection_id = status, 0, connection_id
        self.meta = {"auth_config_id": auth_config_id} if auth_config_id else {}

    def get_entity_connections(self, entity_id):
        return [{"app_name": "GMAIL", "status": self.status, "connection_id": self.connection_id}]

    def get_connection_metadata(self, entity_id, app_name):
        return dict(self.meta)

    def mark_expired(self, entity_id, app_name):
        """The conditional change: only an ``active`` row changes."""
        if self.status != "active":
            return False
        self.status, self.changes = "expired", self.changes + 1
        return True


@pytest.fixture
def marking(monkeypatch):
    """``mark(app, client)`` runs the one function over ``row``; ``live`` is what Composio answers
    (``error`` raised instead), ``asked`` each lookup, ``told`` each notice; ``no_sign_in`` the apps
    the catalogue says need no sign-in."""
    from core.composio import expired_connections

    state = SimpleNamespace(row=_Row(), live=None, error=None, asked=[], told=[], no_sign_in=set())

    def live_account(client, entity_id, app, auth_config_id):
        state.asked.append((entity_id, app, auth_config_id))
        if state.error:
            raise state.error
        return state.live

    monkeypatch.setattr(expired_connections, "EntityManager", lambda db: state.row)
    monkeypatch.setattr(expired_connections, "live_account", live_account)
    monkeypatch.setattr(expired_connections, "no_sign_in_apps", lambda db, apps: state.no_sign_in & set(apps))
    state.mark = lambda app="gmail", client=CONFIGURED: expired_connections.mark_expired(
        None, client, ENTITY, app, notify=lambda ws, name: state.told.append((ws, name)))
    return state


def test_a_live_account_at_composio_changes_nothing(marking):
    marking.live = _account("ca_live", "ACTIVE")

    assert marking.mark() is False
    assert marking.row.status == "active" and marking.told == []
    assert marking.asked == [("entity-c1", "GMAIL", None)]


def test_no_live_account_marks_the_row_expired_and_tells_the_owner(marking):
    marking.row = _Row(auth_config_id="ac_gmail")

    assert marking.mark("gmail") is True
    assert marking.row.status == "expired"
    assert marking.asked == [("entity-c1", "GMAIL", "ac_gmail")], "the stored auth config is the exact key"
    assert marking.told == [(WS, "GMAIL")]


def test_marked_twice_the_row_changes_once_and_the_owner_is_told_once(marking):
    assert [marking.mark(), marking.mark()] == [True, False]
    assert marking.row.changes == 1 and marking.told == [(WS, "GMAIL")]


def test_a_composio_that_cannot_answer_changes_nothing(marking, caplog):
    marking.error = RuntimeError("Composio is down")

    with caplog.at_level(logging.ERROR, logger="core.composio.expired_connections"):
        assert marking.mark() is False

    assert marking.row.status == "active" and marking.told == []
    assert "row is left as it is" in caplog.text


@pytest.mark.parametrize("client", [None, SimpleNamespace(composio=None)])
def test_a_composio_that_is_not_configured_is_never_asked_and_changes_nothing(marking, client):
    assert marking.mark(client=client) is False
    assert marking.asked == [] and marking.row.status == "active" and marking.told == []


@pytest.mark.parametrize("status", ["pending", "disconnected", "expired"])
def test_a_row_that_is_not_active_changes_nothing_and_tells_no_one(marking, status):
    marking.row = _Row(status)

    assert marking.mark() is False
    assert marking.row.status == status and marking.told == []


def test_an_app_that_needs_no_sign_in_is_never_marked_and_composio_is_not_asked(marking):
    marking.no_sign_in = {"GMAIL"}

    assert marking.mark() is False
    assert marking.asked == [] and marking.row.status == "active" and marking.told == []


@pytest.mark.parametrize("connection_id", [None, ""])
def test_a_row_with_no_account_id_is_never_marked_and_composio_is_not_asked(marking, connection_id):
    marking.row = _Row(connection_id=connection_id)

    assert marking.mark() is False
    assert marking.asked == [] and marking.row.status == "active" and marking.told == []


def test_with_no_notify_given_the_owner_is_told_through_the_notice(marking, monkeypatch):
    from core.composio import expired_connections, expiry_notice

    sent = []
    monkeypatch.setattr(expiry_notice, "notify_expired", lambda ws, app: sent.append((ws, app)))

    assert expired_connections.mark_expired(None, CONFIGURED, ENTITY, "gmail") is True
    assert sent == [(WS, "GMAIL")]


# --- the one function on the real database -----------------------------------------------------


def _row(session, entity_pk):
    from core.models.composio import ComposioConnection

    return session.query(ComposioConnection).filter(ComposioConnection.entity_id == entity_pk).one()


def _entity(seed, n=0):
    return {"id": seed.entities[n], "composio_entity_id": f"entity-{n}", "workspace_id": seed.workspaces[n]}


def test_the_change_to_expired_is_made_once_and_only_on_an_active_row(two_workspaces, new_session):  # noqa: F811
    from sqlalchemy import text

    from core.composio.entity_manager import EntityManager

    seed = two_workspaces
    mine, theirs = seed.entities

    first = EntityManager(new_session()).mark_expired(mine, seed.app.lower())
    second = EntityManager(new_session()).mark_expired(mine, seed.app)

    assert (first, second) == (True, False)
    check = new_session()
    assert (_row(check, mine).status, _row(check, mine).connection_id) == ("expired", "ca_0"), "the account id is kept"
    assert _row(check, theirs).status == "active", "the other workspace's row is left alone"
    s = new_session()
    s.execute(text("UPDATE composio_connections SET status = 'pending' WHERE entity_id = :e"), {"e": theirs})
    s.commit()
    assert EntityManager(new_session()).mark_expired(theirs, seed.app) is False
    assert _row(new_session(), theirs).status == "pending"


def test_two_detectors_at_once_make_one_change_and_one_notice(two_workspaces, new_session):  # noqa: F811
    from core.composio.expired_connections import mark_expired

    seed, told = two_workspaces, []
    notify = lambda ws, app: told.append((ws, app))  # noqa: E731

    answers = [mark_expired(new_session(), _Client(), _entity(seed), seed.app, notify=notify) for _ in range(2)]

    assert answers == [True, False]
    assert told == [(seed.workspaces[0], seed.app)]
    assert _row(new_session(), seed.entities[0]).status == "expired"


@pytest.fixture
def no_sign_in(two_workspaces, new_session):  # noqa: F811
    """Wave 1's first workspace also has an app that needs no sign-in, ``active`` with no account
    id, as the install cascade activates it."""
    from sqlalchemy import text

    from core.models.composio import ComposioConnection
    from core.models.composio_cache import ComposioAppCache

    seed = two_workspaces
    seed.search = f"W5S{uuid.uuid4().hex[:8].upper()}"
    s = new_session()
    s.add(ComposioAppCache(app_name=seed.search, app_slug=seed.search.lower(), display_name="Search", categories=[],
                           auth_schemes=["NO_AUTH"]))
    s.add(ComposioConnection(entity_id=seed.entities[0], app_name=seed.search, status="active"))
    s.commit()
    s.close()
    yield seed
    t = new_session.sweep()
    t.execute(text("DELETE FROM composio_connections WHERE app_name = :a"), {"a": seed.search})
    t.execute(text("DELETE FROM composio_apps_cache WHERE app_name = :a"), {"a": seed.search})
    t.commit()
    t.close()


def _statuses(session_factory, entity_pk):
    from core.models.composio import ComposioConnection

    rows = session_factory().query(ComposioConnection).filter(ComposioConnection.entity_id == entity_pk).all()
    return {row.app_name: row.status for row in rows}


def test_an_active_app_that_needs_no_sign_in_is_never_marked_but_a_normal_row_is(no_sign_in, new_session):
    from core.composio.expired_connections import mark_expired, no_sign_in_apps

    seed, told = no_sign_in, []
    notify = lambda ws, app: told.append(app)  # noqa: E731

    assert no_sign_in_apps(new_session(), [seed.search.lower(), seed.app]) == {seed.search}
    assert mark_expired(new_session(), _Client(), _entity(seed), seed.search, notify=notify) is False
    assert mark_expired(new_session(), _Client(), _entity(seed), seed.app, notify=notify) is True

    assert _statuses(new_session, seed.entities[0]) == {seed.search: "active", seed.app: "expired"}
    assert told == [seed.app]


def test_a_live_account_at_composio_leaves_the_real_row_active(two_workspaces, new_session):  # noqa: F811
    from core.composio.expired_connections import mark_expired

    seed = two_workspaces
    client = _Client(_account("ca_0", "ACTIVE", slug=seed.app.lower()))

    assert mark_expired(new_session(), client, _entity(seed), seed.app, notify=pytest.fail) is False
    assert _row(new_session(), seed.entities[0]).status == "active"


# --- the notice (decision D5) ------------------------------------------------------------------


class _Session:
    """The notice's own session: the catalogue names the app ``shown``."""

    def __init__(self, shown="Gmail"):
        self.shown, self.done = shown, []

    def query(self, *columns):
        return self

    def filter(self, *criteria):
        return self

    def scalar(self):
        return self.shown

    def commit(self):
        self.done.append("commit")

    def rollback(self):
        self.done.append("rollback")

    def close(self):
        self.done.append("close")


@pytest.fixture
def dispatched(monkeypatch):
    """Each dispatch the notice makes, as (workspace, the dispatch's arguments); ``fail`` raises."""
    import core.services.notification_dispatcher as dispatcher_module

    state = SimpleNamespace(calls=[], fail=None)

    class _Dispatcher:
        def __init__(self, db, workspace_id):
            self.workspace_id = workspace_id

        async def dispatch(self, **kwargs):
            if state.fail:
                raise state.fail
            state.calls.append((self.workspace_id, kwargs))
            return {"dispatched_to": ["in_app"]}

    monkeypatch.setattr(dispatcher_module, "NotificationDispatcher", _Dispatcher)
    return state


def test_the_notice_is_one_dispatch_with_its_event_title_message_and_link(dispatched):
    from core.composio.expiry_notice import dispatch_expired

    session = _Session()
    asyncio.run(dispatch_expired(WS, "gmail", session_factory=lambda: session))

    assert dispatched.calls == [(str(WS), {
        "event_type": "app_sign_in_expired", "title": "Gmail's sign-in has expired",
        "message": "Reconnect Gmail on Tools & Integrations so its agents can use it again.",
        "link_type": "app_connection", "link_id": "gmail", "status": "action_required",
    })]
    assert session.done == ["commit", "close"], "the dispatcher never commits: the notice does, once"


def test_an_app_the_catalogue_does_not_hold_is_named_in_words(dispatched):
    from core.composio.expiry_notice import dispatch_expired

    asyncio.run(dispatch_expired(WS, "GOOGLE_DRIVE", session_factory=lambda: _Session(shown=None)))

    (_, said), = dispatched.calls
    assert said["title"] == "Google Drive's sign-in has expired" and said["link_id"] == "google_drive"


def test_a_notice_that_fails_is_logged_and_never_raised(dispatched, caplog):
    from core.composio.expiry_notice import dispatch_expired

    dispatched.fail = RuntimeError("the bell is down")
    session = _Session()
    with caplog.at_level(logging.ERROR, logger="core.composio.expiry_notice"):
        asyncio.run(dispatch_expired(WS, "gmail", session_factory=lambda: session))

    assert session.done == ["rollback", "close"]
    assert "was not sent" in caplog.text


def test_a_notice_that_fails_leaves_the_row_expired(two_workspaces, new_session, dispatched, monkeypatch, caplog):  # noqa: F811
    from core.composio import expiry_notice
    from core.composio.expired_connections import mark_expired

    dispatched.fail = RuntimeError("the bell is down")
    monkeypatch.setattr(expiry_notice, "_default_session_factory", lambda: new_session)
    seed = two_workspaces
    with caplog.at_level(logging.ERROR, logger="core.composio.expiry_notice"):
        assert mark_expired(new_session(), _Client(), _entity(seed), seed.app) is True

    assert _row(new_session(), seed.entities[0]).status == "expired"
    assert "was not sent" in caplog.text


def test_on_a_running_loop_the_notice_is_a_task_the_caller_does_not_wait_for(dispatched, monkeypatch):
    from core.composio import expiry_notice

    monkeypatch.setattr(expiry_notice, "_default_session_factory", lambda: _Session)

    async def detector():
        expiry_notice.notify_expired(WS, "gmail")
        assert dispatched.calls == [], "the caller is not held up"
        await asyncio.gather(*list(expiry_notice._PENDING))

    asyncio.run(detector())

    assert [said["link_id"] for _, said in dispatched.calls] == ["gmail"]


def test_the_event_is_valid_and_pushes_as_needs_answer_with_its_line():
    from core.services.notification_dispatcher import VALID_EVENT_TYPES
    from services.push import payload
    from services.push.preferences import PUSH_SWITCH_EVENTS

    assert "app_sign_in_expired" in VALID_EVENT_TYPES
    assert payload.push_type_for("app_sign_in_expired") == "needs_answer"
    assert "app_sign_in_expired" in payload.PUSH_TYPE_EVENTS["needs_answer"]
    assert payload.GENERIC_LINES["app_sign_in_expired"] == payload.SIGN_IN_EXPIRED_LINE == "An app needs reconnecting"
    assert payload.FOLLOWS_SWITCH == {"app_sign_in_expired": "approval_pending"}
    assert "app_sign_in_expired" in PUSH_SWITCH_EVENTS


def test_a_persons_approval_switch_shows_on_the_new_event_until_it_has_its_own():
    from services.push.preferences import with_push_defaults

    def push(event, enabled):
        return {"event_type": event, "destination": "push", "enabled": enabled, "channel_connection_id": None}

    def switch(rows, event):
        return next(r["enabled"] for r in with_push_defaults(rows) if r["event_type"] == event and r["destination"] == "push")

    assert switch([push("approval_pending", False)], "app_sign_in_expired") is False
    assert switch([push("approval_pending", False), push("app_sign_in_expired", True)], "app_sign_in_expired") is True
    assert switch([], "app_sign_in_expired") is True


class _Switches:
    """The fan-out's session: its push-switch query answers ``rows`` (person, enabled, event)."""

    def __init__(self, rows):
        self.rows, self.asked = rows, []

    def execute(self, statement, params):
        self.asked.append(params)
        return SimpleNamespace(fetchall=lambda: list(self.rows))


def test_the_fanout_reads_the_approval_switch_for_a_person_with_no_row_of_their_own():
    from services.push.fanout import _switched_off

    db = _Switches([(7, False, "approval_pending"), (8, False, "approval_pending"), (8, True, "app_sign_in_expired")])

    off = _switched_off(db, SimpleNamespace(event_type="app_sign_in_expired", workspace_id=WS), [7, 8, 9])

    assert off == {7}, "8's own switch for the event wins; 9 has none, so the default (on) holds"
    assert db.asked[0]["events"] == ["app_sign_in_expired", "approval_pending"]


def test_no_other_event_reads_another_events_switch():
    from services.push.fanout import _switched_off

    db = _Switches([])
    _switched_off(db, SimpleNamespace(event_type="question_pending", workspace_id=WS), [7])

    assert db.asked[0]["events"] == ["question_pending"]


# --- the reads: an expired app needs connecting, and is not connected --------------------------


def _expire(session_factory, entity_pk, app):
    from sqlalchemy import text

    s = session_factory()
    s.execute(text("UPDATE composio_connections SET status = 'expired' WHERE entity_id = :e AND app_name = :app"),
              {"e": entity_pk, "app": app})
    s.commit()
    s.close()


def _add_expired(session_factory, entity_pk, app):
    from core.models.composio import ComposioConnection

    s = session_factory()
    s.add(ComposioConnection(entity_id=entity_pk, app_name=app, status="expired", connection_id=f"ca_{app.lower()}"))
    s.commit()
    s.close()


def test_expired_apps_come_first_with_their_reason_even_with_no_agent(w2, new_session):  # noqa: F811
    from core.composio.workspace_apps import needs_connecting

    lonely = f"W5E{uuid.uuid4().hex[:8].upper()}"
    _expire(new_session, w2.entities[0], w2.app)
    _add_expired(new_session, w2.entities[0], lonely)

    waiting = needs_connecting(new_session(), w2.workspaces[0])

    expired_first = sorted([w2.app, lonely])
    assert [(e["app_name"], e["reason"]) for e in waiting] == [
        *((app, "expired") for app in expired_first), (w2.need, "agents")]
    by_app = {e["app_name"]: e for e in waiting}
    assert by_app[w2.app]["agents"] == [{"id": w2.agents[0], "name": "Builder"}], "expired wins over agents"
    assert by_app[lonely]["agents"] == [] and by_app[lonely]["display_name"] == lonely
    assert [e["app_name"] for e in needs_connecting(new_session(), w2.workspaces[1])] == [w2.theirs]


def test_auto_lists_an_expired_app_with_its_reason_and_offers_to_reconnect_it(w2, new_session):  # noqa: F811
    from modules.tools.discovery.handlers_workspace import CONNECTED_APPS_NOTE, list_connected_apps

    _expire(new_session, w2.entities[0], w2.app)

    answer = asyncio.run(list_connected_apps(new_session(), w2.workspaces[0], {}))

    assert answer["connected_apps"] == [] and answer["count"] == 0
    assert answer["needs_connecting"] == [
        {"app_name": w2.app, "display_name": w2.app, "agents": ["Builder"], "reason": "expired"},
        {"app_name": w2.need, "display_name": "Need", "agents": ["Builder", "Writer"], "reason": "agents"},
    ]
    assert "reason 'expired'" in CONNECTED_APPS_NOTE and "platform_connect_app" in CONNECTED_APPS_NOTE


def test_the_tools_page_and_the_catalogue_treat_an_expired_app_as_not_connected(w2, routes, new_session):  # noqa: F811
    from sqlalchemy import text

    _expire(new_session, w2.entities[0], w2.app)
    routes.monkeypatch.setattr(routes.tools, "get_composio_client", lambda: pytest.fail("nothing is pending"))
    s = new_session()  # Wave 1's seed lists a trigger as a bare name; the catalogue's answer takes objects only
    s.execute(text("UPDATE composio_apps_cache SET metadata = CAST('{}' AS jsonb) WHERE app_name = :app"), {"app": w2.app})
    s.commit()

    listed = routes.tools.connected(ctx=_ctx(w2), db=new_session())
    left = routes.tools.marketplace(category=None, search=w2.app[3:], limit=100, offset=0, exclude_connected=True,
                                    ctx=_ctx(w2), db=new_session())

    assert listed["apps"] == [] and listed["total"] == 0
    assert [(e["app_name"], e["reason"]) for e in listed["needs_connecting"]] == [(w2.app, "expired"), (w2.need, "agents")]
    assert w2.app in [a.app_name for a in left.apps], "an expired app is offered in the catalogue again"


def test_the_agent_read_marks_an_expired_app_not_connected(w2, new_session):  # noqa: F811
    from core.models import Agent

    _expire(new_session, w2.entities[0], w2.app)
    api = _agents_api()
    s = new_session()
    builder = s.query(Agent).filter(Agent.id == w2.agents[0]).one()

    tools = api._build_agent_tools_list(builder, s, api.active_app_names(s, w2.workspaces[0]))

    assert sorted((t["name"], t["connected"]) for t in tools) == sorted([(w2.app, False), (w2.need, False)])


# --- Connect and Disconnect on an expired row -------------------------------------------------


def test_reconnect_on_an_expired_row_signs_in_again_and_ends_active(routes):  # noqa: F811
    rows = _Workspace({"app_name": "GMAIL", "status": "expired", "connection_id": "ca_gone"}, auth_config_id="ac_gmail")
    client = _Client(_account("ca_gone", "EXPIRED"))
    _wire(routes, rows, client)

    started = routes.composio.initiate_connection(app_name="gmail", request=None, ctx=CTX, db=None)

    assert started.redirect_url == "https://connect.composio.example/link"
    assert (rows.rows["GMAIL"]["status"], rows.rows["GMAIL"]["connection_id"]) == ("pending", None)
    client.composio.connected_accounts.items = [_account("ca_new", "ACTIVE")]

    settled = routes.composio.connection_callback(app_name="gmail", ctx=CTX, db=None)

    assert settled["connected"] is True
    assert (rows.rows["GMAIL"]["status"], rows.rows["GMAIL"]["connection_id"]) == ("active", "ca_new")


def test_connect_on_an_expired_row_composio_holds_again_connects_it_without_a_sign_in(routes):  # noqa: F811
    rows = _Workspace({"app_name": "GMAIL", "status": "expired", "connection_id": "ca_gmail"}, auth_config_id="ac_gmail")
    client = _Client(_account("ca_gmail", "ACTIVE"))
    _wire(routes, rows, client)

    answer = routes.composio.initiate_connection(app_name="gmail", request=None, ctx=CTX, db=None)

    assert answer.redirect_url == "" and client.links == []
    assert (rows.rows["GMAIL"]["status"], rows.rows["GMAIL"]["connection_id"]) == ("active", "ca_gmail")


def test_disconnect_on_an_expired_row_ends_disconnected(routes, switched):  # noqa: F811
    rows = _Workspace({"app_name": "GMAIL", "status": "expired", "connection_id": "ca_gone"})
    client = _Client(removed=1)
    _wire(routes, rows, client)

    answer = routes.composio.disconnect_app(app_name="gmail", ctx=CTX, db=None)

    assert answer == {"status": "disconnected", "app_name": "GMAIL"}
    assert (rows.rows["GMAIL"]["status"], rows.rows["GMAIL"]["connection_id"]) == ("disconnected", None)
    assert switched == [(11, "GMAIL")]
