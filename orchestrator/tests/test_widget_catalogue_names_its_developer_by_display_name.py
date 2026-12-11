"""The widget catalogue names a widget's developer by display name, never by an email address.

``create_widget`` stores the developer's display name (None when the person has none), and a widget stored
earlier with an address as its developer's name reads with no name. The catalogue is read by every workspace.

The handlers are driven with a stand-in session (the catalogue's tables are not part of the test schema) and
with the caller's ``users.id`` patched at the one seam that resolves it, ``_get_user_db_id``.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from types import SimpleNamespace as NS

import pytest

DEVELOPER, READER = 7, 99
NOW = datetime(2026, 12, 1, tzinfo=timezone.utc)
WIDGET_ID = uuid.uuid4()
ADDRESS = "ada@example.com"


class _Query:
    """Every filter, order and page step answers the same rows."""

    def __init__(self, rows):
        self.rows = rows

    def filter(self, *conditions):
        return self

    order_by = offset = limit = filter

    def count(self):
        return len(self.rows)

    def all(self):
        return list(self.rows)

    def first(self):
        return self.rows[0] if self.rows else None


class _DB:
    """A session that answers *widgets* for the catalogue's table and *people* for the users table."""

    def __init__(self, widgets=(), people=()):
        self.widgets, self.people, self.added = list(widgets), list(people), []

    def query(self, *entities):
        from core.models.core import User

        return _Query(self.people if entities and entities[0] is User else self.widgets)

    def add(self, row):
        self.added.append(row)

    def commit(self):
        return None

    def refresh(self, row):
        row.created_at = row.updated_at = NOW  # what the database fills in


def _widget(developer_name):
    return NS(id=WIDGET_ID, name="example-widget", display_name="Example widget", description="Shows things",
              long_description=None, developer_id=DEVELOPER, developer_name=developer_name, version="1.0.0",
              pricing_type="free", price_cents=None, currency="USD", icon_url=None, screenshots=[], readme=None,
              changelog=None, categories=["tools"], keywords=[], bundle_url=None, bundle_size=None, permissions=[],
              min_plan=None, install_count=3, rating_average=4.5, rating_count=1, status="published",
              published_at=NOW, created_at=NOW, updated_at=NOW)


@pytest.fixture
def signed_in(monkeypatch):
    """Sign in as the person with ``users.id`` *viewer*."""
    import api.widget_marketplace as wm

    def _as(viewer):
        monkeypatch.setattr(wm, "_get_user_db_id", lambda db, ctx: viewer)
        return NS(user=NS(id="example-clerk-id"), workspace_id=uuid.uuid4())

    return _as


def _created(signed_in, person):
    from api.widget_marketplace import CreateWidgetRequest, create_widget

    db = _DB(people=[person])
    body = CreateWidgetRequest(name="example-widget", display_name="Example widget")
    answer = create_widget(body, ctx=signed_in(DEVELOPER), db=db)
    return db.added[0], answer


def test_a_new_widget_stores_its_developers_display_name(signed_in):
    stored, answer = _created(signed_in, NS(id=DEVELOPER, name="Ada Lovelace", email=ADDRESS))

    assert stored.developer_name == "Ada Lovelace"                          # before: the developer's email address
    assert answer.developer_name == "Ada Lovelace"
    assert stored.developer_id == DEVELOPER and answer.developer_id == str(DEVELOPER)


@pytest.mark.parametrize("name", [None, "", ADDRESS, f"Ada <{ADDRESS}>"])
def test_a_developer_with_no_display_name_is_stored_with_none(signed_in, name):
    stored, answer = _created(signed_in, NS(id=DEVELOPER, name=name, email=ADDRESS))

    assert stored.developer_name is None and answer.developer_name is None


@pytest.mark.parametrize("stored_name, shown", [(ADDRESS, None), (f"Ada <{ADDRESS}>", None), ("Ada", "Ada"),
                                                ("Ada @ Studio", "Ada @ Studio"), (None, None)])
def test_the_catalogue_shows_a_display_name_and_never_a_stored_address(signed_in, stored_name, shown):
    from api.widget_marketplace import browse_widgets, featured_widgets, get_widget_detail

    def db():
        return _DB(widgets=[_widget(stored_name)])

    for viewer in (READER, DEVELOPER):
        browsed = browse_widgets(q=None, category=None, pricing=None, sort="popular", page=1, page_size=20,
                                 ctx=signed_in(viewer), db=db()).widgets[0]
        assert browsed.developer_name == shown
        assert featured_widgets(ctx=signed_in(viewer), db=db())[0].developer_name == shown
        assert get_widget_detail(str(WIDGET_ID), ctx=signed_in(viewer), db=db()).developer_name == shown
