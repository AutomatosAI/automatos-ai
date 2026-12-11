"""The widget catalogue and its reviews give a person's internal user id only to
that person: a review's ``user_id`` to its author, a widget's ``developer_id`` to
its developer. Every other reader gets None.

The handlers are driven with a stand-in session (the catalogue's tables are not
part of the test schema) and with the caller's ``users.id`` patched at the one
seam that resolves it, ``_get_user_db_id``.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from types import SimpleNamespace as NS

import pytest

AUTHOR, READER = 7, 99
NOW = datetime(2026, 12, 1, tzinfo=timezone.utc)
WIDGET_ID = uuid.uuid4()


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
    def __init__(self, rows):
        self.rows = rows

    def query(self, *entities):
        return _Query(self.rows)


def _widget():
    return NS(id=WIDGET_ID, name="example-widget", display_name="Example widget", description="Shows things",
              long_description=None, developer_id=AUTHOR, developer_name="Ada", version="1.0.0", pricing_type="free",
              price_cents=None, currency="USD", icon_url=None, screenshots=[], readme=None, changelog=None,
              categories=["tools"], keywords=[], bundle_url=None, bundle_size=None, permissions=[], min_plan=None,
              install_count=3, rating_average=4.5, rating_count=1, status="published", published_at=NOW,
              created_at=NOW, updated_at=NOW)


def _review():
    return NS(id=uuid.uuid4(), widget_id=WIDGET_ID, user_id=AUTHOR, rating=5, title="Good", body="Works",
              is_verified_purchase=True, status="published", created_at=NOW, updated_at=NOW)


@pytest.fixture
def signed_in(monkeypatch):
    """Sign in as the person with ``users.id`` *viewer*."""
    import api.widget_marketplace as wm

    def _as(viewer):
        monkeypatch.setattr(wm, "_get_user_db_id", lambda db, ctx: viewer)
        return NS(user=NS(id="example-clerk-id"), workspace_id=uuid.uuid4())

    return _as


def test_a_review_shows_its_authors_id_to_the_author_only(signed_in):
    from api.widget_marketplace import list_reviews

    def review_as(viewer):
        answer = list_reviews(str(WIDGET_ID), page=1, page_size=20, ctx=signed_in(viewer), db=_DB([_review()]))
        return answer.reviews[0]

    assert review_as(READER).user_id is None                               # before: the author's users.id
    assert review_as(AUTHOR).user_id == str(AUTHOR)
    assert review_as(READER).rating == 5 and review_as(READER).title == "Good"


def test_the_catalogue_shows_a_developers_id_to_the_developer_only(signed_in):
    from api.widget_marketplace import browse_widgets, featured_widgets

    def browse_as(viewer):
        return browse_widgets(q=None, category=None, pricing=None, sort="popular", page=1, page_size=20,
                              ctx=signed_in(viewer), db=_DB([_widget()])).widgets[0]

    assert browse_as(READER).developer_id is None                          # before: the developer's users.id
    assert browse_as(AUTHOR).developer_id == str(AUTHOR)
    assert browse_as(READER).developer_name == "Ada"
    assert featured_widgets(ctx=signed_in(READER), db=_DB([_widget()]))[0].developer_id is None


def test_a_widgets_detail_shows_its_developers_id_to_the_developer_only(signed_in):
    from api.widget_marketplace import get_widget_detail

    assert get_widget_detail(str(WIDGET_ID), ctx=signed_in(READER), db=_DB([_widget()])).developer_id is None
    assert get_widget_detail(str(WIDGET_ID), ctx=signed_in(AUTHOR), db=_DB([_widget()])).developer_id == str(AUTHOR)


def test_with_no_known_caller_no_id_is_shown():
    from api.widget_marketplace_people import person_id_for

    assert person_id_for(AUTHOR, None) is None
    assert person_id_for(None, AUTHOR) is None
    assert person_id_for(AUTHOR, AUTHOR) == str(AUTHOR)
