"""An action named without its app runs only as a near miss would: never a delete, never a guess.

``message`` used to run whichever stored action ending in ``_MESSAGE`` the database gave
first, a delete among them. Real Postgres, rolled back after each test.
"""
from __future__ import annotations

import pytest

from core.composio.action_match import nearest_action
from core.models.composio_cache import ComposioActionCache, ComposioAppCache
from tests.test_prd318_switched_off_near_miss import gmail  # noqa: F401 — a fixture
from tests.test_prd318_us101_app_switches import _seed_gmail_cache, isolated_db  # noqa: F401 — a fixture


@pytest.mark.parametrize("name", ["message", "delete_message", "MESSAGE"])
def test_a_name_without_its_app_never_runs_a_delete(gmail, name):  # noqa: F811
    _, ran = gmail(name, off=[])

    assert ran != "GMAIL_DELETE_MESSAGE"


def test_a_word_shared_by_deletes_alone_runs_nothing(gmail):  # noqa: F811
    _seed_gmail_cache(gmail.db, action_name="GMAIL_DELETE_LABEL", slug="gmail-delete-label",
                      display="GMAIL_DELETE_LABEL", desc="Delete a label")

    result, ran = gmail("label", off=[])

    assert ran is None
    assert result["success"] is False


def test_a_clear_name_without_its_app_still_runs(gmail):  # noqa: F811
    result, ran = gmail("send_email", off=[])

    assert (result["success"], ran) == (True, "GMAIL_SEND_EMAIL")


@pytest.fixture()
def known(isolated_db):  # noqa: F811
    """``known(app, name=description, ...)`` makes these the app's only known actions; answers the session."""
    db = isolated_db

    def seed(app: str, **actions: str):
        db.query(ComposioActionCache).filter(ComposioActionCache.app_name == app).delete()
        if db.query(ComposioAppCache).filter(ComposioAppCache.app_name == app).first() is None:
            db.add(ComposioAppCache(app_name=app, app_slug=app.lower(), display_name=app))
            db.flush()
        db.add_all([
            ComposioActionCache(app_name=app, action_name=name, action_slug=name.lower().replace("_", "-"),
                                display_name=name, description=description)
            for name, description in actions.items()
        ])
        db.flush()
        return db

    return seed


@pytest.mark.parametrize("app, asked, meant", [
    ("GOOGLEDRIVE", "find_file", "GOOGLEDRIVE_FIND_FILE"),
    ("GOOGLECALENDAR", "find-event", "GOOGLECALENDAR_FIND_EVENT"),
    ("GOOGLESHEETS", "BATCH_GET", "GOOGLESHEETS_BATCH_GET"),
    ("MICROSOFT_TEAMS", "list_chats", "MICROSOFT_TEAMS_LIST_CHATS"),
    ("OUTLOOK", "send_email", "OUTLOOK_OUTLOOK_SEND_EMAIL"),
    ("ONE_DRIVE", "find_file", "ONE_DRIVE_ONEDRIVE_FIND_FILE"),
])
def test_a_long_app_name_does_not_hide_the_action_a_bare_name_means(known, app, asked, meant):
    db = known(app, **{meant: "Does what its name says", f"{app}_ADD_PERSON": "Share it with a person"})

    assert nearest_action(db, app, asked, set()).run.name == meant
    refused = nearest_action(db, app, asked, {meant})
    assert (refused.run, refused.switched_off.name) == (None, meant)


@pytest.mark.parametrize("app, asked, off", [
    ("OUTLOOK", "delete_message", "OUTLOOK_OUTLOOK_DELETE_MESSAGE"),
    ("ONE_DRIVE", "delete_item", "ONE_DRIVE_ONEDRIVE_DELETE_ITEM"),
    ("GOOGLEDRIVE", "delete_file", "GOOGLEDRIVE_DELETE_FILE"),
])
def test_a_bare_name_of_a_switched_off_delete_is_refused_as_switched_off(known, app, asked, off):
    db = known(app, **{off: "Delete it", f"{app}_ADD_PERSON": "Share it with a person"})

    match = nearest_action(db, app, asked, {off})

    assert (match.run, match.switched_off.name) == (None, off)


@pytest.mark.parametrize("asked", ["delete_file", "empty_trash", "create_file", "file"])
def test_a_bare_name_never_picks_a_delete_or_another_action(known, asked):
    db = known("GOOGLEDRIVE", GOOGLEDRIVE_DELETE_FILE="Take a file away", GOOGLEDRIVE_UPDATE_FILE="Change a file",
               GOOGLEDRIVE_EMPTY_TRASH="Permanently delete what is in the trash")

    match = nearest_action(db, "GOOGLEDRIVE", asked, set())

    assert (match.run, match.switched_off) == (None, None)


def test_a_bare_name_is_found_in_an_app_with_more_actions_than_the_bound(known, monkeypatch):
    monkeypatch.setattr("core.composio.action_match.MAX_CANDIDATES", 1)
    db = known("GITHUB", GITHUB_ADD_LABEL="Add a label", GITHUB_SEARCH_REPOSITORIES="Search repositories")

    assert nearest_action(db, "GITHUB", "search_repositories", set()).run.name == "GITHUB_SEARCH_REPOSITORIES"
