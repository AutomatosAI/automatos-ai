"""An action named without its app runs only as a near miss would: never a delete, never a guess.

``message`` used to run whichever stored action ending in ``_MESSAGE`` the database gave
first, a delete among them. Real Postgres, rolled back after each test.
"""
from __future__ import annotations

import pytest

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
