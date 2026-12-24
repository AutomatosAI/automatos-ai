"""An app's suggestions come from the catalogue alone, the same for every member.

Pure: the session is faked.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

from api.tools import get_tool_suggestions


def _suggestions(row, actions=()):
    db = MagicMock(name="db")
    db.query.return_value.filter.return_value.first.return_value = row
    db.query.return_value.filter.return_value.limit.return_value.all.return_value = list(actions)
    # A key signs in with no person behind it, which used to end in an error.
    return get_tool_suggestions("gmail", db=db, ctx=SimpleNamespace(user=None, workspace_id="ws-1"))


def test_the_curated_ones_come_first_and_there_are_four_at_most():
    answer = _suggestions(SimpleNamespace(app_suggestions=["a", "b", "c", "d", "e"]))

    assert answer.model_dump() == {"app": "GMAIL", "suggestions": ["a", "b", "c", "d"], "source": "curated", "has_context": False}


def test_without_curated_ones_they_are_made_from_the_actions():
    action = SimpleNamespace(description="Search emails", display_name="Search", action_name="GMAIL_SEARCH")

    answer = _suggestions(SimpleNamespace(app_suggestions=None), [action])

    assert answer.source == "generated"
    assert "Search gmail for..." in answer.suggestions
