"""An agent's action switches for an app are saved together, or not at all.

Each action used to cost a read and a commit of its own, so a failure part way left some
switched and some not. Pure: the session is faked.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from sqlalchemy.exc import OperationalError

from core.composio.tool_executor import ComposioToolExecutor
from core.models.composio import AgentAppFeature


def _db(*stored):
    db = MagicMock(name="db")
    db.query.return_value.filter.return_value.all.return_value = list(stored)
    return db


def _switch(name, enabled):
    return {"action_name": name, "enabled": enabled}


def test_every_action_is_set_in_one_read_and_one_commit():
    stored = AgentAppFeature(agent_id=7, app_name="GMAIL", action_name="GMAIL_SEND_EMAIL", enabled=True)
    db = _db(stored)

    count = ComposioToolExecutor(db).batch_set_agent_actions(7, "GMAIL", [
        _switch("GMAIL_SEND_EMAIL", False), _switch("GMAIL_FETCH_EMAILS", True), _switch("GMAIL_FETCH_EMAILS", False),
    ])

    (added,) = db.add_all.call_args.args[0]  # named twice, added once, the last value kept
    assert (added.agent_id, added.app_name, added.action_name, added.enabled) == (7, "GMAIL", "GMAIL_FETCH_EMAILS", False)
    assert (count, stored.enabled) == (2, False)
    assert (db.query.call_count, db.commit.call_count) == (1, 1)


def test_a_failed_save_changes_nothing_and_is_not_reported_as_done():
    db = _db()
    db.commit.side_effect = OperationalError("UPDATE", {}, Exception("connection lost"))

    with pytest.raises(OperationalError):
        ComposioToolExecutor(db).batch_set_agent_actions(7, "GMAIL", [_switch("GMAIL_SEND_EMAIL", False)])
    db.rollback.assert_called_once()
