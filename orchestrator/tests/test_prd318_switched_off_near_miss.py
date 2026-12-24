"""PRD-318 US-101: a near miss of a switched-off action's name is refused; nothing else runs in its place."""
from __future__ import annotations

from unittest.mock import patch

import pytest

from core.composio.action_match import nearest_action
from core.composio.workspace_action_switches import ACTION_DISABLED_ERROR_TYPE, DISABLED_ACTIONS_KEY
from core.models.composio_cache import ComposioActionCache
from core.models.tool_assignments import WorkspaceToolConfig
from tests.test_prd318_us101_app_switches import (  # noqa: F401 — isolated_db is a fixture
    _make_agent,
    _make_workspace,
    _mock_connected_executor,
    _run,
    _seed_gmail_cache,
    isolated_db,
)

GMAIL = {
    "GMAIL_SEND_EMAIL": "Send an email",
    "GMAIL_SEND_DRAFT": "Send a saved draft email",
    "GMAIL_FETCH_EMAILS": "Fetch emails",
    "GMAIL_DELETE_MESSAGE": "Delete a message",
    "GMAIL_GET_MESSAGE": "Read a message",
}


@pytest.fixture()
def gmail(isolated_db):  # noqa: F811
    """A workspace with Gmail connected: ``call(name, off=[...])`` answers (result, the action that ran)."""
    db = isolated_db
    ws_id = _make_workspace(db)
    agent = _make_agent(db, ws_id)
    db.query(ComposioActionCache).filter(ComposioActionCache.app_name == "GMAIL").delete()
    for name, desc in GMAIL.items():
        _seed_gmail_cache(db, action_name=name, slug=name.lower().replace("_", "-"), display=name, desc=desc)
    switches = WorkspaceToolConfig(
        workspace_id=ws_id, tool_id="gmail", display_name="GMAIL", enabled=True, configuration={},
    )
    db.add(switches)
    db.flush()

    def call(name: str, off: list[str]):
        switches.configuration = {DISABLED_ACTIONS_KEY: off}
        db.flush()
        executor, client = _mock_connected_executor(db)
        with patch("core.composio.gate.composio_disabled_reason", return_value=None), \
             patch("core.composio.tool_executor.composio_action_denial_async", return_value=None), \
             patch("core.composio.tool_executor.post_action_refusal", return_value=None), \
             patch("core.composio.entity_manager.EntityManager.get_connected_apps", return_value=["GMAIL"]), \
             patch.object(executor, "get_entity_for_workspace", return_value={"composio_entity_id": "ent-1"}):
            result = _run(executor.execute(
                action=name, params={}, agent_id=agent.id, workspace_id=ws_id, app_name="GMAIL",
            ))
        ran = client.execute_action.call_args
        return result, (ran.kwargs.get("action") or ran.args[0]) if ran else None

    call.db = db
    return call


@pytest.mark.parametrize("name", ["GMAIL_SEND_EMAILS", "GMAIL_SEND_MAIL", "gmail-send-emails"])
def test_a_near_miss_runs_the_action_it_meant_while_that_is_on(gmail, name):
    result, ran = gmail(name, off=[])
    assert result["success"] is True
    assert ran == "GMAIL_SEND_EMAIL"


@pytest.mark.parametrize("name", ["GMAIL_SEND_EMAILS", "GMAIL_SEND_MAIL", "gmail-send-emails"])
def test_a_near_miss_of_a_switched_off_action_is_refused_and_nothing_runs(gmail, name):
    result, ran = gmail(name, off=["GMAIL_SEND_EMAIL"])
    assert ran is None
    assert result["success"] is False
    assert result["error_type"] == ACTION_DISABLED_ERROR_TYPE
    assert "GMAIL_SEND_EMAIL" in result["error"]


@pytest.mark.parametrize("name", [
    "GMAIL_DELETE_MESSAGES", "GMAIL_DELET_MESSAGE", "GMAIL_DELETEMESSAGE",
    "GOOGLE_MAIL_DELETE_MESSAGE", "GMAIL_GMAIL_DELETE_MESSAGE",
])
def test_a_near_miss_of_a_switched_off_delete_does_not_run_its_neighbour(gmail, name):
    result, ran = gmail(name, off=["GMAIL_DELETE_MESSAGE"])
    assert ran is None
    assert result["error_type"] == ACTION_DISABLED_ERROR_TYPE


@pytest.mark.parametrize("name, off", [
    ("GMAIL_FETCH_EMAIL", "GMAIL_SEND_EMAIL"),
    ("GMAIL_FETCH_MESSAGES", "GMAIL_DELETE_MESSAGE"),  # spelled closer to the one that is off, another verb
    ("GMAIL_FETCH_MESSAGES", "GMAIL_SEND_MESSAGE"),
])
def test_switching_one_action_off_changes_nothing_for_another_verb(gmail, name, off):
    _seed_gmail_cache(gmail.db, action_name="GMAIL_SEND_MESSAGE", slug="gmail-send-message", display="s", desc="Send")
    result, ran = gmail(name, off=[off])
    assert result["success"] is True
    assert ran == gmail(name, off=[])[1] == "GMAIL_FETCH_EMAILS"


def test_a_name_like_nothing_known_is_not_mapped_and_the_switched_off_action_is_not_suggested(gmail):
    result, ran = gmail("GMAIL_TRANSLATE", off=["GMAIL_SEND_EMAIL"])
    assert ran is None
    assert result["error_type"] == "composio_action_not_mapped"
    suggested = [s["action"] for s in result["data"]["suggested_actions"]]
    assert "GMAIL_FETCH_EMAILS" in suggested
    assert "GMAIL_SEND_EMAIL" not in suggested


def test_a_closer_spelling_that_is_off_wins_over_more_shared_words(gmail):
    """The enabled action shares more words through its description, yet the name asked for is the one that is off."""
    _seed_gmail_cache(gmail.db, action_name="GMAIL_SEND_EMAIL_NOW", slug="gmail-send-email-now",
                      display="now", desc="send emails now")
    _, ran = gmail("GMAIL_SEND_EMAILS", off=["GMAIL_SEND_EMAIL"])
    assert ran is None


def test_a_switched_off_action_is_read_even_in_an_app_with_more_actions_than_the_bound(gmail, monkeypatch):
    monkeypatch.setattr("core.composio.action_match.MAX_CANDIDATES", 2)
    match = nearest_action(gmail.db, "GMAIL", "GMAIL_SEND_EMAILS", {"GMAIL_SEND_EMAIL"})
    assert match.run is None
    assert match.switched_off.name == "GMAIL_SEND_EMAIL"


def test_many_switched_off_actions_do_not_hide_the_ones_that_are_on(gmail, monkeypatch):
    monkeypatch.setattr("core.composio.action_match.MAX_CANDIDATES", 2)
    off = {"GMAIL_SEND_EMAIL", "GMAIL_SEND_DRAFT", "GMAIL_DELETE_MESSAGE"}
    match = nearest_action(gmail.db, "GMAIL", "GMAIL_FETCH_EMAIL", off)
    assert match.switched_off is None
    assert match.run.name == "GMAIL_FETCH_EMAILS"
