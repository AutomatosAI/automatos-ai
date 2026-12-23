"""PRD-300 §5.9 (since 23 Dec 2026): an agent uses a manager's standing on dashboards only on a manager's work.

* On work no owner, admin or key holding ``dashboards:write`` asked for (``dashboard_run_asker``), an agent's
  dashboard reads, trials, drafts, compositions, listings and refreshes are refused with one sentence, before any
  card; on such a manager's work they go on. Its save, change and delete still ask a person, as before.
* A server key's turn and a person's own call are not touched by this.
* A tool feed an agent on the workspace's own work tries, drafts or saves must read one of the agent's own apps, as its app assignments say
  (``core.composio.agent_apps.may_use_app``): an app switched on for it, or any app for an agent never given one.

No database, model or network.
"""
from __future__ import annotations

import uuid
from unittest.mock import MagicMock

import pytest

from core.composio import agent_apps
from core.security.surface import SERVER_KEY, turn_surface
from modules.tools.discovery import dashboard_standing as standing
from modules.tools.discovery.record_tool_agent import CALLING_AGENT_KEY
from services.dashboards.feeds import allowed
from services.dashboards.feeds.definition import checked_feed
from services.module_host.errors import shown

WS = uuid.uuid4()
AGENT = 41
ON_A_TICKET = {"board_task_id": 9, CALLING_AGENT_KEY: AGENT}
A_PERSON = {"conversation_id": "c", "user_id": "user_1"}
KEY = "sdk:00000000-0000-4000-8000-000000000301"
READS = sorted(standing.MAKER_ACTIONS - standing.ASKS_A_PERSON - {standing.CHANGE})
SAVES = sorted(standing.ASKS_A_PERSON | {standing.CHANGE})
SHOP_FEED = {"source": {"kind": "tool", "app": "SHOP", "action": "SHOP_LIST_ORDERS"},
             "shape": {"kind": "count", "rows": "/orders"}}


@pytest.fixture
def asked_by(monkeypatch):
    """Says whether the work an agent is on was a manager's to ask for."""
    return lambda answer: monkeypatch.setattr(standing, "asked_by_a_manager", lambda db, ws, context: answer)


def _refused(action, context):
    return standing.refused_before_a_card(MagicMock(), WS, action, context)


def test_the_reads_are_every_dashboard_tool_that_asks_nobody():
    assert {"platform_read_dashboard", "platform_try_dashboard_feed", "platform_list_dashboard_sources",
            "platform_draft_dashboard", "platform_compose_dashboard", "platform_read_dashboard_history",
            "platform_refresh_dashboard"} == set(READS)


@pytest.mark.parametrize("action", READS)
def test_an_agent_on_work_no_manager_asked_for_may_not_read_or_try(asked_by, action):
    asked_by(False)

    refused = _refused(action, ON_A_TICKET)

    assert refused == {"success": False, "permission_denied": True, "required_role": "owner_or_admin",
                       "error": standing.NOT_ASKED_BY_A_MANAGER}


@pytest.mark.parametrize("action", READS)
def test_an_agent_on_a_managers_work_reads_and_tries(asked_by, action):
    asked_by(True)

    assert _refused(action, ON_A_TICKET) is None


@pytest.mark.parametrize("action", SAVES)
def test_an_agents_save_on_anyone_elses_work_still_asks_a_person(asked_by, action):
    asked_by(False)

    assert _refused(action, ON_A_TICKET) is None
    assert standing.live_on_the_call(MagicMock(), WS, action, ON_A_TICKET) is False


@pytest.mark.parametrize("action", READS)
def test_a_keys_turn_and_a_persons_call_are_not_asked_who_asked(monkeypatch, action):
    def never(db, ws, context):
        raise AssertionError("asked who asked for a call that is not an agent's")

    monkeypatch.setattr(standing, "asked_by_a_manager", never)

    assert _refused(action, A_PERSON) is None
    with turn_surface(SERVER_KEY, ("dashboards:read",), key=KEY):
        assert _refused(action, None) is None


def test_another_tool_is_not_asked_who_asked(asked_by):
    asked_by(False)

    assert _refused("platform_create_task", ON_A_TICKET) is None


# ── an agent's feeds read only its own apps ─────────────────────────────────

@pytest.mark.parametrize("on, off, app, may", [
    ({"SHOP"}, set(), "shop", True),           # switched on for it
    ({"MAIL"}, set(), "SHOP", False),          # assigned others
    (set(), {"SHOP"}, "SHOP", False),          # switched off
    (set(), {"MAIL"}, "SHOP", False),          # configured to nothing
    (set(), set(), "SHOP", True),              # never given one: the workspace's apps
])
def test_an_agents_own_apps_are_its_assignments(monkeypatch, on, off, app, may):
    monkeypatch.setattr(agent_apps, "assignment_state", lambda db, agent_id: (on, off))

    assert agent_apps.may_use_app(MagicMock(), AGENT, app) is may


def test_an_agents_tool_feed_of_an_app_not_its_own_is_refused_before_anything_else(monkeypatch):
    monkeypatch.setattr(agent_apps, "may_use_app", lambda db, agent_id, app: False)
    monkeypatch.setattr(allowed, "_CHECKS", {})  # nothing else is asked
    feed = checked_feed("orders", SHOP_FEED)

    problem = allowed.feed_problem(MagicMock(), WS, feed, agent_id=AGENT, own_apps_only=True)

    assert problem.message == allowed.NOT_THE_AGENTS_APP.format(key="orders", app=shown("SHOP"))


def test_an_agents_tool_feed_of_its_own_app_goes_on_to_the_feeds_checks(monkeypatch):
    monkeypatch.setattr(agent_apps, "may_use_app", lambda db, agent_id, app: True)
    checked = []
    monkeypatch.setattr(allowed, "_CHECKS", {"tool": lambda db, ws, feed: checked.append(feed.key)})
    feed = checked_feed("orders", SHOP_FEED)

    assert allowed.feed_problem(MagicMock(), WS, feed, agent_id=AGENT, own_apps_only=True) is None
    assert checked == ["orders"]


def test_a_persons_tool_feed_is_not_asked_about_an_agents_apps(monkeypatch):
    def never(db, agent_id, app):
        raise AssertionError("asked an agent's apps for a person's feed")

    monkeypatch.setattr(agent_apps, "may_use_app", never)
    monkeypatch.setattr(allowed, "_CHECKS", {"tool": lambda db, ws, feed: None})

    assert allowed.feed_problem(MagicMock(), WS, checked_feed("orders", SHOP_FEED)) is None
