"""PRD-300 §5.9 (23 Dec 2026): only an agent on the workspace's own work is held to its own apps.

A tool feed an agent working a ticket, a Playbook, a Mission or a schedule tries, drafts or saves must read one of
the agent's own apps. A manager chatting with Auto through an agent (``AgentPageCaller``) tries, drafts and saves
tool feeds of the workspace's apps as before; a datasource feed is still held to the agent's grants for both.

No database, model or network.
"""
from __future__ import annotations

import uuid
from unittest.mock import MagicMock

import pytest

from core.composio import agent_apps
from services.dashboards import checks, trial
from services.dashboards.draft import DRAFT_SURFACE_ID
from services.dashboards.feeds import allowed
from services.dashboards.feeds.definition import checked_feed
from services.dashboards.makers import MAKER_AGENT, Maker, maker_caller
from services.dashboards.telemetry.agent_datasources import AgentPageCaller
from tests import helpers_prd300_dashboards as d

WS = uuid.uuid4()
AGENT = 41
SHOP_FEED = {"source": {"kind": "tool", "app": "SHOP", "action": "SHOP_LIST_ORDERS"},
             "shape": {"kind": "count", "rows": "/orders"}}
IN_CHAT = AgentPageCaller(workspace_id=WS, user_id=7, role="owner", agent_id=AGENT)
ON_A_RUN = maker_caller(WS, Maker(MAKER_AGENT, str(AGENT), "Scout"))


def test_a_managers_chat_through_an_agent_is_not_asked_about_the_agents_apps(monkeypatch):
    def never(db, agent_id, app):
        raise AssertionError("asked the agent's apps for a manager's chat")

    monkeypatch.setattr(agent_apps, "may_use_app", never)
    monkeypatch.setattr(allowed, "_CHECKS", {"tool": lambda db, ws, feed: None})

    assert allowed.feed_problem(MagicMock(), WS, checked_feed("orders", SHOP_FEED), agent_id=AGENT) is None


@pytest.mark.parametrize("maker, own_apps_only", [(False, False), (True, True)])
def test_a_draft_or_a_save_is_held_to_the_agents_apps_only_for_its_maker(monkeypatch, maker, own_apps_only):
    asked = []
    monkeypatch.setattr(checks, "check_allowed", lambda db, ws, feeds, **kw: asked.append(kw))

    checks.checked_document(MagicMock(), WS, d.document(), DRAFT_SURFACE_ID, agent_id=AGENT, maker=maker)

    assert asked == [{"agent_id": AGENT, "own_apps_only": own_apps_only}]


@pytest.mark.parametrize("caller, own_apps_only", [(IN_CHAT, False), (ON_A_RUN, True)])
def test_a_trial_is_held_to_the_agents_apps_only_on_its_run(monkeypatch, caller, own_apps_only):
    asked = []
    monkeypatch.setattr(trial, "tries_refused", lambda db, caller: None)
    monkeypatch.setattr(trial, "record_trial", lambda db, caller, feed: None)
    monkeypatch.setattr(trial, "feed_problem", lambda db, ws, feed, **kw: asked.append(kw))

    trial.admit_trial(MagicMock(), caller, SHOP_FEED)

    assert asked == [{"agent_id": AGENT, "own_apps_only": own_apps_only}]
