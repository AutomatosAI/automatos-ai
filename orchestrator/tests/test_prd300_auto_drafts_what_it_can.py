"""PRD-300 (14 Dec 2026): Auto drafts the tiles that work, says what it left out, and never reads an empty search as
"the app has no such action".

On a real model the owner asked for a dashboard of their email, performance and calendar dates. The calendar app's
search matched nothing; Auto said the app had no action that lists events and stopped to ask whether to go on with
the rest. A draft saves nothing, so there was nothing to ask.

* The guide's rules part and the draft tool's description both say: draft the tiles that work, say in one sentence
  which tile was left out and why, never stop to ask whether to go on; an app's actions are known only from
  ``platform_list_dashboard_sources`` with that app.
* The rules part still reaches the model whole, by the dispatcher's name and by the read's own.
* The sources tool's ``search`` no longer says every word must be in the action's name.

No database, model or network.
"""
from __future__ import annotations

import asyncio
import uuid
from unittest.mock import MagicMock

import pytest

from config import config
from modules.tools.discovery import actions_dashboards, dashboard_guide
from modules.tools.discovery import dashboard_held_read as held_read
from modules.tools.discovery import handlers_dashboards as handlers
from modules.tools.discovery.dashboard_guide_parts import part_lines
from tests.test_prd300_auto_reads_the_whole_guide import _reaches_whole

WORKSPACE = uuid.UUID(int=15)
DRAFT, SOURCES = "platform_draft_dashboard", "platform_list_dashboard_sources"


@pytest.fixture
def switched_on(monkeypatch):
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)


def _definition(name):
    from modules.tools.discovery import get_action_registry

    return get_action_registry().get(name)


def test_the_wording_says_draft_what_works_and_never_stop_to_ask():
    said = actions_dashboards.DRAFT_WHAT_WORKS

    assert "draft the dashboard with the tiles that work" in said
    assert "say in one sentence which tile was left out and why" in said
    assert "never stop to ask whether to go on" in said and "a draft saves nothing" in said


def test_the_wording_says_an_apps_actions_come_only_from_the_sources_list():
    said = actions_dashboards.ACTIONS_FROM_THE_LIST

    assert SOURCES in said and "with that app" in said
    assert "never say an app has no action for something because a search matched nothing" in said


def test_the_guides_rules_part_says_both():
    rules = part_lines("rules")

    assert dashboard_guide.DRAFT_WHAT_WORKS in rules
    assert any(dashboard_guide.ACTIONS_FROM_THE_LIST in rule for rule in rules)


def test_the_draft_tools_description_says_both():
    described = _definition(DRAFT).description

    assert actions_dashboards.DRAFT_WHAT_WORKS in described
    assert actions_dashboards.ACTIONS_FROM_THE_LIST in described


def test_the_guide_says_the_providers_read_mark_counts_as_a_read():
    rule = next(rule for rule in part_lines("rules") if rule.startswith("A tool feed's action only reads"))

    assert "the app marks it read-only" in rule


def test_the_search_parameter_no_longer_says_every_word_must_be_in_the_name():
    search = _definition(SOURCES).parameters["properties"]["search"]["description"]

    assert "every word must be" not in search
    assert "display name and description" in search and "singular or plural" in search


def test_the_rules_part_still_reaches_the_model_whole(switched_on):
    answer = asyncio.run(handlers.read_dashboard_tool(MagicMock(), WORKSPACE, {"part": "rules"}))

    assert answer["success"] is True and dashboard_guide.DRAFT_WHAT_WORKS in answer["lines"]
    assert "page" not in answer and "read_on" not in answer
    assert _reaches_whole(answer) and _reaches_whole(answer, held_read.READ_ACTION)
