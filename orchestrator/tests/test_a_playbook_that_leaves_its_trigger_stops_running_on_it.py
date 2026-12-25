"""A Playbook moved off a Composio trigger no longer runs at that trigger's events.

The event routing starts the Playbook an active subscription names without reading its schedule,
and an edit switched old subscriptions off only after it had registered a new one. A Playbook set
to manual, to a timer or to its own webhook address registers none, so it went on running.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS

import pytest

from tests import test_f277_a_playbook_is_found_by_the_number_the_list_shows as f277

cafe = f277.cafe  # a workspace with its playbooks

TRIGGER = "JIRA_NEW_ISSUE_TRIGGER"
ON_JIRA = {"type": "trigger", "trigger_config": {"source": "composio", "trigger_name": TRIGGER}}
MANUAL = {"type": "manual"}


@pytest.fixture
def removed(monkeypatch):
    """The trigger instances Composio is asked to remove."""
    asked = []

    def _remove(instance_id):
        asked.append(instance_id)
        return True

    monkeypatch.setattr("core.composio.client.get_composio_client", lambda: NS(unsubscribe_trigger=_remove))
    return asked


@pytest.fixture
def entity(cafe):
    from core.models.composio import ComposioEntity

    row = ComposioEntity(workspace_id=cafe.ws, composio_entity_id=f"left-{uuid.uuid4().hex}")
    cafe.db.add(row)
    cafe.db.flush()
    return row


def _subscription(cafe, entity, playbook, trigger_name=TRIGGER):
    from core.models.composio import TriggerSubscription

    row = TriggerSubscription(entity_id=entity.id, trigger_name=trigger_name, workflow_id=playbook.id,
                              callback_url="https://api.example.com/hook",
                              composio_subscription_id=f"ti_{trigger_name.lower()}", is_active=True)
    cafe.db.add(row)
    cafe.db.flush()
    return row


def _on(cafe, schedule):
    playbook = f277._playbook(cafe)
    playbook.schedule_config = schedule
    cafe.db.flush()
    return playbook


def _save(cafe, playbook, schedule):
    from api.workflow_recipes import update_workflow_recipe

    update_workflow_recipe(playbook.template_id, ctx=cafe.ctx, recipe_data={"schedule_config": schedule}, db=cafe.db)


@pytest.mark.parametrize("schedule", [
    MANUAL,
    {"type": "cron", "cron_expression": "0 9 * * 1", "timezone": "Europe/London"},
    {"type": "trigger", "trigger_config": {"source": "custom"}},
])
def test_leaving_the_trigger_switches_its_subscription_off(cafe, entity, removed, schedule):
    playbook = _on(cafe, ON_JIRA)
    subscription = _subscription(cafe, entity, playbook)

    _save(cafe, playbook, dict(schedule))

    cafe.db.refresh(subscription)
    assert subscription.is_active is False
    assert removed == ["ti_jira_new_issue_trigger"]


def test_a_subscription_the_schedule_never_named_stays_on(cafe, entity, removed):
    playbook = _on(cafe, MANUAL)
    made_by_the_trigger_routes = _subscription(cafe, entity, playbook)

    _save(cafe, playbook, dict(MANUAL))

    cafe.db.refresh(made_by_the_trigger_routes)
    assert made_by_the_trigger_routes.is_active is True and removed == []


def test_only_the_trigger_that_was_left_goes(cafe, entity, removed):
    playbook = _on(cafe, ON_JIRA)
    left = _subscription(cafe, entity, playbook)
    other = _subscription(cafe, entity, playbook, "GITHUB_COMMIT_EVENT")

    _save(cafe, playbook, dict(MANUAL))

    cafe.db.refresh(left)
    cafe.db.refresh(other)
    assert (left.is_active, other.is_active) == (False, True)


def test_a_move_to_another_composio_trigger_is_not_a_trigger_left(cafe, entity):
    """That move is the registration's to finish: the old one works until the new one exists."""
    from services.playbook_left_trigger import switch_off_left_trigger

    playbook = _on(cafe, ON_JIRA)
    subscription = _subscription(cafe, entity, playbook)
    another = {"type": "trigger", "trigger_config": {"source": "composio", "trigger_name": "GITHUB_COMMIT_EVENT"}}

    assert switch_off_left_trigger(cafe.db, playbook.id, ON_JIRA, another) == []
    assert subscription.is_active is True


# ── Auto's tools ────────────────────────────────────────────────────────────

MONDAY_9 = {"cron_expression": "0 9 * * 1", "timezone": "Europe/London"}


def _by_an_update(cafe, playbook):
    from modules.tools.discovery.handlers_playbooks import update_playbook

    return update_playbook(cafe.db, cafe.ws, {"playbook_id": playbook.id,
                                              "schedule_config": {"type": "cron", "enabled": True, **MONDAY_9}})


def _by_the_timer_tool(cafe, playbook):
    from modules.tools.discovery.handlers_playbooks import schedule_playbook

    return schedule_playbook(cafe.db, cafe.ws, {"playbook_id": playbook.id, **MONDAY_9})


by_each_tool = pytest.mark.parametrize("give_a_timer", [_by_an_update, _by_the_timer_tool],
                                       ids=["platform_update_playbook", "platform_schedule_playbook"])


@by_each_tool
def test_a_timer_auto_sets_switches_off_the_trigger_it_replaces(cafe, entity, removed, give_a_timer):
    playbook = _on(cafe, ON_JIRA)
    left = _subscription(cafe, entity, playbook)
    other = _subscription(cafe, entity, playbook, "GITHUB_COMMIT_EVENT")

    out = asyncio.run(give_a_timer(cafe, playbook))

    assert out["success"] is True, out
    cafe.db.refresh(left)
    cafe.db.refresh(other)
    cafe.db.refresh(playbook)
    assert (left.is_active, other.is_active) == (False, True)
    assert playbook.schedule_config["type"] == "cron" and removed == ["ti_jira_new_issue_trigger"]


@by_each_tool
def test_a_timer_that_could_not_be_registered_asks_composio_nothing(cafe, entity, removed, monkeypatch, give_a_timer):
    def _refuses(_playbook):
        raise RuntimeError("job store unavailable")

    monkeypatch.setattr("services.playbook_scheduler.sync_playbook_schedule", _refuses)
    playbook = _on(cafe, ON_JIRA)
    _subscription(cafe, entity, playbook)

    out = asyncio.run(give_a_timer(cafe, playbook))

    assert out["success"] is False and removed == []


def test_a_failure_at_composio_does_not_undo_the_switch_off(cafe, entity, monkeypatch):
    def _unreachable():
        raise RuntimeError("Composio is not reachable")

    monkeypatch.setattr("core.composio.client.get_composio_client", _unreachable)
    playbook = _on(cafe, ON_JIRA)
    subscription = _subscription(cafe, entity, playbook)

    _save(cafe, playbook, dict(MANUAL))

    cafe.db.refresh(subscription)
    assert subscription.is_active is False
