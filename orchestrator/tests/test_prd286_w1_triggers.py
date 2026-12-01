"""PRD-286 Wave 1: triggers, created, saved and switched off.

A trigger is created by the pinned SDK's ``triggers.create`` on the workspace's live
account for the trigger's app when it has one (``user_id`` only otherwise), and removed
by ``triggers.delete`` with the id we store. The app a trigger belongs to is one rule,
shared by the creation and Disconnect's switch-off. A subscription is saved on the
entity's one row for the trigger name (``uq_entity_trigger``), so a trigger switched off
by a Disconnect, or by the same target again, can be subscribed; one still active for
another agent or Playbook is refused before anything is created at Composio, as the
unique constraint refused a second subscriber before this wave. A row that cannot be
saved leaves no instance orphaned. The fakes and the seed are the main Wave 1 file's.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from tests.test_prd286_w1_connected_means_connected import (  # noqa: F401 (engine, routes, two_workspaces: fixtures)
    C1, CTX, _Unsubscribing, _Workspace, _active_triggers, _real_client, _wire, engine, routes, two_workspaces,
)


class _Triggers:
    """The pinned SDK's ``composio.triggers`` (composio 0.12.0, ``core/models/triggers.py``):
    ``create(slug, *, user_id, connected_account_id, trigger_config)`` answers an upsert whose
    ``trigger_id`` is the instance id, and ``delete(trigger_id)`` removes it. Nothing else: a
    call to a method the SDK lacks (``subscribe(user_id=...)``, ``unsubscribe``) fails here as
    in production. ``created`` holds ``(slug, user_id, connected_account_id, trigger_config)``."""

    def __init__(self, error=None):
        self.created, self.deleted, self.error = [], [], error

    def create(self, slug, *, user_id=None, connected_account_id=None, trigger_config=None):
        if self.error:
            raise self.error
        self.created.append((slug, user_id, connected_account_id, trigger_config))
        return SimpleNamespace(trigger_id=f"ti_{len(self.created)}", deprecated=SimpleNamespace(uuid="legacy"))

    def delete(self, trigger_id):
        if self.error:
            raise self.error
        self.deleted.append(trigger_id)


def test_a_trigger_is_created_and_removed_by_the_same_instance_id():
    triggers = _Triggers()
    client = _real_client(SimpleNamespace(triggers=triggers))

    made = client.subscribe_to_trigger(C1, "GITHUB_COMMIT_EVENT", {"owner": "acme", "repo": "site"})

    assert made == {"id": "ti_1", "trigger_name": "GITHUB_COMMIT_EVENT", "status": "active"}
    assert triggers.created == [("GITHUB_COMMIT_EVENT", C1, None, {"owner": "acme", "repo": "site"})]
    assert client.unsubscribe_trigger(made["id"]) is True
    assert triggers.deleted == ["ti_1"], "the id we store is the id Composio deletes by"


def test_a_trigger_on_a_known_account_is_created_on_that_account_alone():
    triggers = _Triggers()
    client = _real_client(SimpleNamespace(triggers=triggers))

    client.subscribe_to_trigger(C1, "GITHUB_COMMIT_EVENT", connected_account_id="ca_live")

    assert triggers.created == [("GITHUB_COMMIT_EVENT", None, "ca_live", None)], \
        "no user_id: with one the SDK picks the user's newest account in any status instead"


def test_composio_failures_are_raised_on_create_and_answered_false_on_delete():
    client = _real_client(SimpleNamespace(triggers=_Triggers(error=RuntimeError("404 from Composio"))))

    with pytest.raises(RuntimeError):
        client.subscribe_to_trigger(C1, "GITHUB_COMMIT_EVENT")
    assert client.unsubscribe_trigger("ti_gone") is False


def test_the_subscribe_route_passes_the_triggers_settings_through(routes):  # noqa: F811
    import core.composio.app_triggers as app_triggers

    triggers, looked_up = _Triggers(), []
    _wire(routes, _Workspace(), _real_client(SimpleNamespace(triggers=triggers)))
    routes.monkeypatch.setattr(app_triggers, "live_account_for_trigger",
                               lambda db, pk, name: looked_up.append((pk, name)) or "ca_jira")
    saved = []
    routes.monkeypatch.setattr(app_triggers, "subscription_row", lambda db, pk, name: None)
    routes.monkeypatch.setattr(app_triggers, "save_subscription",
                               lambda db, client, sub, commit: saved.append(sub) or SimpleNamespace(id=7))
    request = routes.composio.TriggerSubscriptionRequest(trigger_name="JIRA_NEW_ISSUE_TRIGGER", trigger_config={"project_key": "PILOT"})

    answer = routes.composio.subscribe_to_trigger(request=request, ctx=CTX, db=None)

    assert answer == {"status": "subscribed", "trigger_name": "JIRA_NEW_ISSUE_TRIGGER", "subscription_id": 7}
    assert looked_up == [(11, "JIRA_NEW_ISSUE_TRIGGER")], "this workspace's entity only"
    assert triggers.created == [("JIRA_NEW_ISSUE_TRIGGER", None, "ca_jira", {"project_key": "PILOT"})]
    (stored,) = saved
    assert (stored.instance_id, stored.entity_pk, stored.trigger_name) == ("ti_1", 11, "JIRA_NEW_ISSUE_TRIGGER")
    assert stored.callback_url.endswith("/api/composio/webhook"), "still recorded on our row"


def test_the_routing_setup_passes_the_triggers_settings_through(routes):  # noqa: F811
    import core.composio.app_triggers as app_triggers
    import core.composio.client as cc
    import core.composio.entity_manager as em
    from api import routing

    triggers, saved = _Triggers(), []
    routes.monkeypatch.setattr(app_triggers, "live_account_for_trigger", lambda db, pk, name: None)
    routes.monkeypatch.setattr(app_triggers, "subscription_row", lambda db, pk, name: None)
    routes.monkeypatch.setattr(app_triggers, "save_subscription", lambda db, client, sub, commit: saved.append(sub) or sub)
    routes.monkeypatch.setattr(cc, "get_composio_client", lambda: _real_client(SimpleNamespace(triggers=triggers)))
    routes.monkeypatch.setattr(em, "EntityManager", lambda db: _Workspace())
    body = routing.TriggerSetupRequest(trigger_config={"project_key": "OPS"})

    stored, callback_url = routing._setup_trigger_subscribe(None, CTX, body)

    assert saved == [stored] and (stored.entity_pk, stored.instance_id) == (11, "ti_1")
    assert triggers.created == [("JIRA_NEW_ISSUE_TRIGGER", C1, None, {"project_key": "OPS"})]
    assert callback_url.endswith("/api/composio/webhook")


def test_a_trigger_belongs_to_its_app_by_the_catalogue_else_by_its_prefix():
    from core.composio.app_triggers import belongs_to_app

    cached = {"GITHUB_COMMIT_EVENT", "GITHUB_PULL_REQUEST_EVENT"}
    assert belongs_to_app("github_commit_event", "GITHUB", cached)
    assert not belongs_to_app("GITHUB_STAR_ADDED", "GITHUB", cached), "the catalogue decides when it has triggers"
    assert belongs_to_app("jira_new_issue_trigger", "JIRA", set())
    assert not belongs_to_app("JIRAX_NEW_ISSUE", "JIRA", set())
    assert not belongs_to_app("SLACK_RECEIVE_MESSAGE", "GITHUB", set())


def test_the_app_a_trigger_belongs_to_is_the_catalogues_else_the_longest_prefix():
    from core.composio.app_triggers import owning_app

    uncached = {"GOOGLE": set(), "GOOGLE_DRIVE": set(), "SLACK": set()}
    assert owning_app("google_drive_new_file", uncached) == "GOOGLE_DRIVE", "the longest app name wins"
    assert owning_app("GOOGLE_CALENDAR_EVENT", uncached) == "GOOGLE"
    assert owning_app("JIRA_NEW_ISSUE_TRIGGER", uncached) is None
    cached = {"GOOGLE_DRIVE": set(), "DRIVE_SYNC": {"GOOGLE_DRIVE_SYNC_EVENT"}}
    assert owning_app("GOOGLE_DRIVE_SYNC_EVENT", cached) == "DRIVE_SYNC", "the catalogue before any prefix"




def test_an_app_the_catalogue_has_no_triggers_for_is_matched_by_its_prefix(two_workspaces, new_session):  # noqa: F811
    from core.composio.app_triggers import switch_off_app_triggers

    seed = two_workspaces
    s = new_session()

    switched = switch_off_app_triggers(s, _Unsubscribing(), seed.entities[0], seed.uncached.lower())

    assert len(switched) == 1
    check = new_session()
    assert f"{seed.uncached}_EVENT" not in _active_triggers(check, seed.entities[0])
    assert f"{seed.uncached}_EVENT" in _active_triggers(check, seed.entities[1])


def _create_for(session, entity_pk, trigger_name):
    """Create a trigger the way every caller does; answers what the SDK was asked."""
    from core.composio.app_triggers import create_trigger

    triggers = _Triggers()
    client = _real_client(SimpleNamespace(triggers=triggers))
    create_trigger(session, client, {"id": entity_pk, "composio_entity_id": "prd286-user"}, trigger_name)
    return triggers.created


def test_a_trigger_for_an_app_with_an_active_row_is_created_on_its_account(two_workspaces, new_session):  # noqa: F811
    seed = two_workspaces

    asked = _create_for(new_session(), seed.entities[0], f"{seed.app}_PUSH")

    assert asked == [(f"{seed.app}_PUSH", None, "ca_0", None)], "this workspace's live account, alone"


def test_a_trigger_whose_app_has_no_active_row_names_the_user_only(two_workspaces, new_session):  # noqa: F811
    seed = two_workspaces

    asked = _create_for(new_session(), seed.entities[0], f"{seed.uncached}_EVENT")

    assert asked == [(f"{seed.uncached}_EVENT", "prd286-user", None, None)]


def test_another_workspaces_live_account_is_never_used(two_workspaces, new_session):  # noqa: F811
    from sqlalchemy import text

    seed = two_workspaces
    s = new_session()
    s.execute(text("UPDATE composio_connections SET status = 'pending' WHERE entity_id = :e"), {"e": seed.entities[0]})
    s.commit()

    asked = _create_for(new_session(), seed.entities[0], f"{seed.app}_PUSH")

    assert asked == [(f"{seed.app}_PUSH", "prd286-user", None, None)], "the other workspace's ca_1 is not ours"


# --- one row per entity and trigger name ----------------------------------------------------


def _rows(session, entity_pk, trigger_name):
    from core.models.composio import TriggerSubscription

    return session.query(TriggerSubscription).filter(TriggerSubscription.entity_id == entity_pk,
                                                     TriggerSubscription.trigger_name == trigger_name).all()


def _subscribe(seed, trigger_name, **fields):
    """``POST /api/composio/triggers/subscribe`` for the first workspace, on the real database."""
    import tests.conftest as _conftest

    _conftest._restore_real_app_modules()
    from api import composio as composio_api

    return composio_api, composio_api.TriggerSubscriptionRequest(trigger_name=trigger_name, **fields), \
        SimpleNamespace(workspace_id=seed.workspaces[0])


def test_a_trigger_switched_off_by_a_disconnect_can_be_subscribed_again(two_workspaces, new_session, monkeypatch):  # noqa: F811
    from core.composio.app_triggers import switch_off_app_triggers
    from core.models.composio import TriggerSubscription

    seed = two_workspaces
    mine, theirs = seed.entities
    triggers = _Triggers()
    client = _real_client(SimpleNamespace(triggers=triggers))
    switch_off_app_triggers(new_session(), client, mine, seed.app)
    composio_api, request, ctx = _subscribe(seed, f"{seed.app}_PUSH")
    monkeypatch.setattr(composio_api, "get_composio_client", lambda: client)

    answer = composio_api.subscribe_to_trigger(request=request, ctx=ctx, db=new_session())

    check = new_session()
    rows = check.query(TriggerSubscription).filter(TriggerSubscription.trigger_name == f"{seed.app}_PUSH").all()
    mine_rows = [r for r in rows if r.entity_id == mine]
    assert [(r.id, r.is_active, r.composio_subscription_id) for r in mine_rows] == [(answer["subscription_id"], True, "ti_1")]
    (their_row,) = [r for r in rows if r.entity_id == theirs]
    assert (their_row.is_active, their_row.composio_subscription_id) == (True, f"ti_1_{seed.app.lower()}_push")
    assert "ti_1" not in triggers.deleted


def _route_with(seed, monkeypatch, trigger_name, **fields):
    """The subscribe route on the real database, with a fake SDK; answers (route, request, ctx, triggers)."""
    triggers = _Triggers()
    composio_api, request, ctx = _subscribe(seed, trigger_name, **fields)
    monkeypatch.setattr(composio_api, "get_composio_client", lambda: _real_client(SimpleNamespace(triggers=triggers)))
    return composio_api, request, ctx, triggers


def test_the_same_target_subscribing_again_reuses_its_row(two_workspaces, new_session, monkeypatch):  # noqa: F811
    seed = two_workspaces
    composio_api, request, ctx, triggers = _route_with(seed, monkeypatch, f"{seed.app}_PUSH")

    composio_api.subscribe_to_trigger(request=request, ctx=ctx, db=new_session())

    rows = _rows(new_session(), seed.entities[0], f"{seed.app}_PUSH")
    assert [(r.is_active, r.composio_subscription_id, r.agent_id, r.workflow_id) for r in rows] == [(True, "ti_1", None, None)]
    assert triggers.deleted == [f"ti_0_{seed.app.lower()}_push"], "the instance it held is not left at Composio"


def test_a_second_subscriber_with_another_target_is_refused_before_composio(two_workspaces, new_session, monkeypatch):  # noqa: F811
    seed = two_workspaces
    composio_api, request, ctx, triggers = _route_with(seed, monkeypatch, f"{seed.app}_PUSH", agent_id=seed.agents[0])

    with pytest.raises(HTTPException) as refused:
        composio_api.subscribe_to_trigger(request=request, ctx=ctx, db=new_session())

    assert refused.value.status_code == 409 and "another agent or Playbook" in refused.value.detail
    assert triggers.created == [] and triggers.deleted == [], "nothing made at Composio, nothing to clean up"
    rows = _rows(new_session(), seed.entities[0], f"{seed.app}_PUSH")
    assert [(r.is_active, r.composio_subscription_id, r.agent_id) for r in rows] == \
        [(True, f"ti_0_{seed.app.lower()}_push", None)], "the first subscriber keeps its trigger"


def test_the_same_trigger_in_another_case_is_the_same_trigger(two_workspaces, new_session, monkeypatch):  # noqa: F811
    seed = two_workspaces
    composio_api, request, ctx, triggers = _route_with(seed, monkeypatch, f"{seed.app.lower()}_push", agent_id=seed.agents[0])

    with pytest.raises(HTTPException) as refused:
        composio_api.subscribe_to_trigger(request=request, ctx=ctx, db=new_session())

    assert refused.value.status_code == 409 and triggers.created == []
    assert [r.trigger_name for r in _rows(new_session(), seed.entities[0], f"{seed.app}_PUSH")] == [f"{seed.app}_PUSH"]


def test_a_second_playbook_on_the_same_trigger_is_not_registered_and_does_not_raise(two_workspaces, new_session, monkeypatch):  # noqa: F811
    import core.composio.client as cc
    import tests.conftest as _conftest

    _conftest._restore_real_app_modules()
    from api.workflow_recipes import _auto_register_trigger

    seed = two_workspaces
    triggers = _Triggers()
    monkeypatch.setattr(cc, "get_composio_client", lambda: _real_client(SimpleNamespace(triggers=triggers)))
    schedule = {"type": "trigger", "trigger_config": {"source": "composio", "trigger_name": f"{seed.app}_PUSH"}}

    registered = _auto_register_trigger(SimpleNamespace(id=987654, schedule_config=schedule), seed.workspaces[0], new_session())

    assert registered is None and triggers.created == []
    assert [r.workflow_id for r in _rows(new_session(), seed.entities[0], f"{seed.app}_PUSH")] == [None]


def test_a_subscription_that_cannot_be_saved_leaves_no_instance_at_composio(new_session):
    from sqlalchemy.exc import IntegrityError

    from core.composio.app_triggers import NewSubscription, save_subscription

    triggers = _Triggers()
    no_such_entity = NewSubscription(-1, "W1X_EVENT", "ti_orphan", "https://example.invalid/hook")

    with pytest.raises(IntegrityError):
        save_subscription(new_session(), _real_client(SimpleNamespace(triggers=triggers)), no_such_entity)

    assert triggers.deleted == ["ti_orphan"]


def test_a_failed_save_never_removes_the_instance_the_row_still_holds(two_workspaces, new_session):  # noqa: F811
    from sqlalchemy.exc import IntegrityError

    from core.composio.app_triggers import NewSubscription, save_subscription

    seed = two_workspaces
    held = f"ti_0_{seed.app.lower()}_push"
    triggers = _Triggers()
    same_target_same_id = NewSubscription(seed.entities[0], f"{seed.app}_PUSH", held, None)  # callback_url NOT NULL: fails

    with pytest.raises(IntegrityError):
        save_subscription(new_session(), _real_client(SimpleNamespace(triggers=triggers)), same_target_same_id)

    assert triggers.deleted == [], "Composio answered the instance the row holds: it is working and stays"
    assert [r.composio_subscription_id for r in _rows(new_session(), seed.entities[0], f"{seed.app}_PUSH")] == [held]
