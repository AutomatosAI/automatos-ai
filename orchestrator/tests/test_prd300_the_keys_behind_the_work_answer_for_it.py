"""PRD-300 §5.4 (23 Dec 2026): the keys an agent's work records answer for the version the agent saves on it.

* A ticket names the keys that worded it, a Playbook the keys that made or changed it, a Mission the keys that made
  or changed its plan; each key stands for the person who made it, so that person does not approve the version.
* A ticket an agent or the platform filed names someone unknown beside the keys that worded it since, unless its
  Mission or its Playbook run names somebody.
* A Playbook run's starter: the key, or the person its row records; nobody for a run its schedule, a webhook or an
  app's trigger started; someone unknown for any other run that records nobody (a rerun, a tool's run, anything
  else), so its version is never approved.

Real Postgres for the rows and routes, in a transaction rolled back at the end (``savepoint_session``).
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest

from config import config
from core.auth.server_key_gate import API_KEY_FILER, KEY_RUN_METADATA
from modules.tools.discovery import dashboard_answerable as answerable_work
from modules.tools.discovery import dashboard_standing as standing
from modules.tools.discovery import dashboard_work_people as people
from services.dashboards.makers import MAKER_AGENT, UNKNOWN_PERSON, Maker, maker_caller
from services.dashboards.records import NewDashboard, make_dashboard
from services.key_work_marks import WORDED_BY_KEYS
from services.mission_key_record import BY, EARLIER, PLAN_BY_A_KEY, STARTED_BY
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_dashboards as d
from tests import helpers_prd300_feeds as f

AGENT = "41"


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "ENTERPRISE_CALLS_COMPOSIO", "true")
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    f.deny(monkeypatch)
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def ws(db):
    return h.workspace(db)


def _manager(db, ws, role):
    ctx, pk = h.member(db, ws, role)
    return d.client_factory(db)(ctx), pk


def _accountable(db, ws, **context):
    return answerable_work.accountable_for_the_work(db, ws, answerable_work.work_of_the_call(standing.SAVE, context))


def _key_of(db, ws, person):
    return d.key_made_by(db, ws, person).user.id


def _playbook(db, ws, maker, changelog):
    from core.models.core import WorkflowTemplate

    playbook = WorkflowTemplate(template_id=f"prd300-{uuid.uuid4().hex[:8]}", name="Orders", description="Orders",
                                steps=[], workspace_id=ws, owner_type="workspace", owner_id=str(ws), is_public=False,
                                template_definition={}, created_by="owner", created_by_user_id=maker,
                                changelog=changelog)
    db.add(playbook)
    db.flush()
    return playbook


def _run(db, ws, playbook, triggered_by):
    from core.models.core import RecipeExecution

    run = f"exec-{uuid.uuid4().hex[:12]}"
    db.add(RecipeExecution(execution_id=run, recipe_id=playbook.id, workspace_id=ws, status="running",
                           triggered_by=triggered_by))
    db.flush()
    return run


def test_the_maker_of_a_key_that_reworded_the_ticket_may_not_approve_the_agents_version(db, ws):
    from core.models.core import BoardTask

    (owner, _), (admin, admin_pk) = _manager(db, ws, "owner"), _manager(db, ws, "admin")
    filer = h.person(db)[0]
    ticket = BoardTask(workspace_id=ws, title="Orders dashboard", status="in_progress", created_by_type="user",
                       created_by_id=str(filer), planning_data={WORDED_BY_KEYS: [_key_of(db, ws, admin_pk)]})
    db.add(ticket)
    db.flush()

    accountable = _accountable(db, ws, board_task_id=ticket.id)
    assert accountable == tuple(sorted((str(filer), str(admin_pk))))

    caller = maker_caller(ws, Maker(MAKER_AGENT, AGENT, "Scout", accountable=accountable))
    made = make_dashboard(db, caller, NewDashboard(title=d.TITLE, document=d.document()))
    db.commit()  # a refused request rolls its session back: what it decides on must be stored first
    dashboard_id, version = made["dashboard"]["id"], made["waiting"]["version"]
    assert admin.post(d.url(dashboard_id, f"/versions/{version}/approve")).status_code == 403
    assert owner.post(d.url(dashboard_id, f"/versions/{version}/approve")).status_code == 200


def test_a_playbook_names_the_makers_of_the_keys_that_changed_it(db, ws):
    maker, key_maker = h.person(db)[0], h.person(db)[0]
    playbook = _playbook(db, ws, maker, [{"by": _key_of(db, ws, key_maker), "change": "steps"}])

    run = _run(db, ws, playbook, "cron_scheduler")

    assert _accountable(db, ws, playbook_execution_id=run) == tuple(sorted((str(maker), str(key_maker))))


def test_a_mission_names_the_keys_that_made_or_changed_its_plan():
    db = MagicMock()
    plan = {PLAN_BY_A_KEY: {BY: "sdk:a", EARLIER: ["sdk:b"]}}
    run_id = str(uuid.uuid4())

    db.query.return_value.filter.return_value.first.return_value = ("owner@example.com", plan)
    assert people.mission_people(db, uuid.uuid4(), run_id) == {"owner@example.com", "sdk:a", "sdk:b"}
    db.query.return_value.filter.return_value.first.return_value = ("7", {**plan, STARTED_BY: {BY: "sdk:c"}})
    assert people.mission_people(db, uuid.uuid4(), run_id) == {"sdk:c", "sdk:a", "sdk:b"}


@pytest.mark.parametrize("triggered_by, starter", [
    ("cron_scheduler", set()),
    ("webhook", set()),
    ("workspace_webhook", set()),
    ("composio_trigger", set()),
    ("socials_plan_research", set()),
    ("priya@example.com", {"priya@example.com"}),
    ("user:12", {"12"}),
    ("rerun", {UNKNOWN_PERSON}),
    ("watch_rerun", {UNKNOWN_PERSON}),
    ("platform_action", {UNKNOWN_PERSON}),
    ("user:", {UNKNOWN_PERSON}),
    ("", {UNKNOWN_PERSON}),
    (None, {UNKNOWN_PERSON}),
    ("anything else", {UNKNOWN_PERSON}),
])
def test_a_runs_starter_is_the_person_its_row_records_and_nobody_only_for_an_unattended_run(triggered_by, starter):
    assert people.run_starter(NS(triggered_by=triggered_by, execution_metadata={})) == starter


def test_a_run_a_key_started_names_the_key():
    run = NS(triggered_by=API_KEY_FILER, execution_metadata={KEY_RUN_METADATA: "sdk:k"})
    assert people.run_starter(run) == {"sdk:k"}


def test_the_unattended_starters_are_the_ones_their_writers_record():
    from modules.tools.discovery.dashboard_run_asker import STARTED_BY_ITS_SCHEDULE
    from services.socials_plan_research import WEEKLY_TRIGGER

    assert people.STARTED_BY_THE_WEEK == WEEKLY_TRIGGER
    assert STARTED_BY_ITS_SCHEDULE == "cron_scheduler"


def test_a_rerun_with_nobody_recorded_is_answered_for_by_someone_unknown(db, ws):
    maker = h.person(db)[0]
    run = _run(db, ws, _playbook(db, ws, maker, []), "rerun")

    assert _accountable(db, ws, playbook_execution_id=run) == tuple(sorted((str(maker), UNKNOWN_PERSON)))


@pytest.mark.parametrize("filed_by_type", ["agent", "platform"])
def test_a_ticket_an_agent_filed_and_a_key_reworded_names_someone_unknown_too(db, ws, filed_by_type):
    from core.models.core import BoardTask

    key_maker = h.person(db)[0]
    ticket = BoardTask(workspace_id=ws, title="Orders dashboard", status="in_progress", created_by_type=filed_by_type,
                       created_by_id="7", planning_data={WORDED_BY_KEYS: [_key_of(db, ws, key_maker)]})
    db.add(ticket)
    db.flush()

    assert _accountable(db, ws, board_task_id=ticket.id) == tuple(sorted((str(key_maker), UNKNOWN_PERSON)))
