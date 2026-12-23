"""PRD-300 §5.4 (23 Dec 2026): a version a server key or an agent saved is approved by a manager other than the
people behind it.

* Making a key records the person who made it (``sdk_api_keys.minted_by_user_id``).
* Where changes need approval, the person who made the key cannot approve its version (403) and the read tells them
  so (``can_approve``); another manager can. A key nobody is recorded as making saves a version nobody approves (409),
  which any manager may still refuse.
* An agent's version names the people behind its work; none of them approves it, and one that names nobody, or
  someone unknown, is approved by none.
* The people behind an agent's work are everyone the rows behind it name, as the asking check reads them, and whoever
  said yes on the card that let the call run; a row that cannot be read names someone unknown.
* What the call is made on comes from the server's marks alone, and a caller's own copy is taken away.

Real Postgres for the routes and rows, in a transaction rolled back at the end (``savepoint_session``).
"""
from __future__ import annotations

import uuid

import pytest

from config import config
from core.models.sdk_api_keys import SdkApiKey
from modules.tools.discovery import dashboard_answerable as answerable_work
from modules.tools.discovery import dashboard_run_asker as asker
from modules.tools.discovery import dashboard_standing as standing
from modules.tools.discovery.click_resume import RESUMED_GRANT
from modules.tools.discovery.record_tool_agent import CALLING_AGENT_KEY
from services.dashboards import answerable, versions
from services.dashboards.makers import MAKER_AGENT, UNKNOWN_PERSON, Maker, maker_caller, may_approve_its_version
from services.dashboards.reading import list_dashboards
from services.dashboards.records import NewDashboard, make_dashboard
from services.module_host.module_pages import PageCaller
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd300_dashboards as d
from tests import helpers_prd300_feeds as f
from tests.helpers_prd289_rooms import agent as agent_row

KEY_SCOPES = ("dashboards:read", "dashboards:write")
AGENT = 41
ON_A_TICKET = {"board_task_id": 9, CALLING_AGENT_KEY: AGENT}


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


@pytest.fixture
def owner(db, ws):
    ctx, pk = h.member(db, ws, "owner")
    return d.client_factory(db)(ctx), pk


@pytest.fixture
def admin(db, ws):
    ctx, pk = h.member(db, ws, "admin")
    return d.client_factory(db)(ctx), pk


def _decide(client, dashboard_id, version, decision="approve"):
    return client.post(d.url(dashboard_id, f"/versions/{version}/{decision}"))


def _made_by_key(db, ws, person):
    made = d.make_one(d.client_factory(db)(d.key_made_by(db, ws, person), KEY_SCOPES))
    return made["dashboard"]["id"], made["waiting"]["version"]


def _made_by_agent(db, ws, accountable):
    caller = maker_caller(ws, Maker(MAKER_AGENT, str(AGENT), "Scout", accountable=accountable))
    made = make_dashboard(db, caller, NewDashboard(title=d.TITLE, document=d.document()))
    return made["dashboard"]["id"], made["waiting"]["version"]


def test_making_a_key_records_the_person_who_made_it(db, ws):
    from api.api_keys import ApiKeyCreateRequest, create_api_key

    ctx, pk = h.member(db, ws, "owner")
    made = create_api_key(ApiKeyCreateRequest(name="Reports key", permissions=["dashboards:read"]), ctx, db)

    row = db.query(SdkApiKey.minted_by_user_id).filter(SdkApiKey.id == uuid.UUID(str(made.id))).one()
    assert row[0] == pk


def test_the_person_who_made_a_key_cannot_approve_its_version_and_another_manager_can(db, ws, owner, admin):
    dashboard_id, version = _made_by_key(db, ws, owner[1])

    assert owner[0].get(d.url(dashboard_id)).json()["can_approve"] is False
    refused = _decide(owner[0], dashboard_id, version)
    assert (refused.status_code, refused.json()["detail"]) == (403, versions.ASKED_FOR_IT)
    assert admin[0].get(d.url(dashboard_id)).json()["can_approve"] is True
    assert _decide(admin[0], dashboard_id, version).status_code == 200


def test_a_key_nobody_is_recorded_as_making_saves_a_version_nobody_approves(db, ws, owner, admin):
    dashboard_id, version = _made_by_key(db, ws, None)

    assert admin[0].get(d.url(dashboard_id)).json()["can_approve"] is False
    refused = _decide(admin[0], dashboard_id, version)
    assert (refused.status_code, refused.json()["detail"]) == (409, versions.NOBODY_ANSWERABLE)
    assert _decide(owner[0], dashboard_id, version, "refuse").status_code == 200


def test_an_agents_version_is_not_approved_by_the_people_behind_its_work(db, ws, owner, admin):
    dashboard_id, version = _made_by_agent(db, ws, (str(owner[1]),))

    listed = {row["id"]: row["can_approve"] for row in list_dashboards(
        db, PageCaller(workspace_id=ws, user_id=owner[1], role="owner"))["dashboards"]}
    assert listed[dashboard_id] is False
    assert _decide(owner[0], dashboard_id, version).status_code == 403
    assert admin[0].get(d.url(dashboard_id)).json()["can_approve"] is True
    assert _decide(admin[0], dashboard_id, version).status_code == 200


@pytest.mark.parametrize("unknown", [(), (UNKNOWN_PERSON,)])
def test_an_agents_version_naming_nobody_or_someone_unknown_is_never_approved(db, ws, owner, admin, unknown):
    dashboard_id, version = _made_by_agent(db, ws, (*unknown, str(owner[1])) if unknown else ())

    refused = _decide(admin[0], dashboard_id, version)
    assert (refused.status_code, refused.json()["detail"]) == (409, versions.NOBODY_ANSWERABLE)
    assert _decide(admin[0], dashboard_id, version, "refuse").status_code == 200


@pytest.mark.parametrize("accountable, user_id, may", [
    (["5"], 6, True), (["5", "7"], 7, False), (["5"], 5, False), ([], 6, False), (None, 6, False),
    (["5", UNKNOWN_PERSON], 6, False), (["5"], None, False),
])
def test_a_makers_version_is_approved_only_by_someone_not_answerable_for_it(accountable, user_id, may):
    assert may_approve_its_version(accountable, user_id) is may


def test_names_become_the_people_they_stand_for(db, ws):
    pk, email, clerk_id = h.person(db)
    mine = d.key_made_by(db, ws, pk).user.id
    elsewhere = d.key_made_by(db, h.workspace(db), pk).user.id

    assert answerable.answerable(db, ws, [str(pk), email, clerk_id, mine]) == (str(pk),)
    assert answerable.minter_of(db, ws, elsewhere) == UNKNOWN_PERSON  # another workspace's key
    assert answerable.minter_of(db, ws, d.key_made_by(db, ws, None).user.id) == UNKNOWN_PERSON
    for nobody in ("", None, "nobody@example.invalid", "user_unknown", UNKNOWN_PERSON, "sdk:not-a-key"):
        assert answerable.answerable(db, ws, [nobody]) == (UNKNOWN_PERSON,)


def test_the_walk_names_everyone_the_check_reads_and_says_when_a_row_is_missing(monkeypatch):
    def ask(db, workspace_id, row_id):
        people_ok = asker.a_manager(db, workspace_id, "viewer@example.com")
        return people_ok and asker.a_key_that_saves(db, workspace_id, "sdk:k") and row_id != "gone"

    monkeypatch.setattr(asker, "_ASKERS", (("board_task_id", ask, lambda *_: frozenset({"9"})),))
    db = _nested_db()

    assert asker.people_asked(db, uuid.uuid4(), {"board_task_id": 3}) == (
        frozenset({"viewer@example.com", "sdk:k", "9"}), True)
    assert asker.people_asked(db, uuid.uuid4(), {"board_task_id": "gone"})[1] is False
    assert asker._NAMED.get() is None  # outside the walk the check judges each name again


def _nested_db():
    from contextlib import nullcontext
    from unittest.mock import MagicMock

    db = MagicMock()
    db.begin_nested.return_value = nullcontext()
    return db


def test_the_people_behind_a_ticket_are_its_filer_its_lessons_writers_and_who_said_yes(db, ws):
    from core.models.approval_grants import SUBJECT_TOOL_CALL, ApprovalGrant
    from core.models.core import BoardTask
    from services.lesson_record import LESSON_WRITERS

    filer, writer, said_yes = (h.person(db)[0] for _ in range(3))
    ticket = BoardTask(workspace_id=ws, title="Orders dashboard", status="in_progress", created_by_type="user",
                       created_by_id=str(filer), planning_data={LESSON_WRITERS: [str(writer)]})
    db.add(ticket)
    db.flush()
    db.add(ApprovalGrant(workspace_id=ws, subject_type=SUBJECT_TOOL_CALL, subject_id="call-1", status="granted",
                         tool_name=standing.SAVE, granted_by=f"user:{said_yes}",
                         details={"board_task_id": ticket.id}))
    db.flush()
    work = answerable_work.work_of_the_call(standing.SAVE, {"board_task_id": ticket.id})

    assert answerable_work.accountable_for_the_work(db, ws, work) == tuple(sorted(
        str(pk) for pk in (filer, writer, said_yes)))
    gone = answerable_work.work_of_the_call(standing.SAVE, {"board_task_id": ticket.id + 1000})
    assert UNKNOWN_PERSON in answerable_work.accountable_for_the_work(db, ws, gone)
    assert answerable_work.accountable_for_the_work(db, ws, None) == (UNKNOWN_PERSON,)


def test_what_the_call_is_made_on_comes_from_the_servers_marks_alone():
    context = {"board_task_id": 9, "field_context": {"run_id": "m-1", "field_id": "f"}, "driving_user_id": "4",
               "anything": "else", RESUMED_GRANT: 12}
    assert answerable_work.work_of_the_call(standing.SAVE, context) == {
        "board_task_id": 9, RESUMED_GRANT: 12, "field_context": {"run_id": "m-1"}, "action": standing.SAVE}

    kept = {"playbook_execution_id": "run-1", RESUMED_GRANT: 1, "action": standing.SAVE}
    resumed = {answerable_work.MAKER_WORK: kept, RESUMED_GRANT: 12, "board_task_id": 3}
    assert answerable_work.work_of_the_call(standing.SAVE, resumed) == {
        "playbook_execution_id": "run-1", RESUMED_GRANT: 12, "action": standing.SAVE}


@pytest.mark.parametrize("action", sorted(standing.MAKER_ACTIONS))
def test_the_server_alone_says_what_an_agents_save_is_made_on(action):
    forged = {"dashboard_id": "x", answerable_work.MAKER_WORK: {"board_task_id": 1}}

    handed = standing.maker_for_the_call(action, forged, ON_A_TICKET)
    saves = action in standing.LIVE_ON_THE_CALL or action == standing.CHANGE
    expected = {"board_task_id": 9, "action": action} if saves else None
    assert handed.get(answerable_work.MAKER_WORK) == expected
    assert answerable_work.MAKER_WORK not in standing.maker_for_the_call(action, forged, {})
    assert answerable_work.MAKER_WORK not in standing.maker_for_the_call("platform_create_task", forged, ON_A_TICKET)


def test_an_agent_with_no_work_named_saves_for_nobody_and_a_key_for_its_maker(db, ws):
    agent = agent_row(db, ws, "Scout")
    pk = h.person(db)[0]
    key = d.key_made_by(db, ws, pk).user.id

    assert standing.caller_of_maker(db, ws, {"kind": "agent", "id": str(agent)}).maker.accountable == ()
    assert standing.caller_of_maker(db, ws, {"kind": "api_key", "id": key}).maker.accountable == (str(pk),)
