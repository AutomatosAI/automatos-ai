"""PRD-319 US-105: a timer is on, off, held or unpaid, and the list, the details and the Calendar say the same.

Off is asked first, then held (the breaker: the last runs all failed), then unpaid (nothing can pay for background
work). The state is worked out from the runs; a list of Playbooks reads them once.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import event

from config import config
from services.credits import routing
from tests.helpers_prd299 import drop_workspace, make_workspace
from tests.helpers_prd299_w2_playbooks import seed_playbook

DAILY = {"type": "cron", "cron_expression": "0 9 * * *", "timezone": "Europe/London"}
OFF = {**DAILY, "enabled": False}
HELD_NOTE = "Held: the last 3 runs failed. Run it now; if it works, the timer starts again."
UNPAID_NOTE = "Unpaid: scheduled work is not running. Add your own AI key in Settings > Models."


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


@pytest.fixture
def paid(monkeypatch):
    state = NS(allowed=True)
    monkeypatch.setattr(config, "PLAYBOOK_BREAKER_THRESHOLD", 3)
    monkeypatch.setattr(routing, "background_allowed", lambda db, ws: state.allowed)
    return state


@pytest.fixture
def ws(new_session):
    workspace = make_workspace(new_session, "prd319-us105")
    yield workspace
    drop_workspace(new_session, workspace, ("recipe_executions", "workflow_recipes"))


def _playbook(new_session, ws, name="Digest", schedule=DAILY, runs=(), metadata=None):
    """A Playbook and its runs, ``runs`` naming their statuses oldest first."""
    from core.models.core import RecipeExecution

    s = new_session()
    playbook = seed_playbook(s, ws, name, [], schedule_config=schedule)
    for n, status in enumerate(runs):
        s.add(RecipeExecution(execution_id=f"exec-{uuid.uuid4().hex[:12]}", recipe_id=playbook,
                              workspace_id=UUID(ws), status=status, execution_metadata=metadata,
                              started_at=datetime(2026, 12, 1) + timedelta(hours=n)))
    s.commit()
    s.close()
    return playbook


def _listed(new_session, ws):
    from api.workflow_recipes import list_workflow_recipes

    answer = list_workflow_recipes(ctx=NS(workspace_id=UUID(ws)), is_featured=None, is_public=None, search=None,
                                   skip=0, limit=100, sort_by="name", db=new_session())
    return {p["id"]: (p["schedule_state"], p["schedule_note"]) for p in answer["items"]}


def _details(new_session, ws, playbook):
    from api.workflow_recipes import get_workflow_recipe

    answer = get_workflow_recipe(str(playbook), ctx=NS(workspace_id=UUID(ws)), db=new_session())
    return answer["schedule_state"], answer["schedule_note"]


def _calendar(new_session, ws):
    from services.activity_service import ActivityService

    items = ActivityService(new_session(), UUID(ws)).get_schedule()["scheduled"]
    return {i["playbook_id"]: (i["schedule_state"], i["schedule_note"]) for i in items if i["type"] == "recipe"}


def test_the_three_screens_say_on_off_and_held(paid, new_session, ws):
    on = _playbook(new_session, ws, "a", runs=("failed", "failed", "completed", "failed"))
    off = _playbook(new_session, ws, "b", schedule=OFF, runs=("failed",) * 3)
    held = _playbook(new_session, ws, "c", runs=("completed", "failed", "failed", "failed"))
    by_hand = _playbook(new_session, ws, "d", schedule={"type": "manual"})

    assert _listed(new_session, ws) == {
        on: ("on", None), off: ("off", None), held: ("held", HELD_NOTE), by_hand: (None, None)}
    assert _details(new_session, ws, held) == ("held", HELD_NOTE)
    assert _details(new_session, ws, off) == ("off", None)
    assert _calendar(new_session, ws) == {on: ("on", None), held: ("held", HELD_NOTE)}


def test_unpaid_comes_after_off_and_held(paid, new_session, ws):
    live = _playbook(new_session, ws, "a")
    off = _playbook(new_session, ws, "b", schedule=OFF)
    held = _playbook(new_session, ws, "c", runs=("failed",) * 3)
    paid.allowed = False

    listed = _listed(new_session, ws)

    assert listed == {live: ("unpaid", UNPAID_NOTE), off: ("off", None), held: ("held", HELD_NOTE)}
    assert _details(new_session, ws, live) == ("unpaid", UNPAID_NOTE)
    assert _calendar(new_session, ws) == {live: ("unpaid", UNPAID_NOTE), held: ("held", HELD_NOTE)}


def test_a_good_run_by_hand_clears_held_everywhere(paid, new_session, ws):
    playbook = _playbook(new_session, ws, runs=("failed", "failed", "failed", "completed"))

    assert _listed(new_session, ws)[playbook] == ("on", None)
    assert _details(new_session, ws, playbook) == ("on", None)
    assert _calendar(new_session, ws)[playbook] == ("on", None)


def test_a_run_that_stopped_to_ask_is_not_a_failure(paid, new_session, ws):
    from services.playbook_owner_ask import STOPPED_KEY

    playbook = _playbook(new_session, ws, runs=("failed",) * 3, metadata={STOPPED_KEY: {"grant_id": 1}})

    assert _listed(new_session, ws)[playbook] == ("on", None)


def test_the_note_counts_as_the_setting_does_and_zero_holds_nothing(paid, new_session, ws, monkeypatch):
    playbook = _playbook(new_session, ws, runs=("failed",))

    monkeypatch.setattr(config, "PLAYBOOK_BREAKER_THRESHOLD", 1)
    assert _listed(new_session, ws)[playbook] == (
        "held", "Held: the last run failed. Run it now; if it works, the timer starts again.")
    monkeypatch.setattr(config, "PLAYBOOK_BREAKER_THRESHOLD", 0)
    assert _listed(new_session, ws)[playbook] == ("on", None)


def test_a_credit_check_that_fails_reads_as_paid_for(paid, new_session, ws, monkeypatch):
    def unreadable(db, workspace_id):
        raise RuntimeError("no ledger")

    monkeypatch.setattr(routing, "background_allowed", unreadable)
    playbook = _playbook(new_session, ws)

    assert _listed(new_session, ws)[playbook] == ("on", None)


@pytest.mark.parametrize("broken", ["runs", "credit"])
def test_a_refused_statement_leaves_the_rest_of_the_page_to_load(paid, new_session, ws, monkeypatch, broken):
    """Postgres refuses every later statement of a transaction in which one failed."""
    from sqlalchemy import text

    from services import playbook_breaker
    from services.schedule_state import schedule_states

    def refused(db, *_args):
        db.execute(text("SELECT 1 FROM no_such_table"))

    if broken == "runs":
        monkeypatch.setattr(playbook_breaker, "_newest_terminal_statuses", refused)
    else:
        monkeypatch.setattr(routing, "background_allowed", refused)
    db = new_session()

    assert schedule_states(db, ws, [NS(id=1, schedule_config=DAILY)]) == {1: "on"}
    assert db.execute(text("SELECT 1")).scalar() == 1


def test_a_chat_that_reads_the_schedule_still_gives_its_connection_back(paid, new_session, ws):
    from core.database.read_release import release_if_read_only
    from services.schedule_state import schedule_states

    db = new_session()
    schedule_states(db, ws, [NS(id=1, schedule_config=DAILY)])

    assert release_if_read_only(db) is True


def test_fifty_playbooks_ask_once_for_their_runs(paid, new_session, ws, engine):
    for n in range(50):
        _playbook(new_session, ws, f"p{n:02}", runs=("failed",) * 3)
    asked = []

    def count(_conn, _cursor, statement, *_rest):
        if "recipe_executions" in statement:
            asked.append(statement)

    event.listen(engine, "before_cursor_execute", count)
    try:
        listed = _listed(new_session, ws)
    finally:
        event.remove(engine, "before_cursor_execute", count)

    assert [state for state, _ in listed.values()] == ["held"] * 50
    assert len(asked) == 1


def test_the_notice_says_schedule_held(paid, monkeypatch):
    import asyncio

    from core.services.notification_dispatcher import NotificationDispatcher
    from services.playbook_scheduler import PlaybookSchedulerService

    sent = []

    async def record(self, **kwargs):
        sent.append(kwargs)
        return {"dispatched_to": []}

    monkeypatch.setattr(NotificationDispatcher, "dispatch", record)
    asyncio.run(PlaybookSchedulerService()._notify_playbook_benched(
        NS(commit=lambda: None), NS(id=4, name="Digest", workspace_id=uuid.uuid4()), threshold=3))

    assert (sent[0]["title"], sent[0]["message"]) == ("Schedule held: Digest", HELD_NOTE)


def test_the_daily_brief_leaves_out_held_and_unpaid_playbooks_and_skipped_tasks(monkeypatch):
    from datetime import timezone

    from services.activity_service import ActivityService
    from services.brief.today import today_rows

    items = [{"id": f"recipe-{state}", "type": "recipe", "name": str(state), "schedule_state": state,
              "next_run_at": "2026-12-24T09:00:00+00:00"} for state in ("on", "held", "unpaid")]
    items.append({"id": "task-1", "type": "task", "name": "Call", "next_run_at": "2026-12-24T10:00:00+00:00"})
    items.append({"id": "task-2", "type": "task", "name": "Skipped call", "schedule_state": "skipped",
                  "next_run_at": "2026-12-24T08:00:00+00:00"})
    monkeypatch.setattr(ActivityService, "get_schedule", lambda self, **_kwargs: {"scheduled": items})

    count, rows = today_rows(None, uuid.uuid4(), datetime(2026, 12, 24).date(), timezone.utc, "en")

    assert (count, [r.title for r in rows]) == (2, ["on", "Call"])


def test_a_playbook_reads_no_more_runs_than_the_breaker_counts(paid, new_session, ws, engine):
    playbook = _playbook(new_session, ws, runs=("completed",) * 5 + ("failed",) * 3)
    off = _playbook(new_session, ws, "b", schedule=OFF, runs=("failed",) * 3)
    asked = []

    def count(_conn, _cursor, statement, parameters, *_rest):
        if "recipe_executions" in statement:
            asked.append((statement, parameters))

    event.listen(engine, "before_cursor_execute", count)
    try:
        listed = _listed(new_session, ws)
    finally:
        event.remove(engine, "before_cursor_execute", count)

    assert (listed[playbook][0], listed[off][0]) == ("held", "off")
    [(statement, parameters)] = asked
    assert "LATERAL" in statement and "LIMIT" in statement
    assert off not in [value for value in parameters.values() if isinstance(value, int)]


def test_the_unpaid_words_offer_a_key_only_where_one_is_read(paid, new_session, ws, monkeypatch):
    from core.llm import key_resolver

    playbook = _playbook(new_session, ws)
    paid.allowed = False
    monkeypatch.setattr(key_resolver, "own_keys_readable", lambda: False)

    assert _listed(new_session, ws)[playbook] == ("unpaid", "Unpaid: scheduled work is not running.")
