"""PRD-299 US-201 (Playbooks): platform_delete_playbook and platform_schedule_playbook on a server key's turn.

On a key's call both wait for a person (PRD-299 section 5.5: a delete asks for confirmation, a timer runs work
again and again); once a person says yes, the handler runs on the key's turn. So their handlers are called here
on a server key's turn directly (``turn_surface(SERVER_KEY, scopes, key=...)``):

- a delete takes only a Playbook the key may change, and says what went with it (its runs, its timer, its
  trigger subscriptions, its memories; its cards stay); another workspace's Playbook and a system Playbook
  answer as one that is not there, and stay;
- a timer the key sets names the key (``set_by``), fires at most once every
  ``KEY_TIMER_MIN_INTERVAL_MINUTES``, never turns the owner's check off, and is registered with the scheduler
  as the workspace's own: its later runs carry no key's mark;
- a ``playbook_id`` in any form but a whole number or a string of digits (7.0, "7.0", true, "+7", " 7",
  "0_7") is refused as a Playbook that is not there, whatever ``playbook_name`` the call also sends: through
  the route nobody is asked about it, and on the key's turn nothing is deleted and no timer is set;
- where the handler's answer would carry an error's own text (a scheduler that refuses the timer, trigger
  subscriptions that could not be switched off), the key reads a fixed sentence; other callers read it as
  before.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from uuid import UUID

import pytest
from sqlalchemy import text

from modules.tools.discovery import playbook_key_fields as fields
from modules.tools.discovery import playbook_key_writes as key_writes
from modules.tools.discovery.playbook_delete_cleanup import TRIGGERS_NOT_OFF
from modules.tools.discovery.timer_target import NOT_FOUND
from tests.helpers_prd299 import call_tool, mint_server_key, route_client, tool_text
from tests.helpers_prd299_w2_playbooks import (
    WRITE,
    drop_shelf,
    misspelled_ids,
    no_redis,
    no_such_playbook,
    playbook_row,
    runs_of,
    seed_shelf,
)

KEY = "sdk:test"
CRON = "0 9 * * 1-5"
GRANTS = "SELECT count(*) FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)"
THE_KEYS_OWN = "Weekly menu"  # the name of the Playbook the key may change


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


class _Memory:
    """The Playbook memory store, standing in: nothing to erase."""

    def __init__(self):
        self._durable = SimpleNamespace(erase_namespace=self._erase)

    @staticmethod
    async def _erase(namespace):
        return 0

    @staticmethod
    def namespace(workspace_id):
        return SimpleNamespace(recipe=lambda key: f"recipe:{key}", recipe_agent=lambda key, agent: f"{key}:{agent}")


class _Scheduler:
    """This worker's scheduler, standing in: the turn each timer was registered on."""

    hosts_jobs = True

    def __init__(self):
        self.registered = []

    def schedule_playbook(self, playbook):
        from core.security.surface import keyed_turn, server_key_turn

        self.registered.append((playbook.id, server_key_turn(), keyed_turn()))

    def unschedule_playbook(self, playbook_id):
        pass


@pytest.fixture
def shelf(new_session, monkeypatch):
    from config import config

    scheduler = _Scheduler()
    monkeypatch.setattr(config, "RECIPE_SCHEDULER_ENABLED", True)
    monkeypatch.setattr("services.playbook_scheduler.get_playbook_scheduler", lambda: scheduler)
    monkeypatch.setattr("modules.memory.unified_memory_service.get_unified_memory_service", _Memory)
    shelf = seed_shelf(new_session)
    s = new_session()
    s.execute(text(
        "INSERT INTO recipe_executions (execution_id, recipe_id, workspace_id, status, started_at, triggered_by) "
        "VALUES (:e, :r, CAST(:w AS uuid), 'completed', now(), 'prd299')"),
        {"e": f"exec-prd299w2-{shelf['menu']}", "r": shelf["menu"], "w": shelf["ws"]})
    s.commit()
    s.close()
    yield {**shelf, "scheduler": scheduler, "new_session": new_session}
    drop_shelf(new_session, shelf)


@pytest.fixture
def keyed(shelf, monkeypatch):
    """The shelf with a real key holding playbooks:write and the route; no notice goes out for an approval."""
    monkeypatch.setattr("modules.tools.execution.tool_grants._notify_approval_pending", lambda grant, ws: None)
    no_redis(monkeypatch)
    key = mint_server_key(shelf["new_session"], shelf["ws"], WRITE)
    yield {**shelf, "key": key["key"], "client": route_client(monkeypatch)}
    s = shelf["new_session"]()
    s.execute(text("DELETE FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)"), {"w": shelf["ws"]})
    s.commit()
    s.close()


def _grants(shelf):
    s = shelf["new_session"]()
    try:
        return int(s.execute(text(GRANTS), {"w": shelf["ws"]}).scalar() or 0)
    finally:
        s.close()


def _over_the_route(keyed, action, params):
    """(whether the call was refused, the text the key reads)."""
    reply = call_tool(keyed["client"], keyed["key"], "run_action", {"action": action, "params": params})
    return reply["isError"], tool_text(reply)


def _on_the_keys_turn(shelf, handler_name, params):
    """The handler on a server key's turn, on a session of its own, closed after (as the route's is)."""
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.discovery import handlers_playbooks

    s = shelf["new_session"]()
    try:
        with turn_surface(SERVER_KEY, WRITE, key=KEY):
            return asyncio.run(getattr(handlers_playbooks, handler_name)(s, UUID(shelf["ws"]), params))
    finally:
        s.close()


def test_a_keys_delete_takes_its_runs_and_says_what_went_with_it(shelf):
    out = _on_the_keys_turn(shelf, "delete_playbook", {"playbook_id": shelf["menu"]})
    assert out["success"] is True, out
    assert out[key_writes.TOOK_WITH_IT] == key_writes.DELETE_TAKES.format(name="Weekly menu", runs=1, s="")
    assert playbook_row(shelf["new_session"], shelf["menu"]) is None
    assert runs_of(shelf["new_session"], [shelf["menu"]]) == []


@pytest.mark.parametrize("which", ("elsewhere", "house"))
def test_a_key_deletes_no_playbook_it_may_not_change_and_says_it_is_not_there(shelf, which):
    before = playbook_row(shelf["new_session"], shelf[which])
    nowhere = no_such_playbook(shelf["new_session"])
    theirs = _on_the_keys_turn(shelf, "delete_playbook", {"playbook_id": shelf[which]})
    none = _on_the_keys_turn(shelf, "delete_playbook", {"playbook_id": nowhere})
    assert theirs["success"] is False and theirs["error"] == none["error"].replace(str(nowhere), str(shelf[which]))
    assert theirs["error"] == key_writes.NO_PLAYBOOK_NUMBERED.format(said=shelf[which])
    assert playbook_row(shelf["new_session"], shelf[which]) == before


def test_a_key_deletes_by_name_only_a_playbook_it_may_change(shelf):
    by_name = _on_the_keys_turn(shelf, "delete_playbook", {"playbook_name": "Elsewhere menu"})
    assert by_name == {"success": False, "error": key_writes.NO_PLAYBOOK_CALLED.format(said="Elsewhere menu")}
    assert playbook_row(shelf["new_session"], shelf["elsewhere"]) is not None


def test_a_timer_a_key_sets_names_the_key_and_is_registered_with_no_mark(shelf):
    out = _on_the_keys_turn(shelf, "schedule_playbook", {"playbook_id": shelf["menu"], "cron_expression": CRON,
                                                         "timezone": "Europe/Lisbon"})
    assert out["success"] is True, out
    timer = playbook_row(shelf["new_session"], shelf["menu"])["schedule_config"]
    assert timer["cron_expression"] == CRON and timer[key_writes.SET_BY] == KEY and timer["enabled"] is True
    assert shelf["scheduler"].registered == [(shelf["menu"], False, False)]


def test_a_keys_timer_fires_at_most_once_an_hour(shelf):
    every_five = "*/5 * * * *"
    said = fields.TIMER_TOO_OFTEN.format(minutes=fields.KEY_TIMER_MIN_INTERVAL_MINUTES, cron=every_five)
    out = _on_the_keys_turn(shelf, "schedule_playbook", {"playbook_id": shelf["menu"], "cron_expression": every_five})
    assert out == {"success": False, "error": said}
    assert playbook_row(shelf["new_session"], shelf["menu"])["schedule_config"] is None
    assert shelf["scheduler"].registered == []


@pytest.mark.parametrize("often", ("*/5 * last * *", "0,30 9 * * mon", "59 8 * * *,0 9 * * *"),
                         ids=["the-schedulers-own-words", "twice-in-an-hour", "not-five-fields"])
def test_a_keys_timer_is_counted_as_the_scheduler_fires_it(shelf, often):
    """The bound reads a cron with the trigger the scheduler registers: one only the scheduler reads is
    still counted, and one it cannot read sets no timer."""
    out = _on_the_keys_turn(shelf, "schedule_playbook", {"playbook_id": shelf["menu"], "cron_expression": often})
    refusal = fields.TIMER_UNREADABLE if len(often.split()) != 5 else fields.TIMER_TOO_OFTEN
    assert out == {"success": False, "error": refusal.format(minutes=fields.KEY_TIMER_MIN_INTERVAL_MINUTES,
                                                              cron=often)}
    assert playbook_row(shelf["new_session"], shelf["menu"])["schedule_config"] is None
    assert shelf["scheduler"].registered == []


@pytest.mark.parametrize("cron, said", ((["0", "9", "*", "*", "*"], fields.TIMER_UNREADABLE),
                                        ("61 9 * * *", fields.TIMER_UNREADABLE)), ids=["a-list", "minute-61"])
def test_a_cron_the_scheduler_cannot_read_sets_no_timer(shelf, cron, said):
    out = _on_the_keys_turn(shelf, "schedule_playbook", {"playbook_id": shelf["menu"], "cron_expression": cron})
    assert out == {"success": False, "error": said.format(cron=str(cron)[:fields.SAID_CHARS])}
    assert playbook_row(shelf["new_session"], shelf["menu"])["schedule_config"] is None
    assert shelf["scheduler"].registered == []


def test_the_bound_on_a_keys_timer_lets_an_hourly_and_a_monthly_one_through():
    from datetime import datetime, timezone

    start = datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc)
    for cron in ("0 * * * *", "0 9 * * 1-5", "30 6 last * *"):
        assert fields.timer_too_often(cron, now=start) is None, cron
    assert fields.timer_too_often(None) is None and fields.timer_too_often("") is None


def test_a_keys_timer_never_turns_the_owners_check_off(shelf):
    said = fields.NOT_A_KEYS.format(field=fields.WAIT_FOR_ME, why=fields.WHY_NOT[fields.WAIT_FOR_ME])
    out = _on_the_keys_turn(shelf, "schedule_playbook", {"playbook_id": shelf["menu"], "cron_expression": CRON,
                                                         "wait_for_me": False})
    assert out == {"success": False, "error": said}
    assert playbook_row(shelf["new_session"], shelf["menu"])["schedule_config"] is None


@pytest.mark.parametrize("which", ("elsewhere", "house"))
def test_a_key_times_no_playbook_it_may_not_change(shelf, which):
    out = _on_the_keys_turn(shelf, "schedule_playbook", {"playbook_id": shelf[which], "cron_expression": CRON})
    assert out == {"success": False, "error": NOT_FOUND.format(said=f"#{shelf[which]}")}
    assert playbook_row(shelf["new_session"], shelf[which])["schedule_config"] is None
    assert shelf["scheduler"].registered == []


def test_off_a_keys_turn_a_timer_names_no_key(shelf):
    from modules.tools.discovery import handlers_playbooks

    s = shelf["new_session"]()
    try:
        out = asyncio.run(handlers_playbooks.schedule_playbook(s, UUID(shelf["ws"]), {
            "playbook_id": shelf["menu"], "cron_expression": "*/5 * * * *", "timezone": "Europe/Lisbon"}))
        assert out["success"] is True, out
        assert key_writes.SET_BY not in out["schedule_config"]
    finally:
        s.rollback()
        s.close()


def test_the_person_asked_about_a_keys_delete_is_never_shown_a_playbook_the_key_may_not_change(shelf):
    """The confirmation card's lookup (``subject_targets``): on a key's turn a system Playbook names nothing,
    so nothing is asked about it; the key's own Playbook is named; off the key's turn it is as before."""
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.execution.subject_targets import resolve_targets

    ws, action = UUID(shelf["ws"]), "platform_delete_playbook"
    s = shelf["new_session"]()
    try:
        with turn_surface(SERVER_KEY, WRITE, key=KEY):
            found, missing = resolve_targets(s, ws, {"playbook_id": shelf["house"]}, action)
            mine, _ = resolve_targets(s, ws, {"playbook_id": shelf["menu"]}, action)
        owners, _ = resolve_targets(s, ws, {"playbook_id": shelf["house"]}, action)
    finally:
        s.close()
    assert found == [] and [target.ident for target in missing] == [shelf["house"]]
    assert [target.name for target in mine] == ["Weekly menu"] and [t.name for t in owners] == ["House menu"]


@pytest.mark.parametrize("which", ("house", "elsewhere"))
def test_a_timer_on_an_id_in_another_form_is_refused_and_nobody_is_asked(keyed, which):
    """The name is the key's own Playbook's; the id, read as the scheduler's lookup would read it, is not."""
    for said in misspelled_ids(keyed[which]):
        params = {"playbook_id": said, "playbook_name": THE_KEYS_OWN, "cron_expression": CRON}
        assert _over_the_route(keyed, "platform_schedule_playbook", params) == (
            True, NOT_FOUND.format(said=f"#{said}")), said
        out = _on_the_keys_turn(keyed, "schedule_playbook", params)  # and after a yes, had one been given
        assert out == {"success": False, "error": NOT_FOUND.format(said=f"#{said}")}, said
    assert _grants(keyed) == 0 and keyed["scheduler"].registered == []
    for name in (which, "menu"):
        assert playbook_row(keyed["new_session"], keyed[name])["schedule_config"] is None


@pytest.mark.parametrize("which", ("house", "elsewhere"))
def test_a_delete_of_an_id_in_another_form_is_refused_and_nobody_is_asked(keyed, which):
    before = {name: playbook_row(keyed["new_session"], keyed[name]) for name in (which, "menu")}
    for said in misspelled_ids(keyed[which]):
        params = {"playbook_id": said, "playbook_name": THE_KEYS_OWN}
        said_back = key_writes.NO_PLAYBOOK_NUMBERED.format(said=said)
        assert _over_the_route(keyed, "platform_delete_playbook", params) == (True, said_back), said
        assert _on_the_keys_turn(keyed, "delete_playbook", params) == {"success": False, "error": said_back}, said
    assert _grants(keyed) == 0
    assert {name: playbook_row(keyed["new_session"], keyed[name]) for name in (which, "menu")} == before


def test_a_timer_by_name_alone_goes_on_the_playbook_the_name_finds_and_the_handler_is_given_its_id(shelf):
    out = _on_the_keys_turn(shelf, "schedule_playbook", {"playbook_name": THE_KEYS_OWN, "cron_expression": CRON,
                                                         "timezone": "Europe/Lisbon"})
    assert out["success"] is True and out["playbook_id"] == shelf["menu"], out
    assert shelf["scheduler"].registered == [(shelf["menu"], False, False)]
    assert _on_the_keys_turn(shelf, "schedule_playbook", {"playbook_name": "House menu", "cron_expression": CRON}) == {
        "success": False, "error": NOT_FOUND.format(said="called 'House menu'")}
    assert playbook_row(shelf["new_session"], shelf["house"])["schedule_config"] is None


class _Refusing(_Scheduler):
    """A scheduler that refuses the timer, with words a key is not to read."""

    def schedule_playbook(self, playbook):
        raise RuntimeError("scheduler store at 10.0.0.9 refused the job")


def test_a_key_reads_a_fixed_sentence_when_the_scheduler_refuses_its_timer(shelf, monkeypatch):
    monkeypatch.setattr("services.playbook_scheduler.get_playbook_scheduler", _Refusing)
    params = {"playbook_id": shelf["menu"], "cron_expression": CRON, "timezone": "Europe/Lisbon"}
    out = _on_the_keys_turn(shelf, "schedule_playbook", params)
    assert out["success"] is False and out["error"] == key_writes.TIMER_NOT_SET and "10.0.0.9" not in str(out)
    from modules.tools.discovery import handlers_playbooks

    s = shelf["new_session"]()
    try:  # off a key's turn the answer is as it was
        theirs = asyncio.run(handlers_playbooks.schedule_playbook(s, UUID(shelf["ws"]), params))
    finally:
        s.rollback()
        s.close()
    assert theirs["success"] is False and theirs["error"].startswith(key_writes.SCHEDULING_FAILED)
    assert "10.0.0.9" in theirs["error"]


def _cleanup_refuses(playbook_id, db):
    raise RuntimeError("trigger store at 10.0.0.9 refused")


def test_a_key_reads_a_fixed_sentence_when_its_deletes_trigger_cleanup_fails(shelf, monkeypatch):
    monkeypatch.setattr("api.workflow_recipes._cleanup_trigger_subscriptions", _cleanup_refuses)
    out = _on_the_keys_turn(shelf, "delete_playbook", {"playbook_id": shelf["menu"]})
    assert out["success"] is True and TRIGGERS_NOT_OFF in out["cleanup"], out
    assert "10.0.0.9" not in str(out) and playbook_row(shelf["new_session"], shelf["menu"]) is None


def test_off_a_keys_turn_a_deletes_trigger_cleanup_note_is_the_same_fixed_sentence(shelf, monkeypatch):
    """The note is the delete's own fixed sentence for every caller (``playbook_delete_cleanup``)."""
    from modules.tools.discovery import handlers_playbooks

    monkeypatch.setattr("api.workflow_recipes._cleanup_trigger_subscriptions", _cleanup_refuses)
    s = shelf["new_session"]()
    try:
        out = asyncio.run(handlers_playbooks.delete_playbook(s, UUID(shelf["ws"]), {"playbook_id": shelf["menu"]}))
    finally:
        s.rollback()
        s.close()
    assert out["success"] is True and TRIGGERS_NOT_OFF in out["cleanup"]
    assert "10.0.0.9" not in str(out)
