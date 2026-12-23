"""PRD-300 §5.9 (since 23 Dec 2026): words a run takes from elsewhere count as asking for the work.

* When a run's prompt is built, who wrote exactly the lessons it folds in is recorded on the work's server-managed
  state (``services.lesson_record``): a ticket's claim on the ticket (replaced), a Playbook step on its run, a Mission
  step on its run (both added to). A note's writer is its ``by``; a card's own marks count too.
* The gate reads that record: each person must be an owner or admin, each key one that saves, and work with no
  record waits for a person. A Playbook's ticket is its run's as well: the run is parsed from the ticket, its editors
  and starter are asked, and its record is read; one whose run is not named is nobody's.
* No caller sets the record: creating a ticket, a PATCH and a Mission's config all drop it.
* A Mission's step cards count too: a person who sent a step back or re-briefed it must be a manager as well.

No database, model or network.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest

from api import board_task_patch
from modules.tools.discovery import dashboard_run_asker as asker
from services import key_work_marks as marks
from services import lesson_record as record
from services import ticket_redo

WS = uuid.uuid4()
RUN = uuid.uuid4()
MANAGERS = {"1", "2"}
OWNER, EDITOR = "1", "3"
AT = "2026-12-23T09:00:00+00:00"


@pytest.fixture
def asks(monkeypatch):
    """Says the work each mark names was a manager's to ask for, leaving the record to be read."""
    monkeypatch.setattr(asker, "_ASKERS", tuple((key, lambda db, ws, row_id: True, read)
                                                for key, _ask, read in asker._ASKERS))


@pytest.fixture
def managers(monkeypatch):
    monkeypatch.setattr(asker, "a_manager", lambda db, ws, name: str(name) in MANAGERS)
    monkeypatch.setattr(asker, "a_key_that_saves", lambda db, ws, principal: principal == "sdk:saves")


# ── who wrote exactly the notes given ───────────────────────────────────────

def _row(corrections=(), people=(), at=AT):
    planning = {"owner_corrections": [{"note": note, "by": by, "at": at} for note, by in corrections]}
    planning.update({marks.WORDED_BY_PEOPLE: list(people)} if people else {})
    return NS(planning_data=planning, runtime_ref={}, title="t", description="d")


class _Query:
    def __init__(self, rows):
        self.rows = rows

    def filter(self, *_):
        return self

    def order_by(self, *_):
        return self

    def limit(self, *_):
        return self

    def all(self):
        return self.rows


def test_the_writers_are_those_of_the_notes_given_and_of_no_note_left_out():
    rows = [_row([("Always add the totals", "user:" + EDITOR)], people=[OWNER]),
            _row([("Never sign as the owner", "telegram:9")], at="2026-12-22T09:00:00+00:00"),
            _row([("Left out by besides", "user:sdk:k")])]

    given = ticket_redo._newest_lessons(_Query(rows), None, 1, besides=["Left out by besides"])

    assert given.notes == ("Always add the totals",)
    assert given.writers == {EDITOR, OWNER}


def test_every_copy_of_a_note_given_names_its_writer():
    rows = [_row([("Always add the totals", "user:" + EDITOR)]), _row([("always  add the TOTALS", "user:sdk:k")])]

    given = ticket_redo._newest_lessons(_Query(rows), None, 5)

    assert len(given.notes) == 1 and given.writers == {EDITOR, "sdk:k"}


def test_a_claim_records_who_wrote_its_lessons_on_the_ticket_replacing_the_last(monkeypatch):
    monkeypatch.setattr(ticket_redo, "lessons_block_given", lambda *a, **k: ("## lessons", frozenset({EDITOR})))
    task = NS(id=9, workspace_id=WS, assigned_agent_id=4, source_type="manual", source_id=None, title="T",
              description="D", raw_prompt=None, planning_data={record.LESSON_WRITERS: ["5"], "other": 1})

    assert ticket_redo.standing_corrections(task) == "## lessons"
    assert task.planning_data == {record.LESSON_WRITERS: [EDITOR], "other": 1}


def test_a_claim_given_no_lessons_still_records_nobody():
    task = NS(id=9, workspace_id=WS, assigned_agent_id=None, source_type="manual", source_id=None, title="T",
              description="D", raw_prompt=None, planning_data=None)

    ticket_redo.standing_corrections(task)

    assert record.recorded_writers(task.planning_data) == frozenset()


def test_a_step_adds_to_its_runs_record():
    first = record.with_writers({"step_overrides": []}, ["3"], added=True)

    assert record.with_writers(first, ["sdk:k"], added=True) == {"step_overrides": [], "lesson_writers": ["3", "sdk:k"]}
    assert record.recorded_writers({}) is None and record.recorded_writers({"lesson_writers": "x"}) is None


def test_a_playbook_step_records_its_lessons_writers_on_its_run(monkeypatch):
    from services import step_lessons

    monkeypatch.setattr(ticket_redo, "playbook_lessons_given",
                        lambda *a, **k: ticket_redo.Given(("A playbook note",), frozenset({EDITOR})))
    monkeypatch.setattr(ticket_redo, "lessons_block_given", lambda *a, **k: ("## lessons", frozenset({"sdk:k"})))
    monkeypatch.setattr(step_lessons, "_card_of", lambda db, run: None)
    run, db = NS(execution_id="exec-1", recipe_id=5, execution_metadata={}), MagicMock()

    step_lessons._standing_notes(db, WS, 4, run, in_a_session=False)

    assert record.recorded_writers(run.execution_metadata) == {EDITOR, "sdk:k"}
    db.commit.assert_called_once()


def test_a_mission_step_records_its_lessons_writers_on_its_run(monkeypatch):
    from services import step_lessons

    run, db = NS(workspace_id=WS, config={"plan": 1}), MagicMock()
    db.get.return_value = run
    db.query.return_value.filter.return_value.first.return_value = None   # the step has no card of its own
    monkeypatch.setattr(step_lessons, "_session_of", lambda task: db)
    monkeypatch.setattr(ticket_redo, "lessons_block_given", lambda *a, **k: ("## lessons", frozenset({EDITOR})))

    told = step_lessons._mission_step_lessons(NS(id=uuid.uuid4(), run_id=RUN, assigned_agent_id=4, title="T"))

    assert told == "## lessons" and run.config == {"plan": 1, record.LESSON_WRITERS: [EDITOR]}


# ── no caller sets it ───────────────────────────────────────────────────────

def test_a_patch_never_sets_the_record_and_keeps_the_servers():
    forged = {record.LESSON_WRITERS: [], "colour": "blue"}

    assert board_task_patch._merge_preserved_planning_data({}, forged) == {"colour": "blue"}
    kept = board_task_patch._merge_preserved_planning_data({record.LESSON_WRITERS: [EDITOR]}, forged)
    assert kept == {"colour": "blue", record.LESSON_WRITERS: [EDITOR]}


def test_a_new_ticket_and_a_missions_config_never_carry_a_callers_record():
    from api.board_task_create import _planning_data
    from modules.tools.discovery.board_task_filing import planning_data_of
    from services.chat_messenger import strip_caller_narration_origin

    forged = {record.LESSON_WRITERS: [], "keep": 1}

    assert _planning_data({"planning_data": forged}) == {"keep": 1}
    assert planning_data_of({"planning_data": forged}) == {"keep": 1}
    assert strip_caller_narration_origin(forged) == {"keep": 1}


# ── the gate reads the record ───────────────────────────────────────────────

def _ticket_db(planning, source_type="manual", source_id=None, run_metadata=None):
    db = MagicMock()

    def query(*columns):
        found = MagicMock()
        name = getattr(columns[0], "key", "")
        if name == "planning_data":
            found.filter.return_value.first.return_value = NS(planning_data=planning, source_type=source_type,
                                                              source_id=source_id)
        else:
            found.filter.return_value.first.return_value = None if run_metadata is None else (run_metadata,)
        return found

    db.query.side_effect = query
    return db


@pytest.mark.parametrize("planning, asked", [
    ({record.LESSON_WRITERS: []}, True), ({record.LESSON_WRITERS: [OWNER, "sdk:saves"]}, True),
    ({record.LESSON_WRITERS: [EDITOR]}, False), ({record.LESSON_WRITERS: [marks.UNKNOWN_PERSON]}, False),
    ({record.LESSON_WRITERS: ["sdk:other"]}, False), ({}, False),
])
def test_an_agents_save_on_a_managers_ticket_reads_who_wrote_its_lessons(managers, asks, planning, asked):
    assert asker.asked_by_a_manager(_ticket_db(planning), WS, {"board_task_id": 9}) is asked


@pytest.mark.parametrize("run_metadata, asked", [
    ({record.LESSON_WRITERS: [OWNER]}, True), ({record.LESSON_WRITERS: [EDITOR]}, False), ({}, False), (None, False),
])
def test_a_playbooks_ticket_reads_its_runs_record_too(managers, asks, run_metadata, asked):
    db = _ticket_db({record.LESSON_WRITERS: []}, "recipe", "recipe:exec-1:2", run_metadata)

    assert asker.asked_by_a_manager(db, WS, {"session_task_id": 9}) is asked


@pytest.mark.parametrize("source_id, run", [
    ("exec-1", "exec-1"), ("recipe:exec-1:2", "exec-1"), ("recipe:exec-1", ""), ("", ""), (None, ""),
])
def test_a_playbooks_ticket_names_its_run(source_id, run):
    assert asker.playbook_run_of(NS(source_type="recipe", source_id=source_id)) == run
    assert asker.playbook_run_of(NS(source_type="manual", source_id=source_id)) is None


@pytest.mark.parametrize("run_asked, its_run, asked", [(True, "exec-1", True), (False, "exec-1", False),
                                                      (True, "", False)])
def test_a_playbooks_ticket_is_its_runs_to_ask_for(managers, monkeypatch, run_asked, its_run, asked):
    monkeypatch.setattr(asker, "_playbook_run", lambda db, ws, run: run_asked and run == "exec-1")
    ticket = NS(id=9, created_by_type="user", created_by_id=OWNER, planning_data={}, orchestration_run_id=None,
                source_type="recipe", source_id=its_run)
    db = MagicMock()
    db.query.return_value.filter.return_value.first.return_value = ticket

    assert asker._ticket(db, WS, 9) is asked


def test_a_playbook_run_and_a_mission_read_their_own_record(managers, asks, monkeypatch):
    monkeypatch.setattr(asker, "_mission", lambda db, ws, run: True)
    with_record, without = MagicMock(), MagicMock()
    with_record.query.return_value.filter.return_value.first.return_value = ({record.LESSON_WRITERS: [OWNER]},)
    without.query.return_value.filter.return_value.first.return_value = ({},)
    on_a_mission = {"field_context": {"run_id": str(RUN)}}

    assert asker.asked_by_a_manager(with_record, WS, {"playbook_execution_id": "exec-1"}) is True
    assert asker.asked_by_a_manager(without, WS, {"playbook_execution_id": "exec-1"}) is False
    assert asker.asked_by_a_manager(with_record, WS, on_a_mission) is True
    assert asker.asked_by_a_manager(without, WS, on_a_mission) is False


# ── a Mission's step cards ──────────────────────────────────────────────────

def _mission_db(cards):
    db = MagicMock()

    def query(*columns):
        found = MagicMock()
        if len(columns) == 2:   # the run: who it was made for, and its plan
            found.filter.return_value.first.return_value = ("user_a", {})
        else:                   # its step cards
            found.filter.return_value.all.return_value = cards
        return found

    db.query.side_effect = query
    return db


def _step(people=(), keys=()):
    planning = {marks.WORDED_BY_PEOPLE: list(people), marks.WORDED_BY_KEYS: list(keys)}
    return NS(planning_data=planning, created_by_type="agent", created_by_id="4")


@pytest.mark.parametrize("cards, asked", [
    ([], True), ([_step(people=[OWNER])], True), ([_step(keys=["sdk:saves"])], True),
    ([_step(), _step(people=[EDITOR])], False), ([_step(keys=["sdk:other"])], False),
])
def test_a_mission_whose_step_an_editor_sent_back_is_not_a_managers_asking(managers, monkeypatch, cards, asked):
    monkeypatch.setattr(asker, "a_manager", lambda db, ws, name: str(name) in MANAGERS | {"user_a"})

    assert asker._mission(_mission_db(cards), WS, str(RUN)) is asked
