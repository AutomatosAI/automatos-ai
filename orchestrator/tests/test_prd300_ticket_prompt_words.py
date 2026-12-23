"""PRD-300 §5.9 (since 23 Dec 2026): every ticket field a run reads into its agent's prompt counts as wording it.

* The ticket fields and ``planning_data`` keys the two claim paths read into the prompt
  (``cli_host_service._ticket_prompt`` and ``board_dispatcher._claim_and_sweep``) are named in
  ``key_work_marks.TICKET_PROMPT_FIELDS`` and ``TICKET_PROMPT_PLANNING_KEYS``; a test here reads what the prompt
  builder actually reads and fails when a new input is not in those lists.
* The board's PATCH names the person who sets any of them: a review note, a result (which a send-back keeps as the
  draft its redo starts from), or a change to one of those planning keys. A change to another planning key does not.
* A send-back's note, a re-brief and an answer to the ticket's question name who is behind them too: a person, a
  server key, or, for an agent's own tool or another channel's sender, a person the server cannot name.
* A Playbook's run reads its name, inputs and steps; any edit of a step counts, so every field of a step does.

No database, model or network.
"""
from __future__ import annotations

import inspect
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest

from api import board_task_patch
from modules.tools.discovery import dashboard_run_asker as asker
from services import key_work_marks as marks
from services import ticket_redo

WS = uuid.uuid4()
MANAGERS = {"1", "2"}
EDITOR = "3"
AT = "2026-12-23T09:00:00+00:00"

# What a claim reads off the ticket that is not words a person can give it.
NOT_WORDS = {
    "id", "workspace_id", "assigned_agent_id", "source_type", "source_id",   # which ticket, whose, what kind
    "runtime_ref",       # a session's own asks and plans: no edit of the ticket sets it
    "planning_data",     # its keys are checked on their own
    "review_mode", "attachment_ids",  # how the run is reviewed, and the files it is given
}


class _ReadKeys(dict):
    """A ``planning_data`` that remembers the keys read from it."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.read = set()

    def get(self, key, default=None):
        self.read.add(key)
        return super().get(key, default)

    def __getitem__(self, key):
        self.read.add(key)
        return super().__getitem__(key)

    def __contains__(self, key):
        self.read.add(key)
        return super().__contains__(key)


class _ReadTicket:
    """A ticket that remembers the fields read from it."""

    def __init__(self, **fields):
        object.__setattr__(self, "read", set())
        for name, value in fields.items():
            object.__setattr__(self, name, value)

    def __getattribute__(self, name):
        if not name.startswith("_") and name != "read":
            object.__getattribute__(self, "read").add(name)
        return object.__getattribute__(self, name)


def _a_ticket_sent_back():
    planning = _ReadKeys({
        "human_qa": [{"q": "Which month?", "a": "November"}],
        "owner_corrections": [{"note": "Add the totals", "by": "user:1", "at": AT}],
        "previous_briefs": [],
        "previous_runs": [{"why": ticket_redo.SENT_BACK, "result": "The draft", "at": AT}],
    })
    return _ReadTicket(id=9, workspace_id=WS, assigned_agent_id=4, source_type="manual", source_id=None,
                       title="Sales", description="The month's sales", raw_prompt="The month's sales",
                       review_feedback="Add the totals", runtime_ref={}, planning_data=planning)


@pytest.fixture
def managers(monkeypatch):
    monkeypatch.setattr(asker, "a_manager", lambda db, ws, name: str(name) in MANAGERS)


# ── what the prompt reads ───────────────────────────────────────────────────

def test_every_ticket_field_a_sessions_prompt_reads_counts_as_wording_it(monkeypatch):
    from services import brand_hooks, cli_host_service

    monkeypatch.setattr(ticket_redo, "lessons_block_given", lambda *a, **k: (None, frozenset()))  # other tickets'
    monkeypatch.setattr(brand_hooks, "card_prompt_with_brand_rules", lambda prompt, task: prompt)  # the workspace's
    task = _a_ticket_sent_back()
    planning = task.planning_data   # the claim then writes its record of the lessons' writers (lesson_record)

    prompt = cli_host_service._ticket_prompt(task)

    assert "Add the totals" in prompt and "November" in prompt and "The draft" in prompt
    assert task.read - NOT_WORDS <= set(marks.TICKET_PROMPT_FIELDS)
    assert planning.read <= set(marks.TICKET_PROMPT_PLANNING_KEYS)


def test_every_ticket_field_the_dispatchers_prompt_reads_counts_as_wording_it():
    from services import board_dispatcher

    source = inspect.getsource(board_dispatcher._claim_and_sweep)
    read = set(re.findall(r"\bt\.([a-z_]+)", source)) | set(re.findall(r'getattr\(t, "([a-z_]+)"', source))

    assert {"raw_prompt", "description", "title"} <= read
    assert read - NOT_WORDS <= set(marks.TICKET_PROMPT_FIELDS)


def test_nothing_a_person_can_patch_reaches_the_prompt_unnamed():
    patchable = {*board_task_patch.FIELDS_AS_SENT, "title", "review_feedback", "note"}

    assert patchable & NOT_WORDS == {"planning_data", "review_mode"}
    assert patchable & {*marks.TICKET_PROMPT_FIELDS, *marks.TICKET_KEPT_FOR_A_REDO} <= set(marks.TICKET_WORDS)


# ── the board's PATCH ───────────────────────────────────────────────────────

def _plain_ticket(planning=None):
    return NS(runtime_ref=None, review_feedback=None, planning_data=planning, title="T", result=None, priority="low")


@pytest.mark.parametrize("body", [
    {"review_feedback": "Use last year's figures"},
    {"result": "A result written by hand"},
    {"planning_data": {"human_qa": [{"q": "Which?", "a": "Mine"}]}},
    {"planning_data": {"owner_corrections": [{"note": "Say it differently", "at": AT}]}},
    {"planning_data": {"previous_briefs": [{"description": "Old words", "at": AT}]}},
])
def test_a_patch_of_what_the_prompt_reads_names_the_person(body):
    task = _plain_ticket()

    board_task_patch.patch_fields(task, body, ctx=None)

    assert marks.people_behind_ticket(task) == {marks.UNKNOWN_PERSON}


@pytest.mark.parametrize("body", [
    {"review_feedback": None},
    {"priority": "high"},
    {"planning_data": {"human_qa": [{"q": "Which?", "a": "Mine"}], "colour": "blue"}},  # human_qa as it was
])
def test_a_patch_that_leaves_the_prompt_as_it_was_names_nobody(body):
    task = _plain_ticket({"human_qa": [{"q": "Which?", "a": "Mine"}]})

    board_task_patch.patch_fields(task, body, ctx=None)

    assert marks.people_behind_ticket(task) == frozenset()


def test_a_patch_that_takes_an_answer_away_changes_what_the_prompt_reads():
    task = _plain_ticket({"human_qa": [{"q": "Which?", "a": "Mine"}]})

    board_task_patch.patch_fields(task, {"planning_data": {"colour": "blue"}}, ctx=None)

    assert marks.people_behind_ticket(task) == {marks.UNKNOWN_PERSON}


def test_a_send_back_from_the_chat_words_the_ticket_and_a_false_one_does_not():
    assert marks.words_the_ticket({"send_back": True})
    assert not marks.words_the_ticket({"send_back": False, "priority": "high"})


def test_a_change_to_a_planning_key_the_prompt_reads_counts():
    assert marks.prompt_planning_changed({}, {"human_qa": [{"a": "x"}]})
    assert marks.prompt_planning_changed({"owner_corrections": [1]}, {})
    assert not marks.prompt_planning_changed({"colour": 1}, {"colour": 2})
    assert not marks.prompt_planning_changed(None, None)


# ── a send-back, a re-brief and an answer ───────────────────────────────────

def test_a_send_back_and_a_rebrief_name_the_person_and_an_agents_tool_names_nobody_known():
    corrected = ticket_redo.with_correction({"other": 1}, "Add the totals", by="user:" + EDITOR, at=AT)
    rebriefed = ticket_redo.with_new_brief({}, "Old words", by="user:" + EDITOR, at=AT)
    by_a_tool = ticket_redo.with_correction({}, "Add the totals", by="platform_tool", at=AT)

    assert marks.people_behind_ticket(NS(planning_data=corrected)) == {EDITOR}
    assert corrected["other"] == 1 and corrected["owner_corrections"][-1]["note"] == "Add the totals"
    assert marks.people_behind_ticket(NS(planning_data=rebriefed)) == {EDITOR}
    assert marks.people_behind_ticket(NS(planning_data=by_a_tool)) == {marks.UNKNOWN_PERSON}


def test_a_send_back_by_a_server_key_names_the_key_and_no_person():
    corrected = ticket_redo.with_correction({}, "Add the totals", by="user:sdk:key-1", at=AT)
    ticket = NS(planning_data=corrected, created_by_type="user", created_by_id="1")

    assert marks.keys_behind_ticket(ticket) == {"sdk:key-1"}
    assert marks.people_behind_ticket(ticket) == frozenset()


@pytest.mark.parametrize("actor, named", [
    ("user:" + EDITOR, EDITOR), ("user:sdk:key-1", "sdk:key-1"), ("sdk:key-1", "sdk:key-1"),
    ("telegram:123", marks.UNKNOWN_PERSON), ("platform_tool", marks.UNKNOWN_PERSON), (None, marks.UNKNOWN_PERSON),
    ("user:", marks.UNKNOWN_PERSON),
])
def test_whom_an_actor_names(actor, named):
    assert marks.actors_name(actor) == named


def test_a_send_back_by_a_person_the_server_could_not_name_is_no_managers():
    corrected = ticket_redo.with_correction({}, "Add the totals", by="user:unknown", at=AT)

    assert marks.people_behind_ticket(NS(planning_data=corrected)) == {"unknown"}


def test_an_answer_to_the_tickets_question_names_who_answered():
    before = {"human_qa": [{"q": "Which?", "a": "Mine"}], "other": 1}

    after = marks.with_owners_answer(before, {"q": "When?", "a": "Now", "answered_by": "user:" + EDITOR, "at": AT})

    assert [entry["a"] for entry in after["human_qa"]] == ["Mine", "Now"] and after["other"] == 1
    assert before["human_qa"] == [{"q": "Which?", "a": "Mine"}]
    assert marks.people_behind_ticket(NS(planning_data=after)) == {EDITOR}


def test_an_answer_from_another_channels_sender_names_nobody_known():
    after = marks.with_owners_answer({}, {"q": "When?", "a": "Now", "answered_by": "telegram:123", "at": AT})

    assert after["human_qa"][-1]["a"] == "Now"
    assert marks.people_behind_ticket(NS(planning_data=after)) == {marks.UNKNOWN_PERSON}


def test_answering_a_tickets_question_keeps_the_answer_and_who_gave_it():
    from api import approval_grants
    from core.models.approval_grants import SUBJECT_BOARD_TASK

    task = NS(planning_data={"other": 1})
    db = MagicMock()
    db.query.return_value.get.return_value = task
    grant = NS(question_md="When?", answered_by="user:" + EDITOR, subject_type=SUBJECT_BOARD_TASK, subject_id="9")

    approval_grants._record_answer_on_subject(db, grant, "Now", datetime.now(timezone.utc))

    assert task.planning_data["human_qa"][-1]["a"] == "Now" and task.planning_data["other"] == 1
    assert marks.people_behind_ticket(task) == {EDITOR}


def test_an_owners_ticket_an_editor_sent_back_is_not_a_managers_asking(managers):
    planning = ticket_redo.with_correction({}, "Add the totals", by="user:" + EDITOR, at=AT)
    task = NS(id=9, created_by_type="user", created_by_id="1", planning_data=planning, orchestration_run_id=None)
    db = MagicMock()
    db.query.return_value.filter.return_value.first.return_value = task

    assert asker._ticket(db, WS, 9) is False


# ── a Playbook's steps ──────────────────────────────────────────────────────

def test_every_playbook_field_its_run_reads_into_a_prompt_counts_as_wording_it():
    source = (Path(__file__).resolve().parents[1] / "api" / "recipe_executor.py").read_text(encoding="utf-8")
    read = set(re.findall(r"\brecipe\.([a-z_]+)", source)) | set(re.findall(r'getattr\(recipe, "([a-z_]+)"', source))
    not_words = {"id", "execution_config", "default_max_iterations"}  # which Playbook, its timeouts and limits

    assert {"name", "steps", "inputs"} <= read
    assert read - not_words <= set(marks.PLAYBOOK_WORDS)


@pytest.mark.parametrize("field", ["prompt_template", "agent_id", "output_key", "type", "pre_exec", "max_retries"])
def test_an_edit_of_any_field_of_a_step_is_an_edit_of_the_steps(field):
    playbook = NS(changelog=[])

    marks.playbook_edited_by(playbook, [], {"steps": [{field: "changed"}]}, EDITOR)

    assert marks.people_behind_playbook(playbook) == {EDITOR}
