"""PRD-300 §5.9 (since 23 Dec 2026): the people who worded an agent's work ask for it too.

* A person who gives a ticket new words (its title, description or a note: the board's PATCH, or an edit in a
  person's chat) is kept on the ticket (``planning_data.worded_by_people``), and one who changes a Playbook's words or
  steps (its routes, or a person's chat) in its ``changelog``; the server's entries survive a person's edit of those
  fields, and a person the server could not name is kept as one who is no manager.
* An agent on that work saves a dashboard with no card only when every one of them is an owner or admin now, as the
  keys that worded it must hold ``dashboards:write`` (``dashboard_run_asker``).

No database, model or network.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest

from api import board_task_patch
from modules.tools.discovery import dashboard_run_asker as asker
from modules.tools.discovery import key_ticket_changes, playbook_key_writes
from services import key_work_marks as marks

WS = uuid.uuid4()
MANAGERS = {"1", "2"}
OWNER, ADMIN, EDITOR = "1", "2", "3"


@pytest.fixture
def managers(monkeypatch):
    monkeypatch.setattr(asker, "a_manager", lambda db, ws, name: str(name) in MANAGERS)


def _db_with(rows):
    """A session whose ``query(Model)...first()`` answers ``rows[Model.__name__]``."""
    db = MagicMock()

    def query(model, *_more):
        found = MagicMock()
        found.filter.return_value.first.return_value = rows.get(getattr(model, "__name__", ""))
        return found

    db.query.side_effect = query
    return db


def _ticket(worded_by=None):
    planning = {} if worded_by is None else {marks.WORDED_BY_PEOPLE: list(worded_by)}
    return NS(id=9, created_by_type="user", created_by_id=OWNER, planning_data=planning, orchestration_run_id=None)


# ── what is kept ────────────────────────────────────────────────────────────

def test_a_person_who_words_a_ticket_is_kept_once_and_the_server_cannot_name_is_no_manager():
    task = NS(planning_data={"other": 1})

    marks.mark_ticket_worded_by(task, EDITOR)
    marks.mark_ticket_worded_by(task, EDITOR)
    marks.mark_ticket_worded_by(task, None)

    assert task.planning_data == {"other": 1, marks.WORDED_BY_PEOPLE: sorted([EDITOR, marks.UNKNOWN_PERSON])}
    assert marks.people_behind_ticket(task) == {EDITOR, marks.UNKNOWN_PERSON}


def test_past_the_most_named_another_person_is_kept_as_unknown():
    task = NS(planning_data={marks.WORDED_BY_PEOPLE: [str(n) for n in range(100, 100 + marks.MOST_NAMED)]})

    marks.mark_ticket_worded_by(task, EDITOR)

    assert marks.UNKNOWN_PERSON in marks.people_behind_ticket(task)


def test_the_people_who_worded_a_ticket_survive_a_patch_of_its_planning_data():
    kept = board_task_patch._merge_preserved_planning_data({marks.WORDED_BY_PEOPLE: [EDITOR]}, {})

    assert kept == {marks.WORDED_BY_PEOPLE: [EDITOR]}


def test_a_patch_that_words_a_ticket_with_no_session_names_an_unknown_person():
    task = NS(runtime_ref=None, review_feedback=None, planning_data=None, title="T")

    board_task_patch.patch_fields(task, {"description": "New words"}, ctx=NS(auth_type="clerk", user=NS(id="u")))

    assert marks.people_behind_ticket(task) == {marks.UNKNOWN_PERSON}


def test_a_patch_with_no_new_words_names_nobody():
    task = NS(runtime_ref=None, review_feedback=None, planning_data=None, title="T", priority="low")

    board_task_patch.patch_fields(task, {"priority": "high"}, ctx=None)

    assert marks.people_behind_ticket(task) == frozenset()


def test_a_playbooks_changelog_keeps_the_servers_entries_whatever_an_edit_sends():
    before = [{"by": "sdk:key-1", "change": "platform_update_playbook"}, {"by": "person:3", "change": "edited"},
              {"by": "someone", "change": "notes"}]
    sent = [{"by": "person:1", "change": "edited"}, {"by": "me", "change": "mine"}]
    playbook = NS(changelog=sent)

    marks.playbook_edited_by(playbook, before, {"changelog": sent}, ADMIN)

    assert {"by": "sdk:key-1", "change": "platform_update_playbook"} in playbook.changelog
    assert {"by": "person:3", "change": "edited"} in playbook.changelog
    assert {"by": "person:1", "change": "edited"} not in playbook.changelog
    assert {"by": "me", "change": "mine"} in playbook.changelog
    assert marks.people_behind_playbook(playbook) == {EDITOR}


def test_an_edit_of_a_playbooks_steps_names_the_person():
    playbook = NS(changelog=[])

    marks.playbook_edited_by(playbook, [], {"steps": []}, EDITOR)
    marks.playbook_edited_by(NS(changelog=[]), [], {"tags": ["a"]}, ADMIN)

    assert marks.people_behind_playbook(playbook) == {EDITOR}


# ── who asked ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("worded_by, asked", [
    (None, True), ([OWNER, ADMIN], True), ([EDITOR], False), ([OWNER, marks.UNKNOWN_PERSON], False)])
def test_an_owners_ticket_an_editor_worded_is_not_a_managers_asking(managers, worded_by, asked):
    db = _db_with({"BoardTask": _ticket(worded_by)})

    assert asker._ticket(db, WS, 9) is asked


@pytest.mark.parametrize("changed_by, asked", [([], True), ([ADMIN], True), ([EDITOR], False)])
def test_an_owners_playbook_an_editor_changed_is_not_a_managers_asking(managers, changed_by, asked):
    playbook = NS(id=5, created_by=None, created_by_user_id=int(OWNER),
                  changelog=[{"by": marks.PERSON_PREFIX + name, "change": "edited"} for name in changed_by])
    run = NS(recipe_id=5, triggered_by="cron_scheduler", execution_metadata={})
    db = _db_with({"RecipeExecution": run, "WorkflowTemplate": playbook})

    assert asker._playbook_run(db, WS, "exec-1") is asked


# ── the chat's edits ────────────────────────────────────────────────────────

def test_a_persons_chat_edit_of_a_tickets_words_names_them():
    task = _ticket()
    db = _db_with({"BoardTask": task})
    out = {"success": True, "task_id": 9}

    said = key_ticket_changes._worded_by_the_person(db, WS, {"_user_id": EDITOR, "description": "x"}, out)

    assert said is out and marks.people_behind_ticket(task) == {EDITOR}
    db.commit.assert_called_once()


@pytest.mark.parametrize("params, out", [
    ({"description": "x"}, {"success": True, "task_id": 9}),                  # made for nobody
    ({"_user_id": EDITOR, "priority": "high"}, {"success": True, "task_id": 9}),  # no new words
    ({"_user_id": EDITOR, "description": "x"}, {"success": False}),          # the edit failed
])
def test_a_chat_edit_that_names_nobody_writes_nothing(params, out):
    task = _ticket()
    db = _db_with({"BoardTask": task})

    key_ticket_changes._worded_by_the_person(db, WS, params, out)

    assert marks.people_behind_ticket(task) == frozenset()
    db.commit.assert_not_called()


@pytest.mark.parametrize("action, params, named", [
    (playbook_key_writes.UPDATE, {"playbook_id": 5, "description": "x"}, True),
    (playbook_key_writes.UPDATE, {"playbook_id": 5, "tags": ["a"]}, False),
    (playbook_key_writes.ADD_STEP, {"playbook_id": 5, "prompt_template": "x"}, True),
    (playbook_key_writes.DELETE_STEP, {"playbook_id": 5, "step_index": 0}, True),
    (playbook_key_writes.SCHEDULE, {"playbook_id": 5}, False),
])
def test_a_persons_chat_change_of_a_playbooks_words_or_steps_names_them(action, params, named):
    playbook = NS(id=5, changelog=[])
    db = _db_with({"WorkflowTemplate": playbook})

    playbook_key_writes._changed_by_the_person(db, WS, action, {**params, "_driving_user_id": int(EDITOR)},
                                               {"success": True})

    assert marks.people_behind_playbook(playbook) == ({EDITOR} if named else frozenset())


def test_the_playbook_tools_are_told_who_the_call_is_made_for():
    from modules.tools.discovery.driver_aware_actions import DRIVER_AWARE_ACTIONS

    assert {playbook_key_writes.UPDATE, playbook_key_writes.ADD_STEP, playbook_key_writes.UPDATE_STEP,
            playbook_key_writes.DELETE_STEP} <= set(DRIVER_AWARE_ACTIONS)
