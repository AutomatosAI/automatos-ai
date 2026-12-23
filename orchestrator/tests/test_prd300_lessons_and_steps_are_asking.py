"""PRD-300 §5.9 (since 23 Dec 2026): words a run takes from elsewhere count as asking for the work.

* A run of an agent's work is given lessons from its other cards, and a Playbook's step the Playbook's standing notes
  from its last runs' cards. Whoever wrote one of those notes, and whoever worded a card that has one, must be an
  owner or admin (a key: one that saves) for the agent's save to go live with no card (``services.lesson_writers``).
* A Mission's step cards count too: a person who sent a step back or re-briefed it must be a manager as well.

No database, model or network.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest

from modules.tools.discovery import dashboard_run_asker as asker
from services import key_work_marks as marks
from services import lesson_writers as writers

WS = uuid.uuid4()
RUN = uuid.uuid4()
MANAGERS = {"1", "2"}
OWNER, EDITOR = "1", "3"
AT = "2026-12-23T09:00:00+00:00"


@pytest.fixture
def managers(monkeypatch):
    monkeypatch.setattr(asker, "a_manager", lambda db, ws, name: str(name) in MANAGERS)
    monkeypatch.setattr(asker, "a_key_that_saves", lambda db, ws, principal: principal == "sdk:saves")


def _card(corrections=(), notes=(), people=(), keys=()):
    planning = {"owner_corrections": [{"note": text, "by": by, "at": AT} for text, by in corrections]}
    planning.update({marks.WORDED_BY_PEOPLE: list(people)} if people else {})
    planning.update({marks.WORDED_BY_KEYS: list(keys)} if keys else {})
    return NS(planning_data=planning, runtime_ref={"session_notes": [{"note": text, "by": by} for text, by in notes]})


# ── who wrote a card's lessons ──────────────────────────────────────────────

def test_a_cards_lessons_name_their_writers_and_those_who_worded_the_card():
    card = _card(corrections=[("Add the totals", "user:" + EDITOR)], notes=[("Approved: always add totals", None)],
                 people=[OWNER], keys=["sdk:k"])

    assert writers.card_writers(card) == {EDITOR, marks.UNKNOWN_PERSON, OWNER, "sdk:k"}


def test_a_card_with_no_lesson_names_nobody():
    card = _card(notes=[("A note that is not an approval", "user:" + EDITOR)], people=[EDITOR])

    assert writers.card_writers(card) == frozenset()


def test_the_lessons_writers_are_read_from_the_agents_and_the_playbooks_cards(monkeypatch):
    from services import ticket_redo

    read = []
    monkeypatch.setattr(ticket_redo, "agent_cards", lambda db, ws, agent: read.append(("agent", agent)) or "a")
    monkeypatch.setattr(ticket_redo, "playbook_cards", lambda db, ws, pb: read.append(("playbook", pb)) or "p")
    rows = {"a": [_card(corrections=[("x", "user:" + EDITOR)])], "p": [_card(corrections=[("y", "user:sdk:k")])]}
    monkeypatch.setattr(writers, "_newest", lambda query: rows[query])

    assert writers.lesson_writers(MagicMock(), WS, 7, 5) == {EDITOR, "sdk:k"}
    assert read == [("agent", 7), ("playbook", 5)]
    assert writers.lesson_writers(MagicMock(), WS, None) == frozenset()


# ── who asked, with the lessons ─────────────────────────────────────────────

@pytest.mark.parametrize("written_by, asked", [
    (frozenset(), True), (frozenset({OWNER}), True), (frozenset({"sdk:saves"}), True),
    (frozenset({EDITOR}), False), (frozenset({marks.UNKNOWN_PERSON}), False), (frozenset({"sdk:other"}), False),
])
def test_an_agents_save_on_a_managers_ticket_counts_who_wrote_its_lessons(managers, monkeypatch, written_by, asked):
    monkeypatch.setattr(asker, "_ticket", lambda db, ws, ticket_id: True)
    monkeypatch.setattr(writers, "lesson_writers", lambda db, ws, agent, playbook=None: written_by)

    assert asker.asked_by_a_manager(MagicMock(), WS, {"board_task_id": 9}) is asked


def test_a_playbook_runs_lessons_are_read_with_the_playbooks_notes(managers, monkeypatch):
    seen = []
    monkeypatch.setattr(asker, "_playbook_run", lambda db, ws, run: True)
    monkeypatch.setattr(asker, "_playbook_of_run", lambda db, ws, run: 5 if run else None)
    monkeypatch.setattr(writers, "lesson_writers", lambda db, ws, agent, playbook=None: seen.append(playbook) or set())

    assert asker.asked_by_a_manager(MagicMock(), WS, {"playbook_execution_id": "exec-1"}) is True
    assert seen == [5]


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
