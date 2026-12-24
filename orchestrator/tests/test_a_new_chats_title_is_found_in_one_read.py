"""A new chat's title is numbered from one read, however many chats start with the same words.

``free_title`` (``consumers.chatbot.chat_history``) gives a new chat its first words, or the same with the
smallest free number after them when the person already has a chat called that. It asked the database once
for each earlier chat, so a person who opens every day with the same line waited longer every day.

* one statement, with one chat of that name or forty;
* the smallest free number, a gap in the row of numbers included;
* ``%``, ``_`` and a backslash in the person's words match only themselves;
* another person's chats and rooms number nothing.

Real Postgres (the schema ``create_all`` built), inside a transaction rolled back at the end. Not run
locally: CI is the first run.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import event, text

from consumers.chatbot.chat_history import free_title
from core.models.core import Chat
from core.models.rooms import CHAT_KIND_ROOM, ROOM_KIND_CHANNEL

MORNING = "What needs me today?"
MANY = 40


def _person(db) -> int:
    tag = uuid.uuid4().hex[:10]
    return db.execute(text("INSERT INTO users (username, email, is_active) VALUES (:u, :e, true) RETURNING id"),
                      {"u": f"title-{tag}", "e": f"title-{tag}@example.invalid"}).scalar_one()


@pytest.fixture
def world(db_session, seed_workspace):
    return NS(db=db_session, workspace=uuid.UUID(seed_workspace()), owner=_person(db_session),
              other=_person(db_session))


def _called(world, *titles, owner=None, **fields) -> None:
    """Chats with these titles, the owner's unless another person is named."""
    world.db.add_all([Chat(user_id=owner or world.owner, workspace_id=world.workspace, title=title, **fields)
                      for title in titles])
    world.db.flush()


def _statements(db, ask):
    """What ``ask()`` answered, and how many statements it sent."""
    bind, sent = db.connection(), []

    def seen(conn, cursor, statement, parameters, context, executemany):
        sent.append(statement)

    event.listen(bind, "before_cursor_execute", seen)
    try:
        return ask(), len(sent)
    finally:
        event.remove(bind, "before_cursor_execute", seen)


def test_the_first_chat_of_a_name_has_no_number(world):
    assert _statements(world.db, lambda: free_title(world.db, world.owner, MORNING)) == (MORNING, 1)


def test_the_next_number_costs_one_statement_after_forty_mornings(world):
    _called(world, MORNING, *(f"{MORNING} ({number})" for number in range(2, MANY + 1)))

    title, statements = _statements(world.db, lambda: free_title(world.db, world.owner, MORNING))

    assert (title, statements) == (f"{MORNING} ({MANY + 1})", 1)


@pytest.mark.parametrize("held,free", [
    ([MORNING], f"{MORNING} (2)"),
    ([MORNING, f"{MORNING} (2)", f"{MORNING} (4)"], f"{MORNING} (3)"),
    ([f"{MORNING} (2)"], MORNING),  # the plain title is free again: its chat was renamed or deleted
    ([MORNING, f"{MORNING} (draft)", f"{MORNING} (2) and more"], f"{MORNING} (2)"),
])
def test_the_smallest_free_number_is_taken(world, held, free):
    _called(world, *held)

    assert free_title(world.db, world.owner, MORNING) == free


@pytest.mark.parametrize("words,lookalike", [
    ("100% done", "100 per cent done"), ("a_b", "axb"), (r"C:\logs", "C:logs"), ("%", "anything"),
])
def test_the_persons_words_are_taken_as_they_are(world, words, lookalike):
    _called(world, lookalike, f"{lookalike} (2)")
    assert free_title(world.db, world.owner, words) == words

    _called(world, words, f"{words} (2)")
    assert free_title(world.db, world.owner, words) == f"{words} (3)"


def test_another_persons_chats_and_rooms_number_nothing(world):
    _called(world, MORNING, owner=world.other)
    _called(world, MORNING, kind=CHAT_KIND_ROOM, room_kind=ROOM_KIND_CHANNEL)

    assert free_title(world.db, world.owner, MORNING) == MORNING
