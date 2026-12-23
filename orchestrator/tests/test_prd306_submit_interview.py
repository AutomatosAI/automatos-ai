"""PRD-306: ``PATCH /api/chat/messages/{message_id}/interviews/{card_id}``, on real Postgres.

One person's submit locks the card, once: a second one is 409 with who answered, also when two arrive together. Only a
person who may write in that chat or room may submit; a card in another workspace does not exist; a body that says
anything but the answers is 422. A linked ticket gets the decisions as notes, and a linked Deliverable a decision log,
only from someone who may write there; the lock stands either way. The people and rooms are ``helpers_prd289_rooms``'.
"""
# A test takes the imported `world` fixture by its name.
# ruff: noqa: F811
from __future__ import annotations

import json
import threading
import uuid

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import event, text
from sqlalchemy.orm import Session

from config import config
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.models.core import BoardTask, Chat, Message
from modules.tools.execution.grill_me_card import card_of_spec
from services import chat_interviews
from tests.helpers_prd289_rooms import (  # noqa: F401 (fixtures)
    clerk_ctx, db_session, person, rooms_on, server_key_ctx, settle, world,
)
from tests.test_prd306_grill_me_card import SPEC, _answer

ANSWERS = [_answer("overrun", "hard_stop"), _answer("channels", "email", "chat")]
INTRO = {"type": "text", "text": "Two decisions first."}


@pytest.fixture(autouse=True)
def cards_on(monkeypatch):
    monkeypatch.setattr(config, "GRILL_ME_CARDS_ENABLED", True)


def _client(db, ctx) -> TestClient:
    from api import chat_interviews as route

    app = FastAPI()
    app.include_router(route.router)
    app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    app.dependency_overrides[get_db] = lambda: db
    return TestClient(app)


def _reply(db, chat, **targets) -> Message:
    """A reply holding an interview card, saved in ``chat``."""
    message = Message(chat_id=chat.id, workspace_id=chat.workspace_id, role="assistant",
                      parts=[INTRO, card_of_spec(SPEC, **targets)])
    db.add(message)
    settle(db)
    return message


def _personal(world, someone) -> Chat:
    chat = Chat(user_id=someone.pk, workspace_id=world.home, title="mine")
    world.db.add(chat)
    settle(world.db)
    return chat


def _submit(world, who, message, body=None, **headers):
    ctx = server_key_ctx(world.home) if who == "server_key" else clerk_ctx(
        getattr(world, who).workspace_id, getattr(world, who))
    path = f"/api/chat/messages/{message.id}/interviews/{message.parts[1]['card_id']}"
    return _client(world.db, ctx).patch(path, json={"answers": ANSWERS} if body is None else body, headers=headers)


def _saved(world, message):
    return world.db.execute(text("SELECT parts FROM messages WHERE id = :id"), {"id": message.id}).scalar_one()


# ── the lock ──────────────────────────────────────────────────────────────────


def test_a_submit_locks_the_card_and_answers_the_words_to_send(world):
    message = _reply(world.db, _personal(world, world.ed))
    asked = message.parts[1]

    answer = _submit(world, "ed", message)

    assert answer.status_code == 200
    card = answer.json()["card"]
    assert (card["locked"], card["answers"], card["answered_by"]) == (True, ANSWERS, f"user:{world.ed.pk}")
    assert card["answered_at"].endswith("+00:00") and "@" not in card["answered_by"]
    assert card["questions"] == asked["questions"] and _saved(world, message) == [INTRO, card]
    assert "Hard stop" in answer.json()["follow_up"]
    assert (answer.json()["linked_writes"], answer.json()["linked_write_skipped"]) == ([], None)


def test_a_second_submit_is_told_who_answered(world):
    message = _reply(world.db, world.room)
    first = _submit(world, "vic", message).json()["card"]

    second = _submit(world, "ed", message)

    assert second.status_code == 409
    assert second.json() == {"detail": "This interview has already been submitted.", "card": first,
                             "answered_by": f"user:{world.vic.pk}", "answered_at": first["answered_at"]}
    assert _saved(world, message)[1] == first


def test_of_two_submits_at_once_one_locks_and_one_is_told(test_engine):
    """Two connections, so the row lock is what decides; the rows are committed, and removed after."""
    tag, workspace, chat_id = uuid.uuid4().hex[:8], uuid.uuid4(), uuid.uuid4()
    card = card_of_spec(SPEC)
    with Session(test_engine) as db:
        user = db.execute(text("INSERT INTO users (username, email) VALUES (:u, :e) RETURNING id"),
                          {"u": f"prd306-{tag}", "e": f"prd306-{tag}@example.invalid"}).scalar_one()
        db.execute(text("INSERT INTO workspaces (id, name) VALUES (:w, 'prd306')"), {"w": workspace})
        db.add(Chat(id=chat_id, user_id=user, workspace_id=workspace, title="race"))
        db.flush()
        message = Message(chat_id=chat_id, workspace_id=workspace, role="assistant", parts=[INTRO, card])
        db.add(message)
        db.commit()
        message_id = message.id
    together, outcomes = threading.Barrier(2), []

    def submit(who):
        with Session(test_engine) as db:
            together.wait(timeout=10)
            try:
                chat_interviews.lock_interview(db, workspace_id=workspace, message_id=message_id,
                                               card_id=card["card_id"], answers=ANSWERS, user_id=who)
                db.commit()
                outcomes.append("locked")
            except chat_interviews.AlreadySubmitted:
                outcomes.append("told")

    threads = [threading.Thread(target=submit, args=(who,)) for who in (1, 2)]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=20)
        assert sorted(outcomes) == ["locked", "told"]
    finally:
        with Session(test_engine) as db:
            db.execute(text("DELETE FROM chats WHERE id = :c"), {"c": chat_id})
            db.execute(text("DELETE FROM workspaces WHERE id = :w"), {"w": workspace})
            db.execute(text("DELETE FROM users WHERE id = :u"), {"u": user})
            db.commit()


# ── who may answer ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("who, status", [
    ("vic", 200),         # a workspace viewer who is a member of the room may post, so may answer
    ("watcher", 403),     # a viewer of the room reads
    ("outsider", 404), ("boss", 404), ("stranger", 404), ("departed", 403), ("server_key", 403),
])
def test_who_may_answer_in_a_room(world, who, status):
    message = _reply(world.db, world.room)

    assert _submit(world, who, message).status_code == status
    assert _saved(world, message)[1]["locked"] is (status == 200)


@pytest.mark.parametrize("who, status", [("ed", 200), ("vic", 403), ("boss", 403), ("stranger", 404)])
def test_a_personal_chats_card_is_its_owners(world, who, status):
    message = _reply(world.db, _personal(world, world.ed))

    assert _submit(world, who, message).status_code == status
    assert _saved(world, message)[1]["locked"] is (status == 200)


def test_a_server_keys_credential_is_refused_with_its_sentence(world):
    message = _reply(world.db, world.room)

    refused = _submit(world, "ed", message, Authorization="Bearer ak_srv_x")
    assert refused.status_code == 403 and "server key" in refused.json()["detail"]


def test_switched_off_the_route_is_not_there(world, monkeypatch):
    message = _reply(world.db, world.room)
    monkeypatch.setattr(config, "GRILL_ME_CARDS_ENABLED", False)

    assert _submit(world, "ed", message).status_code == 404


def test_a_card_or_message_that_does_not_exist_is_404(world):
    message = _reply(world.db, world.room)
    client = _client(world.db, clerk_ctx(world.home, world.ed))

    for path in (f"{message.id}/interviews/gm_00000000", f"{uuid.uuid4()}/interviews/gm_00000000"):
        assert client.patch(f"/api/chat/messages/{path}", json={"answers": ANSWERS}).status_code == 404


def test_a_card_in_a_persons_own_message_is_no_interview(world):
    message = _reply(world.db, _personal(world, world.ed))
    world.db.execute(text("UPDATE messages SET role = 'user' WHERE id = :id"), {"id": message.id})
    settle(world.db)

    assert _submit(world, "ed", message).status_code == 404


# ── what may be sent ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("body", [
    {}, {"answers": []}, {"answers": ANSWERS, "title": "Mine"}, {"answers": ANSWERS, "answered_by": "user:1"},
    {"answers": ANSWERS, "target_task_id": 5},
    {"answers": [{**ANSWERS[0], "prompt": "Mine"}, ANSWERS[1]]},
    {"answers": [_answer("overrun", "nope"), ANSWERS[1]]},
    {"answers": [_answer("overrun", other="x" * 1001), ANSWERS[1]]},
    {"answers": [_answer("overrun", other="x" * 9000), ANSWERS[1]]},
    {"answers": [ANSWERS[0]]},
])
def test_anything_but_answers_that_fit_is_422_and_locks_nothing(world, body):
    message = _reply(world.db, world.room)

    assert _submit(world, "ed", message, body).status_code == 422
    assert _saved(world, message)[1]["locked"] is False


# ── what the card is linked to ────────────────────────────────────────────────


def _ticket(world, workspace_id=None) -> BoardTask:
    task = BoardTask(workspace_id=workspace_id or world.home, title="Rollout", status="inbox")
    world.db.add(task)
    settle(world.db)
    return task


def _notes(world, task):
    world.db.expire_all()
    return (world.db.get(BoardTask, task.id).runtime_ref or {}).get("session_notes") or []


def test_a_linked_ticket_gets_the_decisions_as_the_persons_note(world):
    task = _ticket(world)
    message = _reply(world.db, world.room, target_task_id=task.id)

    answer = _submit(world, "ed", message).json()

    assert (answer["linked_writes"], answer["linked_write_skipped"]) == (["task"], None)
    [note] = _notes(world, task)
    assert note["by"] == f"user:{world.ed.pk}" and "Hard stop" in note["note"] and "Email; Chat" in note["note"]


def test_what_the_person_typed_stays_on_the_card(world):
    task = _ticket(world)
    message = _reply(world.db, world.room, target_task_id=task.id)

    _submit(world, "ed", message, {"answers": [_answer("overrun", other="Call me on 555"), ANSWERS[1]]})

    assert "Call me" in json.dumps(_saved(world, message)) and "Call me" not in json.dumps(_notes(world, task))


def test_the_card_names_the_ticket_its_choices_go_to_and_none_of_another_workspace(world):
    from services.ticket_numbers import TicketId
    from tests.test_prd306_grill_me_card import _ask_in

    task, theirs = _ticket(world), _ticket(world, world.away)

    asked = _ask_in(world.db, world.home, target_task_id=TicketId(task.id))["frontend_data"]["grill_me_card"]
    assert asked["target_task_id"] == task.id and asked["target_task_label"].endswith("Rollout")
    assert _ask_in(world.db, world.home, target_task_id=TicketId(theirs.id))["error_code"] == "target_not_found"


def test_a_linked_write_that_breaks_still_answers_the_words_to_send(world, monkeypatch):
    from api import chat_interviews as route

    def breaks(*_args):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(route, "_write_to_the_ticket", breaks)
    answer = _submit(world, "ed", _reply(world.db, world.room, target_task_id=1))

    assert answer.status_code == 200 and answer.json()["follow_up"]
    assert answer.json()["linked_write_skipped"] == "write_failed"


def test_long_decisions_are_split_over_notes_and_not_cut():
    from api.chat_interviews import NOTE_CHARS, _notes as notes_of

    asked = [{**SPEC["questions"][0], "id": f"q{at}", "prompt": f"{at} " + "word " * 70} for at in range(10)]
    card = {**card_of_spec({**SPEC, "questions": asked}), "answers": [_answer(f"q{at}", "hard_stop") for at in range(10)]}

    notes = notes_of(card)
    assert len(notes) > 1 and all(len(note) <= NOTE_CHARS and note.startswith("Decisions: ") for note in notes)
    assert "\n".join(notes).count("word") == 700


def test_someone_who_may_not_write_the_ticket_still_locks_the_card(world):
    task = _ticket(world)
    message = _reply(world.db, world.room, target_task_id=task.id)

    answer = _submit(world, "vic", message)

    assert answer.status_code == 200 and answer.json()["card"]["locked"] is True
    assert (answer.json()["linked_writes"], answer.json()["linked_write_skipped"]) == ([], "insufficient_permission")
    assert _notes(world, task) == []


def test_a_ticket_of_another_workspace_is_never_written(world):
    task = _ticket(world, world.away)
    message = _reply(world.db, world.room, target_task_id=task.id)

    assert _submit(world, "ed", message).json()["linked_write_skipped"] == "not_found"
    assert _notes(world, task) == []


class _Volume:
    """The workspace's files, standing in for the worker."""

    written: dict = {}
    works = True

    def __init__(self, workspace_id):
        self.workspace_id = workspace_id

    async def write_file(self, path, content):
        if not self.works:
            return {"success": False, "error": "worker down"}
        type(self).written = {**self.written, path: content}
        return {"success": True}


@pytest.fixture
def volume(monkeypatch):
    fresh = type("Volume", (_Volume,), {"written": {}, "works": True})
    monkeypatch.setattr(chat_interviews, "WorkspaceClient", fresh)
    listed = []
    monkeypatch.setattr(chat_interviews.DeliverableService, "register",
                        lambda self, **fields: listed.append(fields) or {"success": True})
    fresh.listed = listed
    return fresh


def test_a_linked_deliverable_gets_a_decision_log(world, volume):
    message = _reply(world.db, world.room, target_deliverable_id="d-1")

    assert _submit(world, "ed", message).json()["linked_writes"] == ["deliverable"]
    [(path, log)] = volume.written.items()
    [listed] = volume.listed
    assert path.startswith("decisions/") and "## Decisions" in log and "Hard stop" in log
    assert (listed["file_path"], listed["created_by_user_id"]) == (path, world.ed.pk)
    assert listed["extra"]["target_deliverable_id"] == "d-1"


def test_a_log_that_is_not_written_leaves_the_lock_and_says_so(world, volume):
    volume.works = False
    message = _reply(world.db, world.room, target_deliverable_id="d-1")

    answer = _submit(world, "ed", message).json()

    assert (answer["card"]["locked"], answer["linked_write_skipped"], volume.listed) == (True, "write_failed", [])


def test_someone_who_may_not_add_a_document_writes_no_log(world, volume):
    message = _reply(world.db, world.room, target_deliverable_id="d-1")

    assert _submit(world, "vic", message).json()["linked_write_skipped"] == "insufficient_permission"
    assert volume.written == {} and volume.listed == []


# ── erasing who answered ──────────────────────────────────────────────────────


def test_the_room_is_held_before_the_membership_is_read(world):
    """Erasure locks the room's row first, so an answer waits for it, or it waits for the answer and then clears it."""
    message, ran = _reply(world.db, world.room), []
    connection = world.db.connection()

    def note(_conn, _cursor, statement, *_rest):
        ran.append(" ".join(statement.split()))

    event.listen(connection, "before_cursor_execute", note)
    try:
        assert _submit(world, "vic", message).status_code == 200
    finally:
        event.remove(connection, "before_cursor_execute", note)

    held = next(at for at, statement in enumerate(ran) if "FROM chats" in statement and "FOR SHARE" in statement)
    member = next(at for at, statement in enumerate(ran) if "FROM chat_members" in statement)
    locked = next(at for at, statement in enumerate(ran) if "FROM messages" in statement and "FOR UPDATE" in statement)
    assert held < member < locked


def test_erasing_the_person_removes_their_name_and_words_and_keeps_the_lock(world):
    from services.rooms.erasure import erase_person_from_rooms

    message, others = _reply(world.db, world.room), _reply(world.db, world.room)
    _submit(world, "vic", message, {"answers": [_answer("overrun", other="Call me on 555"), ANSWERS[1]]})
    _submit(world, "ed", others)
    kept = _saved(world, others)

    erased = erase_person_from_rooms(world.db, world.vic.pk)

    intro, card = _saved(world, message)
    assert intro == INTRO and "Call me" not in json.dumps(card)
    assert (card["locked"], card["answered_by"]) == (True, None)
    assert card["answers"] == [_answer("overrun"), ANSWERS[1]]
    assert _saved(world, others) == kept and erased.answers_removed == 1
