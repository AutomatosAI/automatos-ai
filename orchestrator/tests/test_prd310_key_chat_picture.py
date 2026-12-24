"""PRD-310 shape A: a server key's chat turn (``POST /api/chat``) may carry one picture.

* A key's ``picture`` is checked in code before anything is saved; the saved message keeps a
  ``{"type": "picture", "mediaType"}`` part after its words, never the bytes; the bytes ride the turn's
  ``LeanRequest.picture`` only.
* A person's turn that sends ``picture`` is a 422, and a ``picture`` part from anyone is a 422: only the server
  writes one. A person's turn with no picture, and its attachments, are as before.
* A key's picture is decoded and checked in the threadpool (``answers_a_repeated_key_once``), never on the event
  loop; a person's is refused undecoded.
* The model the turn answers on must read pictures: the requested one, else the agent's own; 422 otherwise, before
  the save (``api.chat._chat_turn`` runs ``with_its_agents_id`` and ``_checked_lean_request`` before it saves).

The first tests are pure (no agent is named, so nothing is read); the last use the real database, as
``test_afp_w1_headless_chat`` does.
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import uuid
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from PIL import Image
from sqlalchemy import text

from api import chat, chat_server_key
from api.chat_message import current_message, message_parts, message_text
from api.chat_models import ChatRequest
from consumers.chatbot.lean_request import LeanRequest, TurnModel
from core.auth.scopes import AGENTS_CHAT
from modules.attachments import turn_picture as tp


def _jpeg_b64() -> str:
    out = io.BytesIO()
    Image.new("RGB", (32, 32), (10, 120, 200)).save(out, "JPEG")
    return base64.b64encode(out.getvalue()).decode("ascii")


JPEG_B64 = _jpeg_b64()
PICTURE = {"mediaType": "image/jpeg", "data": JPEG_B64}
ASKED = {"content": "What can I cook with this?"}
KEY = SimpleNamespace(workspace_id=uuid.uuid4(), auth_type="sdk_key")
PERSON = SimpleNamespace(workspace_id=uuid.uuid4(), auth_type="clerk")


def _refused(call):
    with pytest.raises(HTTPException) as refused:
        call()
    return refused.value.status_code, refused.value.detail


def _named(ctx, **request):
    return chat_server_key.with_its_agents_id(None, ctx, ChatRequest(**{"message": ASKED, **request}))


# --------------------------------------------------------------------------- pure: the marker and who may send one


def test_a_keys_picture_is_checked_and_its_marker_follows_the_words_with_no_bytes():
    named = _named(KEY, picture=PICTURE)
    parts = message_parts(current_message(named))
    assert [part.type for part in parts] == ["text", "picture"]
    assert parts[0].text == ASKED["content"] and parts[1].mediaType == "image/jpeg"
    saved = json.dumps([part.dict() for part in parts])  # what api.chat._chat_turn saves
    assert JPEG_B64[:24] not in saved
    assert isinstance(named.picture, tp.TurnPicture) and named.picture.media_type == "image/jpeg"


def test_a_keys_picture_with_text_parts_and_with_no_words():
    with_parts = _named(KEY, message={"parts": [{"type": "text", "text": "Dinner?"}]}, picture=PICTURE)
    assert [part.type for part in with_parts.message.parts] == ["text", "picture"]
    alone = _named(KEY, message={"content": ""}, picture=PICTURE)
    assert [part.type for part in alone.message.parts] == ["picture"]
    assert message_text(alone.message.parts) == ""  # AutoBrain and the title read words only


def test_a_turn_with_no_picture_is_unchanged():
    for ctx in (KEY, PERSON):
        request = ChatRequest(message=ASKED)
        assert chat_server_key.with_its_agents_id(None, ctx, request) is request


def test_a_persons_picture_is_a_422_and_their_attachments_are_as_before():
    assert _refused(lambda: _named(PERSON, picture=PICTURE)) == (422, tp.NOT_A_PERSONS)
    attached = ChatRequest(message={"parts": [{"type": "text", "text": "See this"}, {
        "type": "file", "mediaType": "image/png", "filename": "a.png", "attachment_id": str(uuid.uuid4())}]})
    assert chat_server_key.with_its_agents_id(None, PERSON, attached) is attached


def test_a_persons_picture_is_refused_by_the_lean_check_too():
    def never(*args):
        raise AssertionError("a person's picture is refused before the check runs")

    checked = chat_server_key.what_a_server_key_may_ask(never)
    assert _refused(lambda: checked(None, PERSON, ChatRequest(message=ASKED, picture=PICTURE))) == (
        422, tp.NOT_A_PERSONS)


@pytest.mark.parametrize("ctx", [KEY, PERSON], ids=["a key", "a person"])
def test_a_picture_part_is_the_servers_own(ctx):
    sent = {"parts": [{"type": "text", "text": "hi"}, {"type": "picture", "mediaType": "image/jpeg"}]}
    assert _refused(lambda: _named(ctx, message=sent)) == (422, tp.SERVER_ONLY_PART)


@pytest.mark.parametrize("picture, status", [
    ({"mediaType": "image/webp", "data": JPEG_B64}, 422),
    ({"mediaType": ["image/jpeg"], "data": JPEG_B64}, 422),
    ({"mediaType": None, "data": JPEG_B64}, 422),
    ({"url": "https://example.com/a.jpg"}, 422),
    ({"mediaType": "image/jpeg", "data": "not base64!"}, 422),
    ({"mediaType": "image/png", "data": JPEG_B64}, 422),
], ids=["webp", "a list as its type", "null as its type", "a url", "not base64", "the wrong type"])
def test_a_picture_that_cant_be_used_is_refused_naming_none_of_it(picture, status):
    code, detail = _refused(lambda: _named(KEY, picture=picture))
    assert code == status and JPEG_B64[:24] not in detail


def test_a_picture_over_the_limit_is_a_413(monkeypatch):
    from config import config

    monkeypatch.setattr(config, "PICTURE_MAX_BYTES", 100)
    assert _refused(lambda: _named(KEY, picture=PICTURE))[0] == 413


def _wrapped_turn(seen):
    """A stand-in for ``api.chat._chat_turn``, as the route runs it: behind ``answers_a_repeated_key_once``."""

    @chat_server_key.answers_a_repeated_key_once
    async def turn(request, ctx, db, idempotency_key=None):
        seen.append(request)
        return "ran"

    return turn


def _threadpool(monkeypatch):
    ran = []

    async def recorded(call, *args):
        ran.append(call)
        return call(*args)

    monkeypatch.setattr(chat_server_key, "run_in_threadpool", recorded)
    return ran


def test_a_keys_picture_is_checked_in_the_threadpool_never_on_the_event_loop(monkeypatch):
    ran, seen = _threadpool(monkeypatch), []
    sent = ChatRequest(message=ASKED, picture=PICTURE)

    assert asyncio.run(_wrapped_turn(seen)(sent, KEY, None)) == "ran"
    assert ran == [chat_server_key._checked_picture]
    (request,) = seen
    assert isinstance(request.picture, tp.TurnPicture) and sent.picture == PICTURE  # the request sent is untouched
    assert chat_server_key.with_its_agents_id(None, KEY, request).picture is request.picture  # not decoded again


def test_a_persons_picture_and_a_turn_with_none_are_never_decoded(monkeypatch):
    ran, seen = _threadpool(monkeypatch), []
    persons = ChatRequest(message=ASKED, picture=PICTURE)
    plain = ChatRequest(message=ASKED)

    asyncio.run(_wrapped_turn(seen)(persons, PERSON, None))
    asyncio.run(_wrapped_turn(seen)(plain, KEY, None))
    assert ran == [] and seen == [persons, plain]  # a person's is refused, undecoded, by with_its_agents_id


def test_a_keys_bad_picture_is_refused_before_the_turn_runs(monkeypatch):
    ran, seen = _threadpool(monkeypatch), []
    bad = ChatRequest(message=ASKED, picture={"mediaType": ["image/jpeg"], "data": JPEG_B64})

    assert _refused(lambda: asyncio.run(_wrapped_turn(seen)(bad, KEY, None))) == (422, tp.SHAPE)
    assert len(ran) == 1 and seen == []


def _with_its_picture(agent_model, requested=None):
    agent = SimpleNamespace(model_config=agent_model)
    lean = LeanRequest(model=requested, server_key=True)
    request = _named(KEY, picture=PICTURE)
    return chat_server_key._with_its_picture(None, agent, request, lean)


def test_the_turn_carries_the_picture_when_its_model_reads_pictures():
    lean = _with_its_picture({"provider": "anthropic", "model_id": "claude-haiku-5-5"})
    assert lean.picture.media_type == "image/jpeg" and lean.server_key
    assert _with_its_picture(None).picture is not None                                    # the install default: told at the turn
    assert _with_its_picture({"provider": "own_server", "model_id": "mine"}).picture is not None  # its row: at the turn


def test_a_model_that_cant_read_pictures_is_a_422_the_requested_one_first():
    text_only = {"provider": "openai", "model_id": "gpt-3.5-turbo"}
    assert _refused(lambda: _with_its_picture(text_only)) == (422, tp.CANNOT_READ_PICTURES)
    assert _with_its_picture(text_only, TurnModel("anthropic", "claude-haiku-5-5")).picture is not None
    assert _refused(lambda: _with_its_picture({"provider": "anthropic", "model_id": "claude-haiku-5-5"},
                                              TurnModel("openai", "gpt-3.5-turbo")))[0] == 422


# --------------------------------------------------------------------------- the real database: before the save


ALLOWED = [{"provider": "anthropic", "model_id": "claude-haiku-5-5"}, {"provider": "openai", "model_id": "gpt-3.5-turbo"}]
LEAN = {"runtime_profile": "lean", "model_allow_list": ALLOWED}


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    with eng.begin() as conn:  # a test database built before the columns
        conn.execute(text("ALTER TABLE sdk_api_keys ADD COLUMN IF NOT EXISTS model_allow_list JSONB"))
        conn.execute(text("ALTER TABLE sdk_api_keys ADD COLUMN IF NOT EXISTS service_user_id INTEGER "
                          "REFERENCES users(id) ON DELETE SET NULL"))
    yield eng
    eng.dispose()


@pytest.fixture
def lean_on(monkeypatch):
    from config import config

    monkeypatch.setattr(config, "LEAN_TURNS_ENABLED", True)


@pytest.fixture
def workspace(new_session):
    ws = str(uuid.uuid4())
    s = new_session()
    s.execute(text("INSERT INTO workspaces (id, name) VALUES (CAST(:id AS uuid), 'prd310-key-picture')"), {"id": ws})
    agents = {}
    for name, model in (("Seer", ALLOWED[0]), ("Reader", ALLOWED[1])):
        agents[name] = str(s.execute(text(
            "INSERT INTO agents (name, agent_type, workspace_id, status, configuration, model_config, public_id) "
            "VALUES (:n, 'custom', CAST(:w AS uuid), 'active', CAST(:c AS jsonb), CAST(:m AS json), "
            "gen_random_uuid()) RETURNING public_id"),
            {"n": name, "w": ws, "c": json.dumps(LEAN), "m": json.dumps(model)}).scalar())
    s.commit()
    s.close()
    yield ws, agents
    s = new_session.sweep()
    users = s.execute(text("SELECT service_user_id FROM sdk_api_keys WHERE workspace_id = CAST(:id AS uuid) "
                           "AND service_user_id IS NOT NULL"), {"id": ws}).scalars().all()
    for table in ("chats", "agents", "sdk_api_keys"):
        s.execute(text(f"DELETE FROM {table} WHERE workspace_id = CAST(:id AS uuid)"), {"id": ws})  # noqa: S608
    if users:
        s.execute(text("DELETE FROM users WHERE id = ANY(:ids)"), {"ids": users})
    s.execute(text("DELETE FROM workspaces WHERE id = CAST(:id AS uuid)"), {"id": ws})
    s.commit()
    s.close()


def _key(new_session, ws):
    from core.services.api_key_service import ApiKeyService

    s = new_session()
    try:
        made = ApiKeyService.create_api_key(s, uuid.UUID(ws), "a product", key_type="server",
                                            permissions=[AGENTS_CHAT], model_allow_list=ALLOWED)
    finally:
        s.close()
    return SimpleNamespace(workspace_id=uuid.UUID(ws), auth_type="sdk_key", api_key_id=made["id"],
                           user=SimpleNamespace(id=f"sdk:{made['id']}", email=None, clerk_user_id=None,
                                                system_role="service"))


def _turn(new_session, ctx, **request):
    """What ``api.chat._chat_turn`` runs before it saves anything."""
    s = new_session()
    try:
        named = chat_server_key.with_its_agents_id(s, ctx, ChatRequest(message=ASKED, **request))
        return named, chat._checked_lean_request(s, ctx, named)
    finally:
        s.close()


def _chats(new_session, ws) -> int:
    s = new_session()
    try:
        return s.execute(text("SELECT count(*) FROM chats WHERE workspace_id = CAST(:w AS uuid)"), {"w": ws}).scalar()
    finally:
        s.close()


def test_a_keys_turn_carries_the_picture_to_an_agent_that_reads_pictures(new_session, workspace, lean_on):
    ws, agents = workspace
    named, lean = _turn(new_session, _key(new_session, ws), agentId=agents["Seer"], picture=PICTURE)
    assert lean.picture is named.picture and lean.picture.media_type == "image/jpeg"
    assert [part.type for part in named.message.parts] == ["text", "picture"]


def test_an_agent_whose_model_cant_read_pictures_is_refused_before_anything_is_saved(new_session, workspace,
                                                                                      lean_on):
    ws, agents = workspace
    key = _key(new_session, ws)
    assert _refused(lambda: _turn(new_session, key, agentId=agents["Reader"], picture=PICTURE)) == (
        422, tp.CANNOT_READ_PICTURES)
    _, lean = _turn(new_session, key, agentId=agents["Reader"], picture=PICTURE, model="claude-haiku-5-5")
    assert lean.picture is not None  # the requested model answers, and it reads pictures
    assert _refused(lambda: _turn(new_session, key, agentId=agents["Seer"], picture=PICTURE,
                                  model="gpt-3.5-turbo"))[0] == 422
    assert _chats(new_session, ws) == 0
