"""PRD-274 Wave 3 (§5.5): erasing an end user deletes everything they left (``DELETE /api/memory/end-users/{id}``).

Their namespace, their conversations (``chats.end_user_id``) with their messages, those conversations'
sessions, then their consent record. Another end user's conversations, the key's own and a member's stay.
Real database, real keys; the durable store and Redis are stand-ins.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace

import pytest
from sqlalchemy import text

from api import end_user_memory as eum
from api.chat import get_user_id
from core.auth.scopes import MEMORY_READ, MEMORY_WRITE
from modules.memory.unified_memory_service import MemoryNamespace


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url
    from core.models.end_users import EndUser

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    EndUser.__table__.create(eng, checkfirst=True)  # a test database built before these
    with eng.begin() as conn:
        conn.execute(text("ALTER TABLE chats ADD COLUMN IF NOT EXISTS end_user_id VARCHAR(128)"))
        conn.execute(text("ALTER TABLE end_users ADD COLUMN IF NOT EXISTS erasing_at TIMESTAMPTZ"))
    yield eng
    eng.dispose()


@pytest.fixture
def workspace(new_session):
    ws = str(uuid.uuid4())
    s = new_session()
    s.execute(text("INSERT INTO workspaces (id, name) VALUES (CAST(:id AS uuid), 'w3-end-user-erase')"), {"id": ws})
    person = s.execute(text("INSERT INTO users (username, email) VALUES (:u, :e) RETURNING id"),
                       {"u": f"erase-{ws[:8]}", "e": f"erase-{ws[:8]}@example.com"}).scalar()
    s.commit()
    s.close()
    yield ws, person
    s = new_session.sweep()
    for table in ("chats", "end_users", "sdk_api_keys"):
        s.execute(text(f"DELETE FROM {table} WHERE workspace_id = CAST(:id AS uuid)"), {"id": ws})  # noqa: S608
    s.execute(text("DELETE FROM users WHERE id = :u"), {"u": person})
    s.execute(text("DELETE FROM workspaces WHERE id = CAST(:id AS uuid)"), {"id": ws})
    s.commit()
    s.close()


class _Redis:
    def __init__(self, fails=False):
        self.deleted, self.fails = [], fails

    def get_redis(self):
        return self

    def delete(self, *keys):
        if self.fails:
            raise ConnectionError("redis unreachable")
        self.deleted.extend(keys)
        return len(keys)


def _service(monkeypatch, redis):
    erased = []

    async def erase_namespace(user_id):
        erased.append(user_id)
        return 2

    fake = SimpleNamespace(_durable=SimpleNamespace(erase_namespace=erase_namespace), _get_redis=lambda: redis,
                           namespace=MemoryNamespace)
    monkeypatch.setattr("api.widget_memory._get_memory_service", lambda: fake)
    return erased


def _key(new_session, ws):
    from core.services.api_key_service import ApiKeyService

    s = new_session()
    try:
        made = ApiKeyService.create_api_key(s, uuid.UUID(ws), "acme support", key_type="server",
                                            permissions=[MEMORY_READ, MEMORY_WRITE])
    finally:
        s.close()
    return SimpleNamespace(workspace_id=uuid.UUID(ws), auth_type="sdk_key", api_key_id=uuid.UUID(made["id"]),
                           user=SimpleNamespace(id=f"sdk:{made['id']}", email=None, clerk_user_id=None))


def _chat(s, ws, user_id, end_user_id):
    chat_id = s.execute(text(
        "INSERT INTO chats (id, user_id, workspace_id, title, visibility, end_user_id) VALUES (gen_random_uuid(), :u, "
        "CAST(:w AS uuid), 'a conversation', 'private', :e) RETURNING id::text"), {"u": user_id, "w": ws, "e": end_user_id}).scalar()
    s.execute(text("INSERT INTO messages (id, chat_id, workspace_id, role, parts) VALUES (gen_random_uuid(), "
                   "CAST(:c AS uuid), CAST(:w AS uuid), 'user', CAST('[]' AS json))"), {"c": chat_id, "w": ws})
    return chat_id


def _left(new_session, ws):
    s = new_session()
    try:
        chats = dict(s.execute(text("SELECT id::text, end_user_id FROM chats WHERE workspace_id = CAST(:w AS uuid)"),
                               {"w": ws}).all())
        messages = s.execute(text("SELECT count(*) FROM messages m JOIN chats c ON c.id = m.chat_id "
                                  "WHERE c.workspace_id = CAST(:w AS uuid)"), {"w": ws}).scalar()
        records = s.execute(text("SELECT end_user_id FROM end_users WHERE workspace_id = CAST(:w AS uuid)"),
                            {"w": ws}).scalars().all()
        return chats, messages, records
    finally:
        s.close()


def _erase(new_session, ctx, end_user_id):
    s = new_session()
    try:
        return asyncio.run(eum.erase_end_user(end_user_id=end_user_id, ctx=ctx, db=s))
    finally:
        s.close()


def _setup(new_session, ws, person):
    key = _key(new_session, ws)
    s = new_session()
    service_user = get_user_id(s, key)
    for end_user in ("shopper-7", "shopper-8"):
        s.execute(text("INSERT INTO end_users (id, workspace_id, end_user_id) VALUES (gen_random_uuid(), "
                       "CAST(:w AS uuid), :e)"), {"w": ws, "e": end_user})
    theirs = [_chat(s, ws, service_user, "shopper-7"), _chat(s, ws, service_user, "shopper-7")]
    kept = [_chat(s, ws, service_user, "shopper-8"), _chat(s, ws, service_user, None), _chat(s, ws, person, None)]
    s.commit()
    s.close()
    return key, theirs, kept


def test_erasing_an_end_user_deletes_their_conversations_and_sessions(new_session, workspace, monkeypatch):
    ws, person = workspace
    redis = _Redis()
    erased = _service(monkeypatch, redis)
    key, theirs, kept = _setup(new_session, ws, person)
    done = _erase(new_session, key, "shopper-7")
    assert done.pop("reference")  # what the audit log keeps instead of who it was
    assert done == {"end_user_id": "shopper-7", "erased": True, "memories_deleted": 2, "chats_deleted": 2,
                    "rooms_left": 0, "room_messages_erased": 0}  # PRD-303: in no product room
    assert erased == [f"mem:{ws}:end_user:shopper-7"]
    assert sorted(redis.deleted) == sorted(f"mem:session:{ws}:{c}" for c in theirs)
    chats, messages, records = _left(new_session, ws)
    assert set(chats) == set(kept) and messages == len(kept) and records == ["shopper-8"]


def test_sessions_redis_cant_clear_leave_the_erase_for_the_next_one_to_finish(new_session, workspace, monkeypatch):
    from fastapi import HTTPException

    ws, person = workspace
    _service(monkeypatch, _Redis(fails=True))
    key, theirs, _ = _setup(new_session, ws, person)
    with pytest.raises(HTTPException) as failed:
        _erase(new_session, key, "shopper-7")
    assert failed.value.status_code == 503
    chats, _, records = _left(new_session, ws)
    assert set(theirs) <= set(chats) and "shopper-7" in records  # nothing reported erased; all there to retry
    redis = _Redis()
    _service(monkeypatch, redis)
    assert _erase(new_session, key, "shopper-7")["chats_deleted"] == 2
    assert sorted(redis.deleted) == sorted(f"mem:session:{ws}:{c}" for c in theirs)


def _store(new_session, ctx, end_user_id):
    s = new_session()
    try:
        body = eum.MemoryCreate(content="Prefers delivery after six.")
        return asyncio.run(eum.store_end_user_memory(body, end_user_id=end_user_id, ctx=ctx, db=s))
    finally:
        s.close()


def test_an_erase_marks_them_first_so_a_failed_one_stops_their_writes_and_the_next_finishes(
        new_session, workspace, monkeypatch):
    from fastapi import HTTPException

    from api import chat_server_key
    from core.models.end_users import consented

    ws, person = workspace
    key, theirs, kept = _setup(new_session, ws, person)

    async def down(user_id):
        raise ConnectionError("qdrant unreachable")

    fake = SimpleNamespace(_durable=SimpleNamespace(erase_namespace=down), _get_redis=lambda: None, namespace=MemoryNamespace)
    monkeypatch.setattr("api.widget_memory._get_memory_service", lambda: fake)
    with pytest.raises(HTTPException) as failed:
        _erase(new_session, key, "shopper-7")
    assert failed.value.status_code == 503
    s = new_session()
    try:
        marked = s.execute(text("SELECT erasing_at FROM end_users WHERE workspace_id = CAST(:w AS uuid) "
                                "AND end_user_id = 'shopper-7'"), {"w": ws}).scalar()
        assert marked is not None and not consented(s, uuid.UUID(ws), "shopper-7") and consented(s, uuid.UUID(ws), "shopper-8")
        with pytest.raises(HTTPException) as no_turn:
            chat_server_key._for_its_end_user(s, key, SimpleNamespace(endUserId="shopper-7"), None)
        assert no_turn.value.status_code == 409
    finally:
        s.close()
    for refused in (lambda: _store(new_session, key, "shopper-7"),
                    lambda: _consent_again(new_session, key, "shopper-7")):
        with pytest.raises(HTTPException) as conflict:
            refused()
        assert conflict.value.status_code == 409
    redis = _Redis()
    _service(monkeypatch, redis)
    done = _erase(new_session, key, "shopper-7")
    assert (done["erased"], done["chats_deleted"]) == (True, 2)
    assert set(_left(new_session, ws)[0]) == set(kept) and _left(new_session, ws)[2] == ["shopper-8"]


def _consent_again(new_session, ctx, end_user_id):
    s = new_session()
    try:
        return eum.record_consent(eum.EndUserConsent(consent=True), end_user_id=end_user_id, ctx=ctx, db=s)
    finally:
        s.close()


def test_a_chat_opened_as_their_erase_started_is_deleted_by_the_turn(new_session, workspace, monkeypatch):
    from fastapi import HTTPException

    from api import chat
    from api.chat_models import ChatRequest, MessagePart
    from consumers.chatbot import ChatService

    ws, person = workspace
    key, _, _ = _setup(new_session, ws, person)
    s = new_session()
    try:
        before = set(_left(new_session, ws)[0])
        opened = ChatService.create_chat

        def opened_then_erase_starts(self, *args, **kwargs):  # the erase marks them just after the chat is saved
            made = opened(self, *args, **kwargs)
            s.execute(text("UPDATE end_users SET erasing_at = now() WHERE workspace_id = CAST(:w AS uuid) "
                           "AND end_user_id = 'shopper-7'"), {"w": ws})
            s.commit()
            return made

        monkeypatch.setattr(ChatService, "create_chat", opened_then_erase_starts)
        with pytest.raises(HTTPException) as refused:
            chat._open_chat(s, ChatService(s), ChatRequest(message={"content": "x"}, endUserId="shopper-7"), key,
                            get_user_id(s, key), [MessagePart(type="text", text="Where is my order?")])
        assert refused.value.status_code == 409
    finally:
        s.close()
    assert set(_left(new_session, ws)[0]) == before


def test_a_redis_configured_but_unavailable_leaves_the_erase_for_the_next_one(new_session, workspace, monkeypatch):
    from fastapi import HTTPException

    from config import config

    ws, person = workspace
    monkeypatch.setenv("REDIS_URL", "redis://redis.invalid:6379/0")
    assert config.REDIS_URL
    _service(monkeypatch, None)  # the client could not be made
    key, theirs, _ = _setup(new_session, ws, person)
    with pytest.raises(HTTPException) as failed:
        _erase(new_session, key, "shopper-7")
    assert failed.value.status_code == 503 and set(theirs) <= set(_left(new_session, ws)[0])
    redis = _Redis()
    _service(monkeypatch, redis)
    assert _erase(new_session, key, "shopper-7")["chats_deleted"] == 2
    assert sorted(redis.deleted) == sorted(f"mem:session:{ws}:{c}" for c in theirs)


def test_with_no_redis_configured_there_are_no_sessions_to_clear(new_session, workspace, monkeypatch):
    ws, person = workspace
    monkeypatch.delenv("REDIS_URL", raising=False)
    monkeypatch.setattr("config.config.REDIS_HOST", None, raising=False)
    _service(monkeypatch, None)
    key, theirs, kept = _setup(new_session, ws, person)
    assert _erase(new_session, key, "shopper-7")["chats_deleted"] == 2
    assert set(_left(new_session, ws)[0]) == set(kept)


# ── an install with no durable memory (no QDRANT_URL): /api/memory has no service ──────────────────────────

def _no_service_for_the_routes(monkeypatch, redis, durable=False):
    """The install as an erase finds it when ``/api/memory`` has no service: the memory service itself, which
    holds the sessions, keeping durable memory (``durable``) or none. What its store was asked to erase."""
    erased = []

    async def erase_namespace(user_id):
        erased.append(user_id)
        return 3

    unified = SimpleNamespace(is_durable_configured=durable, _durable=SimpleNamespace(erase_namespace=erase_namespace),
                              _get_redis=lambda: redis, namespace=MemoryNamespace)
    monkeypatch.setattr("api.widget_memory._get_memory_service", lambda: None)
    monkeypatch.setattr("modules.memory.unified_memory_service.get_unified_memory_service", lambda: unified)
    return erased


def test_with_no_durable_memory_their_conversations_sessions_and_record_are_still_erased(
        new_session, workspace, monkeypatch):
    """No memory was ever stored for them there, so none is deleted; the rest of what they left is."""
    ws, person = workspace
    redis = _Redis()
    erased = _no_service_for_the_routes(monkeypatch, redis)
    key, theirs, kept = _setup(new_session, ws, person)
    done = _erase(new_session, key, "shopper-7")
    assert done.pop("reference")  # what the audit log keeps instead of who it was
    assert done == {"end_user_id": "shopper-7", "erased": True, "memories_deleted": 0, "chats_deleted": 2,
                    "rooms_left": 0, "room_messages_erased": 0}
    assert erased == []  # no store is configured, so none is asked
    assert sorted(redis.deleted) == sorted(f"mem:session:{ws}:{c}" for c in theirs)
    chats, messages, records = _left(new_session, ws)
    assert set(chats) == set(kept) and messages == len(kept) and records == ["shopper-8"]


def test_a_configured_store_is_erased_even_when_the_routes_have_no_service(new_session, workspace, monkeypatch):
    """``/api/memory`` keeps no service when its first build failed. An erase asks the memory service itself,
    and deletes their memories when a store is configured."""
    ws, person = workspace
    erased = _no_service_for_the_routes(monkeypatch, _Redis(), durable=True)
    key, _, kept = _setup(new_session, ws, person)
    done = _erase(new_session, key, "shopper-7")
    assert (done["memories_deleted"], done["chats_deleted"]) == (3, 2)
    assert erased == [f"mem:{ws}:end_user:shopper-7"]
    assert set(_left(new_session, ws)[0]) == set(kept) and _left(new_session, ws)[2] == ["shopper-8"]


def test_with_no_memory_service_at_all_nothing_is_reported_erased_and_the_next_erase_finishes(
        new_session, workspace, monkeypatch):
    """A store may hold their memories, so the erase is a 503 that keeps their conversations, their record
    and its mark."""
    from fastapi import HTTPException

    ws, person = workspace
    key, theirs, kept = _setup(new_session, ws, person)

    def cannot_be_built():
        raise RuntimeError("the store's client at 10.0.0.7 could not be made")

    monkeypatch.setattr("api.widget_memory._get_memory_service", lambda: None)
    monkeypatch.setattr("modules.memory.unified_memory_service.get_unified_memory_service", cannot_be_built)
    with pytest.raises(HTTPException) as failed:
        _erase(new_session, key, "shopper-7")
    assert failed.value.status_code == 503 and failed.value.detail["code"] == "memory_unavailable"
    assert "10.0.0.7" not in str(failed.value.detail)
    chats, _, records = _left(new_session, ws)
    assert set(theirs) <= set(chats) and "shopper-7" in records
    s = new_session()
    try:
        assert s.execute(text("SELECT erasing_at FROM end_users WHERE workspace_id = CAST(:w AS uuid) "
                              "AND end_user_id = 'shopper-7'"), {"w": ws}).scalar() is not None
    finally:
        s.close()
    _no_service_for_the_routes(monkeypatch, _Redis())
    assert _erase(new_session, key, "shopper-7")["chats_deleted"] == 2
    assert set(_left(new_session, ws)[0]) == set(kept) and _left(new_session, ws)[2] == ["shopper-8"]
