"""PRD-299 US-201 (memory): a server key holding memory:write stores and deletes the workspace's shared memory.

Through POST /api/v1/mcp, and on a server key's turn (modules/tools/discovery/memory_key_writes.py):

- platform_store_memory stores in the workspace's shared tier only, recorded as the key's (``written_by``, the
  key's ``sdk:<id>`` from the turn), with no owner, no chat, no agent and no standing rule, whatever the call
  names; platform_search_memory and platform_browse_memories read it back, and the prompt's recall labels it as
  stored through a key, never as an earlier conversation;
- a person's private tier, a pin, an importance and a provenance that says a person said it are refused in a
  plain sentence, and so is a text past MEMORY_TEXT_MAX and an evidence_uri past EVIDENCE_URI_MAX; nothing is
  stored for any of them;
- platform_delete_memory (which waits for a person on the route: that flow is the approvals tests') run on a
  key's turn deletes a shared memory and answers every other one (a person's, a person's standing rule shared
  with the workspace, an agent's, one an audience limits, a retired one, another workspace's) exactly as a memory that does not exist, leaving it in place;
- when the memory service fails, a key is answered a fixed sentence with none of the failure's own text (a
  store, a browse, a delete), and a member's turn is answered as before;
- the read scope alone opens neither write; a widget turn reaches neither; a member's turn stores (an
  importance and a long evidence_uri included) and deletes as before.

The memory store is stood in for at ``get_unified_memory_service``, as tests/test_prd299_w1_key_reads_memory.py
does: CI has no vector store and no embedding provider. The delete runs the real ``DurableMemoryStore`` over a
stand-in Qdrant client (tests/test_p2w1_durable_store.py's seam), so its namespace and workspace checks are the
store's own.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS
from uuid import UUID

import pytest

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from tests.helpers_prd299 import (
    call_tool,
    drop_workspace,
    make_workspace,
    mint_server_key,
    route_client,
    tool_json,
    tool_text,
)

WRITES = ("mcp:connect", "memory:read", "memory:write")
READS_ONLY = ("mcp:connect", "memory:read")
WRITE_ACTIONS = ("platform_store_memory", "platform_delete_memory")
STORED_AT = "2026-12-11T09:00:00+00:00"
OWNER = "user:42"
AGENT = 7
DEFAULT_IMPORTANCE = 0.5  # build_memory_metadata's, for a memory that names none
EVIDENCE = "https://example.com/deliveries"
STORE_DETAIL = "store at 10.0.0.7:6333 refused the write"

FACT = "Deliveries to the Lisbon shop arrive on Thursday mornings."
SHARED = "The shop opens at nine on Saturdays."
PRIVATE = "My own note: ask about the rent rise."
LIMITED = "The finance team's payment terms are 30 days."
RETIRED = "Cafe minimum order is 12 kg."
RULE = "Always sign letters from the shop, not from me."
AGENTS = "The recruiter kept the chef's salary hopes."
THEIRS = "Another workspace's opening hours."


class _Qdrant:
    """The Qdrant client the durable store calls for a delete: the points by id, and what was deleted."""

    def __init__(self, points):
        self.points = dict(points)
        self.deleted = []

    async def collection_exists(self, name):
        return True

    async def create_payload_index(self, **kwargs):
        return None

    async def retrieve(self, collection, ids, with_payload=True):
        return [NS(id=i, payload=self.points[i]) for i in ids if i in self.points]

    async def delete(self, collection_name, points_selector):
        for point in points_selector:
            self.deleted.append(point)
            self.points.pop(point, None)


class _Memories:
    """The memory service: each tier's rows (what the reads return), what was stored, and the real durable
    store over the stand-in client for the delete."""

    is_durable_configured = True

    def __init__(self, durable):
        self.tiers = {}
        self.stored = []
        self._durable = durable

    async def store_long_term(self, workspace_id, content, agent_id=None, category=None, metadata=None,
                              subject_id=None):
        row = {"id": str(uuid.uuid4()), "memory": content, "metadata": dict(metadata or {}), "score": 0.9,
               "created_at": STORED_AT}
        self.stored.append(NS(workspace=str(workspace_id), agent_id=agent_id, subject_id=subject_id, row=row))
        self.tiers.setdefault((str(workspace_id), agent_id), []).append(row)
        return {"success": True, "id": row["id"]}

    async def search_long_term(self, workspace_id, query, agent_id=None, limit=10):
        return [dict(row) for row in self.tiers.get((str(workspace_id), agent_id), [])][:limit]

    async def get_all_memories(self, workspace_id, agent_id=None, limit=20):
        return await self.search_long_term(workspace_id, "", agent_id, limit)

    @staticmethod
    def namespace(workspace_id):
        from modules.memory.unified_memory_service import MemoryNamespace

        return MemoryNamespace(workspace_id=str(workspace_id))


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _point(namespace, ws, content, **metadata):
    return {"namespace": namespace, "workspace_id": ws, "content": content, "metadata": metadata,
            "created_at": STORED_AT}


def _points(ws, other):
    names = ("shared", "private", "rule", "limited", "retired", "agents", "theirs")
    ids = {name: str(uuid.uuid4()) for name in names}
    home = f"mem:{ws}"
    return ids, {
        ids["shared"]: _point(home, ws, SHARED, scope="workspace"),
        ids["private"]: _point(home, ws, PRIVATE, scope="private", owner=OWNER),
        ids["rule"]: _point(home, ws, RULE, scope="workspace", owner=OWNER, stated_by="owner"),
        ids["limited"]: _point(home, ws, LIMITED, audience=["finance"]),
        ids["retired"]: _point(home, ws, RETIRED, retired_at=STORED_AT, replaced_by="Cafe minimum order is 10 kg."),
        ids["agents"]: _point(f"mem:{ws}:agent:{AGENT}", ws, AGENTS),
        ids["theirs"]: _point(f"mem:{other}", other, THEIRS),
    }


def _durable_store(monkeypatch, client):
    from config import config
    from modules.memory import durable_store

    monkeypatch.setattr(config, "QDRANT_URL", "http://qdrant.test")
    monkeypatch.setattr(durable_store, "QdrantRestClient", lambda **kwargs: client)
    monkeypatch.setattr(durable_store, "EmbeddingManager", lambda: NS())
    return durable_store.DurableMemoryStore()


@pytest.fixture
def memory(new_session, monkeypatch):
    from modules.memory import unified_memory_service

    ws, other = make_workspace(new_session, "prd299-w2-memory"), make_workspace(new_session, "prd299-w2-memory-other")
    ids, points = _points(ws, other)
    client = _Qdrant(points)
    store = _Memories(_durable_store(monkeypatch, client))
    monkeypatch.setattr(unified_memory_service, "get_unified_memory_service", lambda: store)
    key = mint_server_key(new_session, ws, WRITES)
    yield NS(ws=ws, other=other, ids=ids, qdrant=client, store=store, key=key["key"],
             principal=f"sdk:{key['id']}", client=route_client(monkeypatch))
    drop_workspace(new_session, ws)
    drop_workspace(new_session, other)


def _store(memory, arguments, key=None):
    return call_tool(memory.client, key or memory.key, "platform_store_memory", arguments)


def _refused_with(reply, sentence):
    return reply["isError"] is True and sentence in tool_text(reply)


def _delete_on_a_keys_turn(memory, memory_id, ws=None):
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.discovery.handlers_search import delete_memory

    with turn_surface(SERVER_KEY, WRITES, key=memory.principal):
        return asyncio.run(delete_memory(None, UUID(ws or memory.ws), {"memory_id": memory_id}))


# ── platform_store_memory ─────────────────────────────────────────────────────

def test_a_key_stores_in_the_shared_tier_as_the_keys(memory):
    reply = _store(memory, {"content": FACT, "type": "user_fact"})
    assert reply["isError"] is False, tool_text(reply)
    assert tool_json(reply)["standing_rule"] is False
    [stored] = memory.store.stored
    assert (stored.workspace, stored.agent_id, stored.subject_id) == (memory.ws, None, None)
    metadata = stored.row["metadata"]
    assert metadata["written_by"] == memory.principal and metadata["scope"] == "workspace"
    assert metadata["source_type"] == "claude_reports" and metadata["importance"] == DEFAULT_IMPORTANCE
    assert not {"owner", "stated_by", "chat_id", "pinned"} & set(metadata)


def test_a_keys_memory_is_read_back_through_the_route(memory):
    assert _store(memory, {"content": FACT})["isError"] is False
    found = tool_json(call_tool(memory.client, memory.key, "platform_search_memory", {"query": "deliveries"}))
    assert [row["memory"] for row in found["results"]] == [FACT]
    browsed = tool_json(call_tool(memory.client, memory.key, "platform_browse_memories"))
    assert [row["content"] for row in browsed["memories"]] == [FACT]
    assert browsed["memories"][0]["metadata"]["written_by"] == memory.principal


def test_a_key_names_no_person_or_chat(memory):
    """The server's own keys a call sends are dropped by the executor and set from the turn, which has none."""
    reply = _store(memory, {"content": FACT, "_user_id": "42", "_driving_user_id": 42, "_origin_chat_id": "chat-1"})
    assert reply["isError"] is False, tool_text(reply)
    [stored] = memory.store.stored
    assert stored.agent_id is None and stored.workspace == memory.ws
    assert stored.row["metadata"]["written_by"] == memory.principal
    assert not {"owner", "stated_by", "chat_id"} & set(stored.row["metadata"])


@pytest.mark.parametrize("named", [{"agent_id": AGENT}, {"owner": OWNER}, {"stated_by": "owner"},
                                   {"written_by": "sdk:another"}])
def test_a_key_cannot_name_an_agent_a_person_or_an_author(memory, named):
    """The action takes none of these: the call is refused as one naming a parameter it does not take (F182)."""
    reply = _store(memory, {"content": FACT, **named})
    assert _refused_with(reply, "does not take"), tool_text(reply)
    assert memory.store.stored == []


def test_a_keys_memory_is_recalled_as_stored_through_a_key(memory):
    from modules.context.earlier_conversations import BY_A_KEY, EARLIER, label, labelled
    from modules.memory.injection_filter import is_standing_rule

    assert _store(memory, {"content": FACT})["isError"] is False
    row = memory.store.stored[0].row
    assert label(row) == f"{BY_A_KEY} on 11 Dec" and not is_standing_rule(row)
    assert labelled([row])[0]["memory"] == f"{BY_A_KEY} on 11 Dec: {FACT}"
    assert label({"memory": SHARED, "metadata": {}, "created_at": STORED_AT}) == f"{EARLIER} on 11 Dec"


@pytest.mark.parametrize("arguments, sentence", [
    ({"scope": "private"}, "SHARED_ONLY"),
    ({"pinned": True}, "NO_PIN"),
    ({"importance": 1.0}, "NO_IMPORTANCE"),
    ({"importance": 0.0}, "NO_IMPORTANCE"),
    ({"source_type": "platform_verified"}, "NOT_VERIFIED"),
])
def test_a_key_is_refused_a_persons_tier_a_pin_and_a_persons_provenance(memory, arguments, sentence):
    from modules.tools.discovery import memory_key_writes

    reply = _store(memory, {"content": FACT, **arguments})
    assert _refused_with(reply, getattr(memory_key_writes, sentence)), tool_text(reply)
    assert memory.store.stored == []


def test_a_memory_past_the_bound_is_refused(memory):
    from modules.tools.discovery.memory_key_writes import MEMORY_TEXT_MAX, TOO_LONG

    reply = _store(memory, {"content": "x" * (MEMORY_TEXT_MAX + 1)})
    assert _refused_with(reply, TOO_LONG) and memory.store.stored == []
    assert _store(memory, {"content": "y" * MEMORY_TEXT_MAX})["isError"] is False


def test_an_evidence_uri_past_its_bound_is_refused_and_one_within_it_is_stored(memory):
    from modules.tools.discovery.memory_key_writes import EVIDENCE_TOO_LONG, EVIDENCE_URI_MAX

    too_long = EVIDENCE + "/" + "x" * EVIDENCE_URI_MAX
    reply = _store(memory, {"content": FACT, "evidence_uri": too_long})
    assert _refused_with(reply, EVIDENCE_TOO_LONG) and memory.store.stored == []
    assert _store(memory, {"content": FACT, "evidence_uri": EVIDENCE})["isError"] is False
    assert memory.store.stored[0].row["metadata"]["evidence_uri"] == EVIDENCE


# ── platform_delete_memory, run on a key's turn ───────────────────────────────

def test_a_keys_delete_removes_a_shared_memory(memory):
    answer = _delete_on_a_keys_turn(memory, memory.ids["shared"])
    assert answer["success"] is True, answer
    assert memory.qdrant.deleted == [memory.ids["shared"]] and memory.ids["shared"] not in memory.qdrant.points


@pytest.mark.parametrize("which", ["private", "rule", "limited", "retired", "agents", "theirs"])
def test_a_keys_delete_answers_any_other_memory_as_not_found_and_keeps_it(memory, which):
    from modules.memory.forget import NOT_FOUND_ERROR

    answer = _delete_on_a_keys_turn(memory, memory.ids[which])
    assert answer == {"success": False, "error": NOT_FOUND_ERROR}
    assert answer == _delete_on_a_keys_turn(memory, str(uuid.uuid4()))     # as one that does not exist
    assert memory.qdrant.deleted == [] and memory.ids[which] in memory.qdrant.points


def test_a_keys_delete_in_another_workspace_finds_nothing(memory):
    from modules.memory.forget import NOT_FOUND_ERROR

    answer = _delete_on_a_keys_turn(memory, memory.ids["shared"], ws=memory.other)
    assert answer == {"success": False, "error": NOT_FOUND_ERROR} and memory.qdrant.deleted == []


# ── the read scope, a widget, a member ────────────────────────────────────────

def test_the_read_scope_alone_opens_neither_write(new_session, memory):
    reader = mint_server_key(new_session, memory.ws, READS_ONLY)["key"]
    arguments = {"platform_store_memory": {"content": FACT}, "platform_delete_memory": {"memory_id": memory.ids["shared"]}}
    for name in WRITE_ACTIONS:
        by_name = call_tool(memory.client, reader, name, arguments[name])
        assert (by_name["isError"], tool_text(by_name)) == (True, SERVER_KEY_REFUSAL), name
        via_run = call_tool(memory.client, reader, "run_action", {"action": name, "params": arguments[name]})
        assert (via_run["isError"], tool_text(via_run)) == (True, SERVER_KEY_REFUSAL), name
    assert memory.store.stored == [] and memory.qdrant.deleted == []


def test_a_widget_turn_still_reaches_neither_write():
    """Stays as it was: no widget key scope grants a memory tool (core.security.widget_scopes)."""
    from core.security.widget_scopes import SCOPE_TOOLS, widget_may_call

    every_scope = (*SCOPE_TOOLS, "memory:read", "memory:write")
    for name in WRITE_ACTIONS:
        assert not widget_may_call(name, every_scope), name


def test_a_members_turn_stores_and_deletes_as_before(memory):
    """Off a key's turn: a person's private, pinned memory is stored as theirs with no key's mark, and a delete
    reaches an agent's tier as the Memory page's does."""
    from modules.tools.discovery.handlers_search import delete_memory
    from modules.tools.discovery.handlers_workspace import store_memory

    stored = asyncio.run(store_memory(None, UUID(memory.ws), {"content": PRIVATE, "scope": "private",
                                                              "pinned": True, "_user_id": "42"}))
    assert stored["success"] is True, stored
    metadata = memory.store.stored[0].row["metadata"]
    assert (metadata["scope"], metadata["owner"], metadata["pinned"]) == ("private", OWNER, True)
    assert "written_by" not in metadata
    deleted = asyncio.run(delete_memory(None, UUID(memory.ws), {"memory_id": memory.ids["agents"]}))
    assert deleted["success"] is True and memory.qdrant.deleted == [memory.ids["agents"]]


def test_a_members_turn_still_sets_importance_and_a_long_evidence_uri(memory):
    from modules.tools.discovery.handlers_workspace import store_memory
    from modules.tools.discovery.memory_key_writes import EVIDENCE_URI_MAX

    evidence = EVIDENCE + "/" + "x" * EVIDENCE_URI_MAX
    stored = asyncio.run(store_memory(None, UUID(memory.ws), {"content": SHARED, "importance": 1.0,
                                                              "evidence_uri": evidence, "_user_id": "42"}))
    assert stored["success"] is True, stored
    metadata = memory.store.stored[0].row["metadata"]
    assert (metadata["importance"], metadata["evidence_uri"]) == (1.0, evidence)


# ── a failing memory service ──────────────────────────────────────────────────

async def _fails(*args, **kwargs):
    raise RuntimeError(STORE_DETAIL)


def test_a_failed_store_answers_a_key_a_fixed_sentence_and_a_member_as_before(memory, monkeypatch):
    from modules.tools.discovery.handlers_workspace import store_memory
    from modules.tools.discovery.memory_key_writes import MEMORY_NOT_SAVED

    monkeypatch.setattr(memory.store, "store_long_term", _fails)
    reply = _store(memory, {"content": FACT})
    assert _refused_with(reply, MEMORY_NOT_SAVED) and STORE_DETAIL not in tool_text(reply)
    members = asyncio.run(store_memory(None, UUID(memory.ws), {"content": FACT, "_user_id": "42"}))
    assert members["success"] is False and STORE_DETAIL in members["error"]


def test_a_failed_browse_answers_a_key_a_fixed_sentence(memory, monkeypatch):
    from modules.tools.discovery.memory_key_writes import MEMORY_UNAVAILABLE

    monkeypatch.setattr(memory.store, "get_all_memories", _fails)
    reply = call_tool(memory.client, memory.key, "platform_browse_memories")
    assert _refused_with(reply, MEMORY_UNAVAILABLE) and STORE_DETAIL not in tool_text(reply)


def test_a_failed_delete_answers_a_key_a_fixed_sentence_and_a_member_as_before(memory, monkeypatch):
    from modules.tools.discovery.handlers_search import delete_memory
    from modules.tools.discovery.memory_key_writes import MEMORY_UNAVAILABLE

    monkeypatch.setattr(memory.qdrant, "retrieve", _fails)
    assert _delete_on_a_keys_turn(memory, memory.ids["shared"]) == {"success": False, "error": MEMORY_UNAVAILABLE}
    members = asyncio.run(delete_memory(None, UUID(memory.ws), {"memory_id": memory.ids["shared"]}))
    assert members["success"] is False and STORE_DETAIL in members["error"]
    assert memory.qdrant.deleted == []
