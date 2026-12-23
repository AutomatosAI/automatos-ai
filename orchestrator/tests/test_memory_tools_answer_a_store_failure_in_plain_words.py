"""The memory tools answer a store failure with a fixed sentence; the store's own error goes to the log only.

``platform_search_memory``, ``platform_browse_memories`` and ``platform_delete_memory`` handed the memory store's
exception text back to the model (a host name, a database message). Each now answers with a fixed sentence and
logs the error as before. The memory store is a fake that fails; nothing reaches a database.

14 Dec 2026, the hosted install: the embedding provider refused every call, so every memory search failed
inside the store. The memory service answers a failed read with an empty list (recall is best effort), and
the read tools took that list for the answer: "success, 0 results", to a key over MCP and to Auto alike
(``platform_get_memory_stats`` counted a listing the store had failed as no memories, the same way).
The tools now ask the service whether the read failed, and answer the same fixed sentence. With no
embedding provider at all they still say memory is off (tests/test_memory_off_is_said_not_empty.py).
"""
from __future__ import annotations

import asyncio
import logging
from uuid import uuid4

import pytest

from core.llm.embedding_status import MEMORY_OFF, NO_EMBEDDING_PROVIDER
from modules.memory.unified_memory_service import UnifiedMemoryService
from modules.memory.unified_memory_service import logger as service_logger
from modules.tools.discovery import handlers_search
from modules.tools.discovery.handlers_search import MEMORY_SEARCH_FAILED, MEMORY_STORE_UNAVAILABLE
from modules.tools.discovery.handlers_workspace import MEMORY_STATS_FAILED, get_memory_stats

STORE_ERROR = "could not connect to server at store.internal:6333"
WS = uuid4()


class _FailingStore:
    """The memory service: configured, and every read fails with the store's own words."""

    is_durable_configured = True

    async def search_long_term(self, **kwargs):
        raise RuntimeError(STORE_ERROR)

    async def get_all_memories(self, **kwargs):
        raise RuntimeError(STORE_ERROR)


@pytest.fixture(autouse=True)
def failing_store(monkeypatch):
    from modules.memory import unified_memory_service

    monkeypatch.setattr(unified_memory_service, "get_unified_memory_service", lambda: _FailingStore())


def test_a_failed_memory_search_says_a_fixed_sentence_and_logs_the_error(caplog):
    with caplog.at_level(logging.ERROR, logger=handlers_search.logger.name):
        answer = asyncio.run(handlers_search.search_memory(None, WS, {"query": "supplier"}))

    assert answer == {"success": False, "error": MEMORY_SEARCH_FAILED}
    assert STORE_ERROR in caplog.text


def test_a_failed_browse_says_a_fixed_sentence(caplog):
    with caplog.at_level(logging.ERROR, logger=handlers_search.logger.name):
        answer = asyncio.run(handlers_search.browse_memories(None, WS, {"query": "supplier"}))

    assert answer == {"success": False, "error": MEMORY_STORE_UNAVAILABLE}
    assert STORE_ERROR in caplog.text


AGENT = 7


class _RefusingStore:
    """The durable store: switched on, and its reads fail as a refused embedding call fails them; all
    of them, or (``only_agents``) only the reads of an agent's own memories."""

    enabled = True

    def __init__(self, has_provider: bool = True, only_agents: bool = False):
        self._has_provider, self._only_agents = has_provider, only_agents

    def embeddings_ready(self) -> bool:
        return self._has_provider

    async def search(self, user_id: str = "", **kwargs):
        if self._only_agents and ":agent:" not in user_id:
            return []
        raise RuntimeError(STORE_ERROR)

    async def get_all(self, user_id: str = "", **kwargs):
        if self._only_agents and ":agent:" not in user_id:
            return []
        raise RuntimeError(STORE_ERROR)


class _Agents:
    """All the memory tools ask the database: which agents the workspace has (their ids, or their ids
    and names, as the query's columns ask)."""

    def __init__(self, *agent_ids: int, columns: int = 1):
        self._ids, self._columns = agent_ids, columns

    def query(self, *columns):
        return _Agents(*self._ids, columns=len(columns))

    def filter(self, *_):
        return self

    limit = filter

    def all(self):
        return [(agent_id, f"Agent {agent_id}")[:self._columns] for agent_id in self._ids]

    def scalar(self):
        return len(self._ids)


class _ServiceOver(UnifiedMemoryService):
    """The real memory service over a given durable store, with no cache in front of it."""

    is_durable_configured = True

    def __init__(self, store):
        self._durable = store
        self._redis_client_getter = lambda: None


@pytest.fixture
def real_service(monkeypatch):
    """Install the real service over a store that fails every read: ``real_service(has_provider)``."""
    from modules.memory import unified_memory_service

    def install(**store):
        service = _ServiceOver(_RefusingStore(**store))
        monkeypatch.setattr(unified_memory_service, "get_unified_memory_service", lambda: service)

    return install


READS = (
    (handlers_search.search_memory, {"query": "supplier"}, MEMORY_SEARCH_FAILED),
    (handlers_search.browse_memories, {"query": "supplier"}, MEMORY_STORE_UNAVAILABLE),
    (handlers_search.browse_memories, {}, MEMORY_STORE_UNAVAILABLE),
    (get_memory_stats, {}, MEMORY_STATS_FAILED),
)


@pytest.mark.parametrize("read, params, sentence", READS)
def test_a_read_the_store_failed_is_never_answered_as_nothing_found(real_service, caplog, read, params, sentence):
    """Before: ``{"success": True, "total": 0, ...}``, because the service had turned the failure into []."""
    real_service()

    with caplog.at_level(logging.ERROR, logger=service_logger.name):
        answer = asyncio.run(read(_Agents(), WS, params))

    assert answer == {"success": False, "error": sentence}
    assert STORE_ERROR in caplog.text  # the store's own words: in the log, where the service wrote them


def test_a_failed_read_of_one_agents_memories_fails_the_search(real_service):
    """The workspace's own memories were read and hold nothing; an agent's could not be read."""
    real_service(only_agents=True)

    answer = asyncio.run(handlers_search.search_memory(_Agents(AGENT), WS, {"query": "supplier"}))

    assert answer == {"success": False, "error": MEMORY_SEARCH_FAILED}


def test_a_failed_listing_of_one_agents_memories_fails_the_stats(real_service):
    real_service(only_agents=True)

    answer = asyncio.run(get_memory_stats(_Agents(AGENT), WS, {}))

    assert answer == {"success": False, "error": MEMORY_STATS_FAILED}


@pytest.mark.parametrize("read, params, sentence", READS)
def test_a_read_that_failed_for_want_of_a_provider_still_says_memory_is_off(real_service, read, params, sentence):
    real_service(has_provider=False)

    answer = asyncio.run(read(_Agents(), WS, params))

    assert answer["success"] is False and answer["memory_off"] is True
    assert answer["reason_code"] == NO_EMBEDDING_PROVIDER and answer["error"] == MEMORY_OFF


def test_a_keys_failed_search_is_a_failure_too(real_service):
    """A key reads the workspace's memories alone; a failed read of them is the whole search failing."""
    from core.security.surface import SERVER_KEY, turn_surface

    real_service()

    with turn_surface(SERVER_KEY, ("mcp:connect", "memory:read"), key="sdk:example"):
        answer = asyncio.run(handlers_search.search_memory(_Agents(), WS, {"query": "supplier"}))

    assert answer == {"success": False, "error": MEMORY_SEARCH_FAILED}


def test_a_failed_delete_says_a_fixed_sentence(monkeypatch):
    from modules.memory import forget

    async def fails(*args, **kwargs):
        raise RuntimeError(STORE_ERROR)

    monkeypatch.setattr(forget, "forget", fails)

    answer = asyncio.run(handlers_search.delete_memory(None, WS, {"memory_id": "m-1"}))

    assert answer == {"success": False, "error": MEMORY_STORE_UNAVAILABLE}
