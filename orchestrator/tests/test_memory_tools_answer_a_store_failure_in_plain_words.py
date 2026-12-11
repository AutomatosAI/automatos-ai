"""The memory tools answer a store failure with a fixed sentence; the store's own error goes to the log only.

``platform_search_memory``, ``platform_browse_memories`` and ``platform_delete_memory`` handed the memory store's
exception text back to the model (a host name, a database message). Each now answers with a fixed sentence and
logs the error as before. The memory store is a fake that fails; nothing reaches a database.
"""
from __future__ import annotations

import asyncio
import logging
from uuid import uuid4

import pytest

from modules.tools.discovery import handlers_search
from modules.tools.discovery.handlers_search import MEMORY_SEARCH_FAILED, MEMORY_STORE_UNAVAILABLE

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


def test_a_failed_delete_says_a_fixed_sentence(monkeypatch):
    from modules.memory import forget

    async def fails(*args, **kwargs):
        raise RuntimeError(STORE_ERROR)

    monkeypatch.setattr(forget, "forget", fails)

    answer = asyncio.run(handlers_search.delete_memory(None, WS, {"memory_id": "m-1"}))

    assert answer == {"success": False, "error": MEMORY_STORE_UNAVAILABLE}
