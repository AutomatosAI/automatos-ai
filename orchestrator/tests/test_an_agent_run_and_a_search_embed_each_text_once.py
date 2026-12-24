"""With ``TURN_EMBED_ONCE`` on, one agent run and one document search embed each text once.

A chat turn already did. An agent's run (a ticket, a Mission step, a check-in) and a document search
made outside a turn embedded the same text again for each lookup. With the switch off, the default,
every call is made as before. The provider is a fake: no network, no database.
"""
from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace as NS

import pytest

from config import config
from core.llm import embed_once
from core.llm.embedding_manager import EmbeddingManager
from modules.agents.factory.agent_factory import AgentFactory
from modules.rag.service import RAGResult, RAGService

TEXT = "when does the shop open on Sunday"

on_and_off = pytest.mark.parametrize("switch, calls", [(True, [TEXT]), (False, [TEXT, TEXT])], ids=["on", "off"])


class _Provider:
    def __init__(self):
        self.config = NS(model="embed-a", dimension=2)
        self.calls = []

    async def generate_embedding(self, text):
        self.calls.append(text)
        return [1.0, 0.0]


def _manager():
    """A real embedding manager over a fake provider."""
    manager = EmbeddingManager.__new__(EmbeddingManager)
    manager.provider, manager._provider_loaded = _Provider(), True
    return manager


async def _two_lookups(manager):
    for _ in range(2):
        await manager.generate_embedding(TEXT)


@on_and_off
def test_an_agent_run(monkeypatch, switch, calls):
    manager = _manager()

    async def run_as_ask(*_args):
        await _two_lookups(manager)
        return {"status": "success"}

    monkeypatch.setattr(config, "TURN_EMBED_ONCE", switch)
    factory = AgentFactory.__new__(AgentFactory)
    factory.db_session, factory.logger = None, logging.getLogger(__name__)
    monkeypatch.setattr(factory, "_runtime_mismatch", lambda _agent: None)
    monkeypatch.setattr(factory, "_inactive_refusal", lambda _agent: None)
    monkeypatch.setattr(factory, "_run_as_ask", run_as_ask)
    agent = NS(agent_id=101, metadata=NS(name="Scribe", agent_type="worker"), lifecycle_state=None)

    assert asyncio.run(factory.execute_with_prompt(agent, "Draft the reply.")) == {"status": "success"}

    assert manager.provider.calls == calls and embed_once.current() is None


@on_and_off
def test_a_document_search(monkeypatch, switch, calls):
    manager = _manager()
    found = RAGResult(chunks=[], formatted_context="", total_tokens=0, sources=[], query=TEXT)

    async def retrieve_impl(*_args, **_kwargs):
        await _two_lookups(manager)
        return found

    monkeypatch.setattr(config, "TURN_EMBED_ONCE", switch)
    rag = RAGService.__new__(RAGService)
    monkeypatch.setattr(rag, "_retrieve_impl", retrieve_impl)

    assert asyncio.run(rag.retrieve(TEXT)) is found

    assert manager.provider.calls == calls and embed_once.current() is None
