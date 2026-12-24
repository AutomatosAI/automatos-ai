"""Re-embedding a workspace's agents holds no database connection while an embedding is made.

Each agent's text is read, the read transaction ends, the embedding is awaited, and the result is stored in a
transaction of its own. An agent whose embedding fails is left as it was, and the ones after it are still done.

Real Postgres: the rows are committed, since the session under test ends its own transactions, and removed at the end.
"""
from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

from core.llm import embedding_manager
from core.routing import semantic_indexer

NAMES = ("Barista", "Cashier", "Roaster")
VECTOR = [0.5, 0.25]


@pytest.fixture
def workspace(test_engine):
    ws = str(uuid4())
    with test_engine.begin() as conn:
        conn.execute(text("INSERT INTO workspaces (id, name) VALUES (CAST(:w AS uuid), 'embeddings')"), {"w": ws})
        for name in NAMES:
            conn.execute(text("INSERT INTO agents (name, agent_type, workspace_id, status) "
                              "VALUES (:n, 'custom', CAST(:w AS uuid), 'active')"), {"n": name, "w": ws})
    yield ws
    with test_engine.begin() as conn:
        conn.execute(text("DELETE FROM agents WHERE workspace_id = CAST(:w AS uuid)"), {"w": ws})
        conn.execute(text("DELETE FROM workspaces WHERE id = CAST(:w AS uuid)"), {"w": ws})


class _Embeddings:
    """The embedding service: notes whether the session holds a transaction at each call."""

    def __init__(self, session: Session, refuses: str = "") -> None:
        self.session, self.refuses, self.held = session, refuses, []

    async def generate_embedding(self, words: str):
        self.held.append(self.session.in_transaction())
        if words == self.refuses:
            raise RuntimeError("the embedding service refused")
        return VECTOR


def _embed_all(test_engine, monkeypatch, workspace, refuses: str = ""):
    monkeypatch.setattr(semantic_indexer, "build_agent_semantic_text", lambda agent, db: agent.name)
    monkeypatch.setattr(semantic_indexer, "compute_text_hash", lambda words: f"hash:{words}")
    with Session(test_engine) as session:
        service = _Embeddings(session, refuses)
        monkeypatch.setattr(embedding_manager, "get_embedding_manager", lambda: service)
        count = asyncio.run(semantic_indexer.embed_workspace_agents(workspace, session))
    with test_engine.connect() as conn:
        stored = conn.execute(text("SELECT name, semantic_text_hash FROM agents "
                                   "WHERE workspace_id = CAST(:w AS uuid)"), {"w": workspace})
        return count, service.held, {row.name: row.semantic_text_hash for row in stored}


def test_no_transaction_is_open_while_an_embedding_is_made(test_engine, monkeypatch, workspace):
    count, held, stored = _embed_all(test_engine, monkeypatch, workspace)

    assert held == [False] * len(NAMES)
    assert (count, stored) == (len(NAMES), {name: f"hash:{name}" for name in NAMES})


def test_an_agent_that_cannot_be_embedded_costs_the_others_nothing(test_engine, monkeypatch, workspace):
    count, held, stored = _embed_all(test_engine, monkeypatch, workspace, refuses="Cashier")

    assert held == [False] * len(NAMES)
    assert (count, stored) == (2, {"Barista": "hash:Barista", "Cashier": None, "Roaster": "hash:Roaster"})
