"""F063 — no paid extraction for a table nothing reads.

Every document upload ran two LLM calls (entities, then relationships) and wrote
the results to `kb_entities` — a table no migration ever created. The INSERT
failed, the except swallowed it, and nothing anywhere reads the table. The
knowledge graph (PRD-165) is where entities live.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import modules.rag.ingestion.manager as manager
from modules.rag.ingestion.records import DocumentType, IngestSource


class _Cursor:
    def __init__(self, exists=None, boom=False):
        self.exists, self.boom, self.calls = exists, boom, 0

    def execute(self, _sql):
        self.calls += 1
        if self.boom:
            raise RuntimeError("no database")

    def fetchone(self):
        return (self.exists,)


class _Connection:
    def __init__(self):
        self.commits, self.closed = 0, False

    def cursor(self):
        return object()

    def commit(self):
        self.commits += 1

    def close(self):
        self.closed = True


def _stage_owner():
    owner = manager.DocumentManager.__new__(manager.DocumentManager)
    owner.db_config = {}
    return owner


def _source():
    return IngestSource(document_id=7, workspace_id="ws-1", filename="acme.md", file_path="/tmp/acme.md",
                        file_type=DocumentType.MARKDOWN)


def _fresh():
    manager._KB_ENTITIES_EXISTS = None


def test_a_missing_table_means_no_extraction():
    _fresh()
    assert manager._kb_entities_table_exists(_Cursor(exists=False)) is False


def test_the_answer_is_read_once_per_process():
    _fresh()
    cur = _Cursor(exists=True)
    assert manager._kb_entities_table_exists(cur) is True
    assert manager._kb_entities_table_exists(cur) is True
    assert cur.calls == 1


def test_a_failed_check_fails_safe_to_not_paying():
    _fresh()
    assert manager._kb_entities_table_exists(_Cursor(boom=True)) is False


def test_a_document_is_not_read_by_a_model_when_the_table_is_missing(monkeypatch):
    import modules.search.services.entity_extractor as entity_extractor

    asked = []
    monkeypatch.setattr(entity_extractor, "EntityExtractor", lambda: asked.append(1))
    monkeypatch.setattr(manager, "_KB_ENTITIES_EXISTS", False)
    asyncio.run(manager.DocumentManager._record_entities(_stage_owner(), _source(), "Acme sells soap."))
    assert asked == []


def test_where_the_table_exists_the_entities_are_stored_with_no_connection_open_while_the_model_reads(monkeypatch):
    import modules.search.services.entity_extractor as entity_extractor

    connections, events = [], []

    class _Extractor:
        async def extract_entities(self, _text, **_kw):
            events.append(("model", sum(not c.closed for c in connections)))
            return [SimpleNamespace(entity_name="Acme", entity_type="org", canonical_name="acme", description="",
                                    mention_context="Acme sells", confidence=0.9, position=0)]

    async def create_or_get_entity(_cursor, name, *_args, workspace_id=None):
        events.append(("entity", name, workspace_id))
        return 3

    async def create_entity_mention(_cursor, document_id, entity_id, *_args):
        events.append(("mention", document_id, entity_id))

    def connect(**_kw):
        connections.append(_Connection())
        return connections[-1]

    monkeypatch.setattr(entity_extractor, "EntityExtractor", _Extractor)
    monkeypatch.setattr(entity_extractor, "create_or_get_entity", create_or_get_entity)
    monkeypatch.setattr(entity_extractor, "create_entity_mention", create_entity_mention)
    monkeypatch.setattr(manager.psycopg2, "connect", connect)
    monkeypatch.setattr(manager, "_KB_ENTITIES_EXISTS", True)
    asyncio.run(manager.DocumentManager._record_entities(_stage_owner(), _source(), "Acme sells soap."))
    assert events == [("model", 0), ("entity", "Acme", "ws-1"), ("mention", 7, 3)]
    assert [(c.commits, c.closed) for c in connections] == [(1, True)]
