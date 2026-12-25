"""Processing a document replaces the tables and formulas of its own catalog row, and no other item's.

A document's catalog row has the document's number. Items stored through the knowledge API take numbers
of their own, so the two can meet. The rows are real, in temporary tables of the test's own connection,
which the ingestion is given as its own: nothing is committed.
"""
from __future__ import annotations

import json

import pytest
from sqlalchemy import text

from modules.rag.ingestion import extracted_elements
from modules.rag.ingestion.records import DocumentType, IngestSource

pytestmark = pytest.mark.integration

WS = "00000000-0000-0000-0000-0000000000a1"
OTHER = "00000000-0000-0000-0000-0000000000b2"
SOURCE = IngestSource(document_id=7, workspace_id=WS, filename="prices.md", file_path="/tmp/3f9c.md",
                      file_type=DocumentType.MARKDOWN)
TABLE = "| sku |\n|---|\n| A11 |\n"
NOTHING = "Nothing to extract here."

_TABLES = (
    """CREATE TEMPORARY TABLE knowledge_items (id int PRIMARY KEY, kb_type_id int, title text, content text,
                                               metadata jsonb, quality_score float, workspace_id uuid) ON COMMIT DROP""",
    """CREATE TEMPORARY TABLE kb_tables (knowledge_item_id int UNIQUE, workspace_id uuid, headers jsonb, row_count int,
                                         column_count int, markdown_representation text, csv_data text,
                                         json_data jsonb) ON COMMIT DROP""",
    """CREATE TEMPORARY TABLE kb_formulas (knowledge_item_id int UNIQUE, workspace_id uuid, latex text, mathml text,
                                           ascii_math text) ON COMMIT DROP""",
)


class _TheTestsConnection:
    """The test's connection, handed to the ingestion: what it commits stays in the test's transaction."""

    def __init__(self, raw):
        self.raw = raw

    def cursor(self):
        return self.raw.cursor()

    def commit(self):
        pass

    def rollback(self):
        pass  # a statement that failed leaves the transaction unusable: the test's next read says so

    def close(self):
        pass


@pytest.fixture
def db(db_session, monkeypatch):
    for statement in _TABLES:
        db_session.execute(text(statement))
    connection = _TheTestsConnection(db_session.connection().connection)
    monkeypatch.setattr("psycopg2.connect", lambda **_kw: connection)
    return db_session


def _stored(db):
    """The tables and the formulas held under the document's number."""
    tables = db.execute(text("SELECT markdown_representation FROM kb_tables WHERE knowledge_item_id = 7")).scalars()
    formulas = db.execute(text("SELECT latex FROM kb_formulas WHERE knowledge_item_id = 7")).scalars()
    return list(tables), list(formulas)


@pytest.mark.parametrize("found", [NOTHING, TABLE + "$a+b$\n"])
@pytest.mark.parametrize("metadata, workspace", [
    ({"page_number": 1}, WS),                 # an item stored through the knowledge API
    ({"source": "document_upload"}, OTHER),   # another workspace's
])
def test_another_items_tables_and_formulas_stay(db, metadata, workspace, found):
    db.execute(text("INSERT INTO knowledge_items (id, title, metadata, workspace_id) "
                    "VALUES (7, 'theirs', CAST(:metadata AS jsonb), CAST(:ws AS uuid))"),
               {"metadata": json.dumps(metadata), "ws": workspace})
    db.execute(text("INSERT INTO kb_tables (knowledge_item_id, workspace_id, markdown_representation) "
                    "VALUES (7, CAST(:ws AS uuid), 'their table')"), {"ws": workspace})
    db.execute(text("INSERT INTO kb_formulas (knowledge_item_id, workspace_id, latex) "
                    "VALUES (7, CAST(:ws AS uuid), 'their formula')"), {"ws": workspace})
    extracted_elements.store_elements({}, SOURCE, found)
    assert _stored(db) == (["their table"], ["their formula"])


def test_a_document_processed_again_has_what_its_new_text_holds(db):
    extracted_elements.store_elements({}, SOURCE, TABLE + "$a+b$\n")
    assert _stored(db) == ([TABLE], ["a+b"])
    extracted_elements.store_elements({}, SOURCE, "\n$c+d$\n")
    assert _stored(db) == ([], ["c+d"])
    extracted_elements.store_elements({}, SOURCE, NOTHING)
    assert _stored(db) == ([], [])
