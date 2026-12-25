"""The formulas and tables found in a document are stored as the document has them, under its workspace."""
from __future__ import annotations

import pytest

from modules.rag.ingestion import extracted_elements
from modules.rag.ingestion.multimodal import FormulaProcessor
from modules.rag.ingestion.records import DocumentType, IngestSource

SOURCE = IngestSource(document_id=7, workspace_id="ws-1", filename="prices.md", file_path="/tmp/3f9c.md",
                      file_type=DocumentType.MARKDOWN)
TABLE = "| sku |\n|---|\n| A11 |\n| B22 |\n"


def _latex(text):
    return [(f.formula_type, f.latex) for f in FormulaProcessor().extract_formulas_from_text(text)]


@pytest.mark.parametrize("text, found", [
    ("Growth is $x_{11} = 1000$ a year.", [("inline", "x_{11} = 1000")]),
    ("$$\\frac{{a}}{{b}} = 2255$$", [("display", "\\frac{{a}}{{b}} = 2255")]),
    ("The box costs $5 and the lid $10 more.", []),
    ("It was $100.\nNow it is $90.", []),
    ("An escaped \\$5 and $a+b$.", [("inline", "a+b")]),
])
def test_a_formula_is_kept_character_for_character_and_two_prices_are_no_formula(text, found):
    assert _latex(text) == found


def test_an_equation_block_over_several_lines_is_found():
    block = "\\begin{equation}\na = bb\n\\end{equation}"
    assert _latex(block) == [("equation", block)]


class _Db:
    def __init__(self, fail_on=None):
        self.fail_on, self.pending, self.committed, self.rollbacks = fail_on, [], [], 0

    def cursor(self):
        return self

    def execute(self, sql, params=None):
        sql = " ".join(sql.split())
        if self.fail_on and sql.startswith(self.fail_on):
            raise RuntimeError("refused")
        self.pending.append((sql, params))

    def commit(self):
        self.committed.extend(self.pending)
        self.pending = []

    def rollback(self):
        self.pending, self.rollbacks = [], self.rollbacks + 1

    def close(self):
        self.pending = []

    def fetchone(self):
        return (1,)  # the catalog row with the document's number is its own

    def params(self, start):
        return [params for sql, params in self.committed if sql.startswith(start)]


def _store(monkeypatch, db, text):
    monkeypatch.setattr("psycopg2.connect", lambda **_kw: db)
    extracted_elements.store_elements({}, SOURCE, text)
    return db


def test_a_table_is_stored_under_the_documents_workspace(monkeypatch):
    db = _store(monkeypatch, _Db(), TABLE)
    ((item, workspace, *_rest, markdown, _csv, _json),) = db.params("INSERT INTO kb_tables")
    assert (item, workspace, markdown) == (7, "ws-1", TABLE)


def test_processing_again_replaces_the_documents_own_rows_only(monkeypatch):
    db = _store(monkeypatch, _Db(), TABLE + "\n$a+b$\n")
    kinds = [sql.split("(")[0].strip() for sql, _params in db.committed]
    assert kinds.index("DELETE FROM kb_tables WHERE knowledge_item_id = %s AND") < kinds.index("INSERT INTO kb_tables")
    assert db.params("DELETE FROM kb_tables") == db.params("DELETE FROM kb_formulas") == [(7, "ws-1")]


def test_rows_that_cannot_be_stored_leave_the_earlier_ones(monkeypatch):
    db = _store(monkeypatch, _Db(fail_on="INSERT INTO kb_tables"), TABLE + "\n$a+b$\n")
    assert db.params("DELETE FROM kb_tables") == [] and db.rollbacks == 1
    assert len(db.params("INSERT INTO kb_formulas")) == 1


def test_the_catalog_names_the_document_not_the_local_file(monkeypatch):
    db = _store(monkeypatch, _Db(), "Nothing to extract here.")
    ((document_id, title, *_rest),) = db.params("INSERT INTO knowledge_items")
    assert (document_id, title) == (7, "prices.md")
