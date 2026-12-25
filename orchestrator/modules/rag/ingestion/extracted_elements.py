"""The tables and formulas found in a document, as the knowledge base's own rows.

They are extras beside the document's text: a step that fails is logged and takes back only its own
statements, and the document is ingested without it. A document processed again replaces the rows it
had; a step that fails leaves them.

They belong to the document's row in the knowledge catalog, which has the document's own number. Items
that did not come from a document are numbered apart, so that number may be another item's: its tables
and formulas are left alone, and the document's are not stored.

``store_elements`` runs in a thread, on a connection of its own opened once the parsing is done.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from modules.rag.ingestion.connection import own_connection
from modules.rag.ingestion.records import DocumentType, IngestSource

logger = logging.getLogger(__name__)

PREVIEW_CHARS = 1000  # of the document's text, on its catalog row
_MARKDOWN_TABLE = re.compile(r'\|(.+)\|[\r\n]+\|[\s:-]+\|[\r\n]+((?:\|.+\|[\r\n]+)+)', re.MULTILINE)

_ADD_CATALOG_ROW = """
    INSERT INTO knowledge_items (id, kb_type_id, title, content, metadata, quality_score, workspace_id)
    SELECT %s, (SELECT id FROM kb_types WHERE type_name = 'document' LIMIT 1), %s, %s, %s, 0.8, %s
    WHERE NOT EXISTS (SELECT 1 FROM knowledge_items WHERE id = %s)
"""
_OWN_CATALOG_ROW = """
    SELECT 1 FROM knowledge_items
    WHERE id = %s AND metadata->>'source' = %s AND (workspace_id = %s OR workspace_id IS NULL)
"""
CATALOG_SOURCE = "document_upload"  # what the catalog row of an ingested document says it came from
# Rows with no workspace are this document's too: tables were stored without one before.
_DROP_TABLES = "DELETE FROM kb_tables WHERE knowledge_item_id = %s AND (workspace_id = %s OR workspace_id IS NULL)"
_ADD_TABLE = """
    INSERT INTO kb_tables (knowledge_item_id, workspace_id, headers, row_count, column_count,
                           markdown_representation, csv_data, json_data)
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
"""
_DROP_FORMULAS = "DELETE FROM kb_formulas WHERE knowledge_item_id = %s AND (workspace_id = %s OR workspace_id IS NULL)"
_ADD_FORMULA = """
    INSERT INTO kb_formulas (knowledge_item_id, workspace_id, latex, mathml, ascii_math) VALUES (%s, %s, %s, %s, %s)
"""

Rows = List[Tuple[Any, ...]]


def store_elements(db_config: Dict[str, Any], source: IngestSource, text: str) -> None:
    """Find the document's tables and formulas and store them. Never raises."""
    try:
        from modules.rag.ingestion.multimodal import FormulaProcessor, TableProcessor

        tables = _found("Table", source, lambda: _table_rows(TableProcessor, source, text))
        formulas = _found("Formula", source, lambda: _formula_rows(FormulaProcessor, text))
        with own_connection(db_config) as conn:
            _add_catalog_row(conn, source, text)
            if not _has_its_catalog_row(conn, source):
                logger.warning("Document %s: its number in the knowledge catalog is another item's; its tables and "
                               "formulas were not stored", source.document_id)
                return
            _replace_rows(conn, source, "table", (_DROP_TABLES, _ADD_TABLE), tables)
            _replace_rows(conn, source, "formula", (_DROP_FORMULAS, _ADD_FORMULA), formulas)
    except Exception:  # noqa: BLE001 -- extras: the document is ingested without them
        logger.warning("The tables and formulas of document %s were not stored", source.document_id, exc_info=True)


def _found(kind: str, source: IngestSource, find: Callable[[], Rows]) -> Optional[Rows]:
    """The rows ``find`` returns, or None when it fails."""
    try:
        return find()
    except Exception:  # noqa: BLE001 -- an extra: logged, and the document's earlier rows are kept
        logger.warning("%s extraction failed for document %s", kind, source.document_id, exc_info=True)
        return None


def _table_rows(table_processor: Callable[[], Any], source: IngestSource, text: str) -> Rows:
    if source.file_type in (DocumentType.PDF, DocumentType.DOCX):
        return [(json.dumps(table.headers), table.row_count, table.column_count, table.markdown, table.csv,
                 json.dumps(table.json))
                for table in table_processor().extract_tables_from_pdf(source.file_path)]
    if source.file_type in (DocumentType.MARKDOWN, DocumentType.TEXT):
        found = [match.group(0) for match in _MARKDOWN_TABLE.finditer(text)]
        return [("[]", len(table.split('\n')), len(table.split('|')), table, table.replace('|', ','), "[]")
                for table in found]
    return []


def _formula_rows(formula_processor: Callable[[], Any], text: str) -> Rows:
    return [(formula.latex, '', formula.ascii_math)
            for formula in formula_processor().extract_formulas_from_text(text)]


def _add_catalog_row(conn: Any, source: IngestSource, text: str) -> None:
    """The document's row in the knowledge catalog, which its tables and formulas belong to."""
    conn.cursor().execute(_ADD_CATALOG_ROW, (
        source.document_id, source.filename, text[:PREVIEW_CHARS],
        json.dumps({'source': CATALOG_SOURCE, 'file_type': str(source.file_type)}),
        source.workspace_id, source.document_id,
    ))
    conn.commit()


def _has_its_catalog_row(conn: Any, source: IngestSource) -> bool:
    """Whether the catalog row with the document's number is the document's own."""
    cursor = conn.cursor()
    cursor.execute(_OWN_CATALOG_ROW, (source.document_id, CATALOG_SOURCE, source.workspace_id))
    return cursor.fetchone() is not None


def _replace_rows(conn: Any, source: IngestSource, kind: str, statements: Tuple[str, str],
                  rows: Optional[Rows]) -> None:
    """Put ``rows`` in place of the document's earlier ones, all or none; None leaves those alone."""
    if rows is None:
        return
    drop, add = statements
    owner = (source.document_id, source.workspace_id)
    try:
        cursor = conn.cursor()
        cursor.execute(drop, owner)
        for row in rows:
            cursor.execute(add, (*owner, *row))
        conn.commit()
        logger.info("Document %s: %d %s rows stored", source.document_id, len(rows), kind)
    except Exception:  # noqa: BLE001 -- an extra: logged, taken back, and the next step runs on a clean connection
        logger.warning("The %s rows of document %s were not stored", kind, source.document_id, exc_info=True)
        conn.rollback()


__all__ = ["store_elements"]
