"""A document's text, read from its local file. Parsing holds the thread it runs in, so the manager
runs ``document_text`` off the event loop."""
from __future__ import annotations

import logging
from typing import Any

from modules.rag.ingestion.records import DocumentType, IngestSource
from modules.rag.ingestion.table_text import markdown_table

logger = logging.getLogger(__name__)

_CONTROL_CHARACTERS = {0: None, 1: None, 2: None}  # Postgres stores no text holding a NUL


def pdf_text_with_tables(file_path: str) -> str:
    """Each page's text under a ``[Page N]`` marker, its ruled tables after it as Markdown."""
    import pdfplumber

    parts = []
    with pdfplumber.open(file_path) as pdf:
        for page_number, page in enumerate(pdf.pages, 1):
            parts.append(f"[Page {page_number}]\n{page.extract_text() or ''}")
            for position, table in enumerate(page.extract_tables(), 1):
                if table and len(table) > 1:
                    parts.append(f"\n[Table {position}, Page {page_number}]\n{markdown_table(table)}")
    return "\n\n".join(parts).translate(_CONTROL_CHARACTERS)


def document_text(processor: Any, source: IngestSource) -> str:
    """The document's text. A PDF is read page by page with its tables; one that cannot be read that
    way, and every other file, is read by ``processor.extract_text_from_file``."""
    if source.file_type == DocumentType.PDF:
        try:
            return pdf_text_with_tables(source.file_path)
        except Exception:  # noqa: BLE001 -- logged; the plain reader is tried next, and raises if it fails too
            logger.warning("Reading document %s page by page failed; reading its plain text",
                           source.document_id, exc_info=True)
    return processor.extract_text_from_file(source.file_path)


__all__ = ["document_text", "pdf_text_with_tables"]
