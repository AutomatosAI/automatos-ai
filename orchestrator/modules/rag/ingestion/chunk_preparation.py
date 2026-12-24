"""A document's text as the chunks that are embedded and stored. No I/O, but real work on a long
document, so the manager runs it off the event loop."""
from __future__ import annotations

import logging
import re
from dataclasses import replace
from typing import Any, Dict, List, Tuple

from config import config
from modules.rag.ingestion.coverage import kept_pct
from modules.rag.ingestion.records import DocumentChunk, DocumentType, IngestSource

logger = logging.getLogger(__name__)

MIN_CHUNK_CHARS = 20
MIN_WORDING_CHARS = 10  # what is left of a chunk once its separators are taken out
_BARE_MARKS = frozenset({'---', '```', '```python', '```javascript', '```typescript'})
_SEPARATORS = str.maketrans("", "", "-=_#`")
_PAGE_MARKER = re.compile(r'\[Page (\d+)\]')
_TABLE_MARKER = re.compile(r'\[Table (\d+), Page (\d+)\]')


def _has_wording(chunk: DocumentChunk) -> bool:
    """False for a chunk that is empty, too short, or only separators."""
    content = (chunk.content or "").strip()
    if len(content) < MIN_CHUNK_CHARS or content in _BARE_MARKS:
        return False
    return len(content.translate(_SEPARATORS).strip()) >= MIN_WORDING_CHARS


def _pdf_places(content: str) -> Dict[str, Any]:
    """The pages and tables a PDF's chunk names in its markers, for its metadata."""
    places: Dict[str, Any] = {}
    pages = sorted({int(page) for page in _PAGE_MARKER.findall(content)})
    if pages:
        places.update(page_numbers=pages, page_start=pages[0], page_end=pages[-1])
    tables = _TABLE_MARKER.findall(content)
    if tables:
        places.update(contains_tables=True,
                      table_refs=[{"table": int(table), "page": int(page)} for table, page in tables])
    return places


def prepared_chunks(processor: Any, source: IngestSource, text: str) -> Tuple[List[DocumentChunk], int]:
    """The chunks to embed, and the share of the text's words they hold, as a percentage.

    A document that keeps less than ``RAG_KEPT_WARN_PCT`` is logged here and shown to its owner
    as partial."""
    found = processor.chunk_document(text, source.file_type, {
        'document_id': source.document_id,
        'source_file': source.filename,
        'file_path': source.file_path,
        'team_access': list(source.team_access),
    })
    chunks = [
        replace(chunk, document_id=source.document_id, metadata={
            **(chunk.metadata or {}),
            **(_pdf_places(chunk.content) if source.file_type == DocumentType.PDF else {}),
        })
        for chunk in found if _has_wording(chunk)
    ]
    kept = kept_pct(text, [chunk.content for chunk in chunks])
    if kept < config.RAG_KEPT_WARN_PCT:
        logger.warning("[ingest] document %s (%s) keeps %s%% of its text — shown to the owner as partial",
                       source.document_id, source.filename, kept)
    return chunks, kept


__all__ = ["prepared_chunks"]
