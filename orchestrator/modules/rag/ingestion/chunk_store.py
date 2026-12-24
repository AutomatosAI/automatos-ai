"""Storing a document's new chunks in place of its old ones.

Postgres holds every chunk's text, and its embedding too unless a vector store of its own holds
those. One transaction takes the old rows out and puts the new ones in with the ``completed``
status, so a rebuild that fails leaves the old chunks as they were.

A vector store has no transaction. The new chunks are therefore numbered apart from the old ones,
which gives their vectors keys of their own: until the transaction commits, no old vector has been
touched. After it, the old vectors are deleted; if it fails, the new ones are.

Two workers storing the same document take turns: each holds the document's row until it is done.

Plain functions over one connection of their own: the manager runs them in a thread.
"""
from __future__ import annotations

import json
import logging
from dataclasses import replace
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence

from modules.rag.ingestion.connection import own_connection
from modules.rag.ingestion.records import DocumentChunk, DocumentStatus, IngestSource

logger = logging.getLogger(__name__)

PREVIEW_CHARS = 500  # of a chunk's text, kept beside its vector

_INSERT_CHUNK = """
    INSERT INTO document_chunks (document_id, chunk_index, content, metadata, parent_content, headers, workspace_id)
    VALUES (%s, %s, %s, %s, %s, %s, %s)
"""
_INSERT_CHUNK_WITH_EMBEDDING = """
    INSERT INTO document_chunks (document_id, chunk_index, content, metadata, parent_content, headers, workspace_id,
                                 embedding)
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
"""
_COMPLETE = """
    UPDATE documents
    SET status = %s, processed_date = %s, chunk_count = %s,
        doc_metadata = (((CASE WHEN jsonb_typeof(doc_metadata::jsonb) = 'object'
                               THEN doc_metadata::jsonb ELSE '{}'::jsonb END) - 'processing_since')
                        || %s::jsonb)::json
    WHERE id = %s
"""


def replace_chunks(db_config: Dict[str, Any], vectors: Optional[Any], source: IngestSource,
                   chunks: Sequence[DocumentChunk], kept: int) -> None:
    """Store ``chunks`` as all the document holds and mark it completed, or raise with its old chunks
    still in place. ``vectors`` is the store that holds the embeddings, None when Postgres does."""
    new_keys: List[str] = []
    try:
        with own_connection(db_config) as conn:
            cursor = conn.cursor()
            old = _take_out_old_chunks(cursor, source.document_id)
            if vectors is None:
                _insert_chunks(cursor, source, chunks, with_embedding=True)
            else:
                placed = _numbered_apart(chunks, old)
                _insert_chunks(cursor, source, placed, with_embedding=False)
                new_keys = [_vector_key(source.document_id, chunk.chunk_index) for chunk in placed]
                _put_vectors(vectors, source, placed)
            cursor.execute(_COMPLETE, (DocumentStatus.COMPLETED.value, datetime.now(), len(chunks),
                                       json.dumps({"kept_pct": kept}), source.document_id))
            conn.commit()
    except Exception:
        _delete_vectors(vectors, new_keys, source.document_id)
        raise
    _delete_vectors(vectors, [_vector_key(source.document_id, index) for index in old], source.document_id)


def _take_out_old_chunks(cursor: Any, document_id: int) -> List[int]:
    """Hold the document's row, delete its chunks and return the numbers they had."""
    cursor.execute("SELECT id FROM documents WHERE id = %s FOR UPDATE", (document_id,))
    if cursor.fetchone() is None:
        raise LookupError(f"Document {document_id} was deleted while it was processed")
    cursor.execute("DELETE FROM document_chunks WHERE document_id = %s RETURNING chunk_index", (document_id,))
    return [row[0] for row in cursor.fetchall() if row[0] is not None]


def _numbered_apart(chunks: Sequence[DocumentChunk], old: Sequence[int]) -> List[DocumentChunk]:
    """``chunks`` under numbers no old chunk has: from 0 when they all fit before the old ones,
    else from after the last. Their order, and which are neighbours, stay as they were."""
    count = max((chunk.chunk_index for chunk in chunks), default=-1) + 1
    start = 0 if not old or min(old) >= count else max(old) + 1
    return [replace(chunk, chunk_index=start + chunk.chunk_index) for chunk in chunks]


def _insert_chunks(cursor: Any, source: IngestSource, chunks: Sequence[DocumentChunk], with_embedding: bool) -> None:
    for chunk in chunks:
        row = (source.document_id, chunk.chunk_index, chunk.content, json.dumps(chunk.metadata),
               chunk.parent_content, json.dumps(chunk.headers or {}), source.workspace_id)
        if with_embedding:
            cursor.execute(_INSERT_CHUNK_WITH_EMBEDDING, (*row, chunk.embedding))
        else:
            cursor.execute(_INSERT_CHUNK, row)


def _vector_key(document_id: int, chunk_index: int) -> str:
    """The key a vector store files a chunk under (its ``add_documents`` builds the same one)."""
    return f"doc_{document_id}_chunk_{chunk_index}"


def _put_vectors(vectors: Any, source: IngestSource, chunks: Sequence[DocumentChunk]) -> None:
    if not chunks:
        return
    stored = vectors.add_documents(
        documents=[{
            "external_file_id": str(source.document_id),
            "document_id": str(source.document_id),
            "chunk_index": chunk.chunk_index,
            "chunk_text": chunk.content[:PREVIEW_CHARS],
            "file_name": source.filename,
            "source_file": source.filename,
            "file_path": source.file_path,
            "file_type": source.file_type.value,
            "app_name": "document_sync",
            "workspace_id": source.workspace_id,
        } for chunk in chunks],
        embeddings=[chunk.embedding for chunk in chunks],
    )
    logger.info("Stored %d vectors for document %s", len(stored), source.document_id)


def _delete_vectors(vectors: Optional[Any], keys: List[str], document_id: int) -> None:
    """Delete exactly these vectors. Logged, never raised: what the document holds is settled by now."""
    if vectors is None or not keys:
        return
    try:
        _deleted, errors = vectors.delete_keys(keys)
    except Exception:  # noqa: BLE001 -- logged with the keys, so they can be deleted later
        logger.exception("Could not delete %d vectors of document %s: %s", len(keys), document_id, keys)
        return
    if errors:
        logger.error("Some of these vectors of document %s could not be deleted: %s", document_id, keys)


__all__ = ["replace_chunks"]
